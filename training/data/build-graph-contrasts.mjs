// Offline only. Source wording is immutable except for verified entity
// ranges. Never read an original held example to choose a donor or a shape.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {gzipSync, gunzipSync} from 'node:zlib'
import {REPO_ROOT, SOPWORLDS_ROOT} from '../../scripts/workspace-root.mjs'
import {graphShapes} from '../quality/inspect-graph-diversity.mjs'
import {selectGraphs} from './build-circuit-graphs.mjs'
import {loadExclusions} from '../quality/circuit-hygiene.mjs'

const json = JSON.stringify
const hash = data => createHash('sha256').update(data).digest('hex')
const rank = key => parseInt(hash(json(key)).slice(0, 8), 16)
const splitFor = digest => parseInt(digest.slice(0, 8), 16) % 5 ? 'train' : 'held'
const pick = (items, key) => items[rank(key) % items.length]
const ids = n => Array.from({length: n}, (_, i) => i)
const distinct = values => new Set(values).size
const shape = pairs => graphShapes({edges: pairs.map(([subject, object]) => ({subject, object})),
  goal: {subject: 0}}).graph
const count = (stats, key) => { stats[key] = (stats[key] ?? 0) + 1 }
const file = 'fit/train.jsonl.gz', model = 'proceduralVSA', batch = 'graph-contrasts-v1'
const base = join(SOPWORLDS_ROOT, 'sop-llm-dataset/datasets/common/simulation/batches/vsaLLM', model)
const builder = 'training/data/build-graph-contrasts.mjs'

// Unweighted, undirected, finite named vertices only. Independent all-pairs
// verification runs on the final labeled edges in selectGraphs.
function measure(n, pairs) {
  const near = ids(n).map(() => new Set())
  for (const [a, b] of pairs) {
    assert(a !== b && !near[a].has(b))
    near[a].add(b)
    near[b].add(a)
  }
  const hops = ids(n).map(from => {
    const distances = new Map([[from, 0]])
    for (const [u, d] of distances) for (const v of near[u]) {
      if (!distances.has(v)) distances.set(v, d + 1)
    }
    return distances
  })
  return {connected: hops[0].size === n,
    degree: ([a]) => near[a].size,
    distance: ([a, b]) => hops[a].get(b),
    reach: ([a, b]) => hops[a].has(b) ? 'yes' : 'unknown'}
}

// Exhaustive through five vertices per component (at most 2^10 edge
// subsets). A pair stays within the largest train donor's vertex count.
function components(n) {
  const all = ids(n).flatMap(b => ids(b).map(a => [a, b]))
  const unique = new Map()
  for (let mask = 0; mask < 2 ** all.length; mask++) {
    const pairs = all.filter((_, i) => mask & (1 << i))
    if (pairs.length >= n - 1 && measure(n, pairs).connected) unique.set(shape(pairs), pairs)
  }
  return [...unique.values()]
}

// One endpoint is rewired across components. Keep both graphs intact as
// a single family. Greedy matching uses each unlabeled topology at most once.
export function topologyPairs(excluded, maxVertices) {
  const parts = [2, 3, 4, 5].map(n => ({n, graphs: components(n)}))
  const used = new Set(excluded), seen = new Set(), output = []
  for (const left of parts) for (const right of parts) {
    const n = left.n + right.n
    if (right.n > left.n || n > maxVertices) continue
    for (const a of left.graphs) for (const b of right.graphs) {
      const before = a.concat(b.map(edge => edge.map(v => v + left.n)))
      const first = shape(before)
      if (used.has(first) || seen.has(first)) continue
      seen.add(first)
      find: for (const [i, edge] of before.entries()) for (const role of [0, 1]) {
        for (let v = 0; v < n; v++) {
          if ((v < left.n) === (edge[role] < left.n)) continue
          const after = before.with(i, edge.with(role, v))
          if (!measure(n, after).connected) continue
          const second = shape(after)
          if (used.has(second)) continue
          used.add(first)
          used.add(second)
          const group = hash(json([first, second]))
          output.push({group, split: splitFor(group), n, graphs: [before, after]})
          break find
        }
      }
    }
  }
  return output
}

// One fixed question across graphs and one fixed graph across questions.
// Unreachable distance has no supplied numeric interpretation.
export function contrasts(pair, task) {
  const {graphs, n, group} = pair
  const measures = graphs.map(graph => measure(n, graph))
  const args = ids(n).flatMap(a => task === 'degree' ? [[a]] : ids(n).filter(b => b !== a).map(b => [a, b]))
  const rows = measures.map((m, graph) => args.map(roles => ({graph, roles, answer: m[task](roles)})))
  const differs = (a, b) => a.answer !== undefined && b.answer !== undefined && a.answer !== b.answer
  const across = rows[0].map((r, i) => [r, rows[1][i]]).filter(([a, b]) => differs(a, b))
  assert(across.length, 'Missing changed-edge contrast')
  const edge = pick(across, [group, task, 'edge'])
  const endpoint = []
  for (const statements of rows) {
    const choices = statements.filter(r => !edge.includes(r))
    for (const [i, a] of choices.entries()) for (const b of choices.slice(i + 1)) {
      if (differs(a, b) && a.roles.filter((v, j) => v !== b.roles[j]).length === 1) endpoint.push([a, b])
    }
  }
  return {edge, ...(endpoint.length && {endpoint: pick(endpoint, [group, task, 'endpoint'])})}
}

// No parsing or text matching. Copy punctuation, words, whitespace and
// the original order of mentions verbatim, replacing the bound ranges only.
export function rebind(row, index, names) {
  assert(row.split === 'train' && row.directed === false && row.partial === false)
  const goal = index === null
  const clause = goal ? row.spans.goal : row.spans.edges[index]
  const slots = goal ? row.bindings.goal : row.bindings.edges[index]
  const original = goal ? row.goal : row.edges[index]
  const roles = ['subject', 'object'].slice(0, names.length)
  assert(clause && roles.length === Object.keys(slots).length && roles.length === names.length)
  const {say} = row.turns[clause.turn]
  const mentions = roles.map((role, i) => {
    assert(slots[role].length === 1 && names[i])
    const [span] = slots[role]
    assert(span.turn === clause.turn && say.slice(span.start, span.exclusiveEnd) === original[role])
    return {...span, name: names[i]}
  }).sort((a, b) => a.start - b.start)
  let text = '', cursor = clause.start
  for (const span of mentions) {
    assert(cursor <= span.start && span.start < span.exclusiveEnd && span.exclusiveEnd <= clause.exclusiveEnd)
    text += say.slice(cursor, span.start) + span.name
    cursor = span.exclusiveEnd
  }
  return text + say.slice(cursor, clause.exclusiveEnd)
}

export function donorPools(train) {
  const pools = Object.fromEntries(['train', 'held'].map(split =>
    [split, {edges: [], goals: {}, names: new Map()}]))
  const seen = new Set()
  const donors = []
  for (const row of train) {
    assert.equal(row.split, 'train', 'Original held data cannot be a donor')
    // v9 has a single consistent open-world contract and an independently
    // bounded statement for each edge. Use one layout per source graph.
    if (row.sourceDataset !== 'vsallm-graph-composition-v9' || row.turns.length !== row.edges.length + 1) continue
    assert(!seen.has(row.group))
    seen.add(row.group)
    donors.push(row)
  }
  // One complete donor parent per bucket of five in each task, before
  // choosing any wording. Stratify so rare tasks also have reserved donors.
  donors.sort((a, b) => a.group < b.group ? -1 : 1)
  const counts = {}
  for (const row of donors) {
    count(counts, row.sourceTask)
    const pool = pools[counts[row.sourceTask] % 5 ? 'train' : 'held']
    for (const [index, e] of row.edges.entries()) {
      assert.equal(rebind(row, index, [e.subject, e.object]), row.turns[index].say)
      pool.edges.push({row, index})
      for (const name of [e.subject, e.object]) pool.names.set(name, row.id)
    }
    assert.equal(rebind(row, null, [row.goal.subject, row.goal.object].filter(Boolean)), row.turns.at(-1).say)
    const list = pool.goals[row.sourceTask] ??= []
    list.push(row)
  }
  for (const name of pools.train.names.keys()) if (pools.held.names.has(name)) {
    pools.train.names.delete(name)
    pools.held.names.delete(name)
  }
  return pools
}

function layouts(statements, question) {
  const pack = (parts, layout) => {
    const turns = [], edges = []
    const spans = {edges: []}, references = []
    for (const [turn, clauses] of parts.entries()) {
      let say = ''
      for (const clause of clauses) {
        if (say.length) say += ' '
        const span = {turn, start: say.length, exclusiveEnd: say.length + clause.text.length}
        say += clause.text
        if (clause.edge) {
          spans.edges.push(span)
          edges.push({...clause.edge, turn})
          references.push(clause.reference)
        } else spans.goal = span
      }
      turns.push({say})
    }
    return {turns, edges, spans, layout, references}
  }
  return [pack([[...statements, question]], 'combined'), pack([statements, [question]], 'split'),
    pack([...statements, question].map(s => [s]), 'separate'),
    pack([statements.toReversed(), [question]], 'split-reversed')]
}

export function renderPair(pair, pool) {
  const {group, n, graphs} = pair
  const names = [...pool.names.keys()].map(name => [name, rank([group, name])])
    .sort((a, b) => a[1] - b[1]).slice(0, n).map(([name]) => name)
  assert.equal(names.length, n)
  const order = ids(graphs[0].length).sort((a, b) => rank([group, a]) - rank([group, b]))
  const statements = graphs.map(edges => order.map(i => {
    const {row, index} = pick(pool.edges, [group, i])
    const endpoints = edges[i].map(v => names[v])
    if (rank([group, i, 'roles']) % 2) endpoints.reverse()
    const [subject, object] = endpoints
    const {rel, polarity, weight} = row.edges[index]
    return {edge: {subject, object, rel, polarity, weight}, text: rebind(row, index, endpoints),
      reference: [row.id, index]}
  }))
  const output = []
  for (const task of ['degree', 'reach', 'distance']) {
    for (const [kind, siblings] of Object.entries(contrasts(pair, task))) {
      const donor = pick(pool.goals[task], [group, task, kind])
      const contrast = hash(json([group, task, kind]))
      for (const {graph, roles, answer} of siblings) {
        const args = roles.map(i => names[i])
        const goal = {rel: donor.goal.rel, subject: args[0], ...(args.length === 2 && {object: args[1]})}
        const question = {text: rebind(donor, null, args)}
        const parent = hash(json([contrast, graph, roles]))
        for (const {layout, references, ...episode} of layouts(statements[graph], question)) {
          const groupKey = hash(json(episode.edges.map(e => json([e.subject, e.object].sort())).sort()))
          output.push({...episode, id: hash(json([parent, layout])), sourceDataset: 'graphs-v1',
            sourceItemId: parent, sourceTask: task, group: groupKey, goal, answer, partial: false,
            answerOrigin: 'offline-graph', contrast, kind, layout, family: group,
            donors: {statements: references, goal: donor.id, names: names.map(name => pool.names.get(name))}})
        }
      }
    }
  }
  return output
}

function sourceRows() {
  const dir = join(base, 'graphs-v1')
  const meta = readFileSync(join(dir, 'manifest.json'))
  const {files, train, availability} = JSON.parse(meta)
  // In this exact version the train topologies cover every original held
  // topology. Blocking them all protects the original held cases without
  // consulting their goals, outcomes, utterances or edges.
  assert.equal(availability.unseenStructures, 0, 'Train-only topology exclusion is no longer sufficient')
  const bytes = readFileSync(join(dir, file))
  assert.equal(hash(bytes), files[file].sha256)
  const rows = []
  for (const line of gunzipSync(bytes).toString().trim().split('\n')) {
    const row = JSON.parse(line)
    if (row.split === 'train') rows.push(row)
  }
  assert.equal(rows.length, train)
  return {rows, sources: {'graphs-v1': hash(bytes), 'graphs-v1/manifest.json': hash(meta)}}
}

function summarize(rows) {
  const shapes = new Set(), graphs = new Map(), donors = new Set(), names = new Set()
  const tasks = {}, layouts = {}, sizes = {}
  const parents = new Map()
  for (const row of rows) {
    assert.equal(row.split, splitFor(row.group))
    if (!graphs.has(row.graphGroup)) {
      const key = graphShapes(row).graph
      assert(!shapes.has(key), 'Topology repeated across families')
      shapes.add(key)
      graphs.set(row.graphGroup, key)
      count(sizes, row.edges.length)
    }
    for (const e of row.edges) { names.add(e.subject); names.add(e.object) }
    for (const id of [row.donors.goal, ...row.donors.names, ...row.donors.statements.map(s => s[0])]) donors.add(id)
    count(layouts, row.layout)
    const prior = parents.get(row.sourceItemId)
    if (prior) {
      assert(prior.answer === row.answer && prior.graphGroup === row.graphGroup && json(prior.goal) === json(row.goal))
    } else {
      parents.set(row.sourceItemId, row)
      const counts = tasks[row.sourceTask] ??= {}
      count(counts, row.answer)
    }
  }
  const cases = [...parents.values()]
  const pairs = Object.values(Object.groupBy(cases, r => r.contrast))
  for (const [a, b, ...others] of pairs) {
    assert(b && !others.length && a.answer !== b.answer && a.group === b.group)
    assert.equal(a.kind === 'edge', a.graphGroup !== b.graphGroup)
  }
  assert.equal(distinct(rows.map(r => r.id)), rows.length)
  assert.equal(parents.size * 4, rows.length)
  return {shapes, donors, names, stats: {rows: rows.length, problems: parents.size,
    pairs: pairs.length, families: distinct(cases.map(r => r.group)), topologies: shapes.size,
    names: names.size, sourceParents: donors.size, tasks, layouts, graphEdgeCounts: sizes}}
}

export function buildContrasts(train, exclusions) {
  const original = new Set(train.map(row => graphShapes(row).graph))
  const maxVertices = Math.max(...train.map(r => distinct(r.edges.flatMap(e => [e.subject, e.object]))))
  const pools = donorPools(train)
  const pairs = topologyPairs(original, maxVertices)
  const rows = [], rejected = {}
  for (const pair of pairs) {
    const rendered = renderPair(pair, pools[pair.split])
    // Recompute the result independently on the materialized graph, verify
    // name bindings and filter every layout through the standard checks.
    const checks = selectGraphs(rendered, exclusions)
    if (checks.accepted.length !== rendered.length) {
      for (const reason of Object.keys(checks.rejected)) count(rejected, reason)
      continue
    }
    for (const {group, family, ...row} of checks.accepted) {
      rows.push({...row, graphGroup: group, group: family, split: pair.split})
    }
  }
  const fit = summarize(rows.filter(r => r.split === 'train'))
  const held = summarize(rows.filter(r => r.split === 'held'))
  assert(fit.stats.problems && held.stats.problems)
  for (const field of ['shapes', 'donors', 'names']) {
    for (const key of held[field]) assert(!fit[field].has(key), 'Cross-split overlap in ' + field)
  }
  for (const part of [fit, held]) for (const key of part.shapes) assert(!original.has(key))
  const diversity = {train: fit.stats, held: held.stats, excludedOriginalTopologies: original.size,
    crossSplit: {topologies: 0, names: 0, sourceParents: 0}}
  return {rows, diversity, offeredFamilies: pairs.length, rejectedFamiliesByReason: rejected}
}

function main(mode) {
  assert(['--inspect', '--write', '--verify'].includes(mode))
  const {rows: train, sources} = sourceRows()
  const exclusions = loadExclusions()
  const {rows, ...analysis} = buildContrasts(train, exclusions)
  const bytes = gzipSync(rows.map(row => json(row) + '\n').join(''), {level: 9})
  console.log(json({bytes: bytes.length, ...analysis}))
  if (mode === '--inspect') return
  const folder = join(base, batch)
  const paths = [builder, 'training/data/build-circuit-graphs.mjs', 'training/quality/circuit-hygiene.mjs',
    'training/quality/inspect-graph-diversity.mjs', 'src/vendor/nlu/reader-input.mjs']
  const generator = Object.fromEntries(paths.map(name => [name, hash(readFileSync(join(REPO_ROOT, name)))]))
  const git = (...args) => execFileSync('git', ['-C', REPO_ROOT, ...args])
  const generatorCommit = mode === '--verify' ? JSON.parse(readFileSync(join(folder, 'manifest.json'))).generatorCommit :
    git('rev-parse', 'HEAD').toString().trim()
  assert(/^[0-9a-f]{40}$/.test(generatorCommit))
  if (mode === '--write') {
    for (const [name, digest] of Object.entries(generator)) {
      assert.equal(hash(git('show', generatorCommit + ':' + name)), digest, 'Commit the generator before writing')
    }
  }
  const {train: fit, held} = analysis.diversity
  const manifest = {model, batch, status: 'controlled-structural-diagnostic', sources, generatorCommit, generator,
    ...analysis, train: fit.rows, held: held.rows, exclusionFiles: exclusions.files,
    files: {[file]: {sha256: hash(bytes), rows: rows.length}}}
  const readme = `# proceduralVSA / graph-contrasts-v1

Astra built ${fit.problems} train and ${held.problems} diagnostic graph questions, each in four message layouts (${fit.rows} and ${held.rows} conversations). Use this batch alone for the contrast experiment. Every donor comes from the train partition of graphs-v1 and retains its attribution. Prior use of that batch means these are seen language forms. No original held case supplies a graph or wording.

## Controlled changes

Keep only the original v9 single-statement layout as a donor because all clauses are separately bounded and share open-world graph semantics. Every fifth donor parent in digest order within each task supplies diagnostic wording only. Remove names shared across pools. Replace unique annotated name spans in the original clauses. All other characters are verbatim. Only the separating space and message boundaries change. Donors record source row IDs, with zero-based edge indices for statements.

Enumerate connected undirected components of two through five vertices (at most 1,024 subsets per component size). Pair two components within the largest training vertex count. Move one edge endpoint to join them without losing any vertex. Keep one representative per topology and reject all original shapes, including every shape present in the original held partition according to the pinned manifest. The family digest fixes the split before rendering. One bucket in five is diagnostic. Reject the entire family on a hygiene failure.

For each task compare a fixed question before and after the edge change. Also compare two questions differing in a single endpoint on one fixed graph. Keep only different outcomes. Each problem occurs in combined, split, separate and reverse-edge-order split form. Count each sourceItemId once for semantic coverage. The contrast ID identifies two problems. A group is one inseparable topology pair. graphGroup identifies the named graph.

## Label limits

Only turns are language inputs. A declared typed diagnostic receives edges and goal. All links are undirected and unweighted. Each vertex occurs on a link. No observed route means unknown. Distances are labeled only for connected endpoints. Two offline checks verify outcomes on numeric and rendered graphs. No program, inference path, goal selection rule or hidden answer belongs in model input.

Report recovery of the general procedure separately from learned selection, argument binding and end-to-end execution. Report both-correct contrast pairs, stability under order and layout, and performance per task. New graph topology alone cannot establish transfer to natural language or a new task family. Verify with node training/data/build-graph-contrasts.mjs --verify from vsaLLM.
`
  const output = {[file]: bytes, 'manifest.json': JSON.stringify(manifest, null, 2) + '\n', 'README.md': readme}
  if (mode === '--write') {
    assert(!existsSync(folder), 'Batch already exists')
    mkdirSync(join(folder, 'fit'), {recursive: true})
    for (const [name, data] of Object.entries(output)) writeFileSync(join(folder, name), data, {flag:'wx'})
  } else {
    for (const [name, data] of Object.entries(output)) assert.equal(hash(readFileSync(join(folder, name))), hash(data), name)
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) main(process.argv[2] ?? '--inspect')
