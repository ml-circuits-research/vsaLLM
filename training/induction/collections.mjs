// Typed bottom-up synthesis against outcomes from independent training
// worlds. Only the external task label groups the demonstrations. No task
// name, answer, relation symbol or example identifier enters a program.
import {collectionInputs, collectionInputsFor, collectionOperators, collectionNode, collectionValue, collectionProgram, runCollection} from '../../src/execution/collections.mjs'
import {get} from '../../src/wires/slots.mjs'

// The graph batches annotate only observed numeric answers. Their two
// reachability verdicts describe presence and absence in the supplied
// pairs. New sources with unobserved goals need independent evidence labels.
// This conversion scores typed execution offline. It never emits a reply.
export function matchesCollectionOutcome(result, answer) {
  if (Number.isSafeInteger(answer)) return result === answer
  if (answer === 'yes') return result === true
  return (answer === 'unknown' || answer === 'no') && result === false
}

function example(row) {
  if (row?.split !== 'train' || row.partial || typeof row.group !== 'string' || !row.group.trim() || !row.goal?.rel ||
      !Array.isArray(row.edges) || !row.edges.length ||
      !['yes', 'unknown', 'no'].includes(row.answer) && !Number.isSafeInteger(row.answer)) return null
  const source = row.edges[0]
  if (row.edges.some(e => !e.rel || e.rel !== source.rel || e.scope !== source.scope ||
      e.polarity !== 'mod.pos' || e.weight !== 'wt.all' || e.prop !== undefined)) return null
  const pairs = row.edges.map(e => [e.subject, e.object])
  const values = [row.goal.subject]
  if (row.goal.object !== undefined) values.push(row.goal.object)
  const env = collectionInputsFor(pairs, values)
  return env && {pairs, values, env, answer: row.answer, group: row.group}
}

// Prune only algebraic identities and expressions too expensive to reach a
// scalar return. For one binary input, transposition distributes over union
// and is an involution: all further pair expressions repeat an earlier one.
function canonical(name, a, b) {
  if (name === 'transpose') return !a.cost
  if (name === 'merge') return a.cost + b.cost <= 1 && a.id < b.id
  if (name === 'union') return a.id < b.id
  if (name === 'scan') return b.id !== 'item'
  return true
}

function* expressions(arity, maxCost) {
  const layers = [Object.groupBy(collectionInputs(arity), e => e.type)]
  for (let cost = 1; cost <= maxCost; cost++) {
    const layer = Object.create(null)
    for (const {name, inputs, output} of collectionOperators) {
      for (let i = 0; i < cost; i++) {
        const j = cost - i - 1
        if (inputs.length === 1 && j) continue
        const left = layers[i][inputs[0]] ?? []
        const right = inputs.length === 1 ? [undefined] : layers[j][inputs[1]] ?? []
        for (const a of left) for (const b of right) {
          if (!canonical(name, a, b)) continue
          const e = collectionNode(name, a, b)
          if (!e) continue
          if (!e.free && (output === 'num' || output === 'bool')) {
            if (e.mask === (1 << (arity + 1)) - 1) yield e
            continue
          }
          const remaining = output === 'members' ? (e.free ? 3 : 1) : output === 'flags' ? 1 : 2
          if (cost + remaining <= maxCost) (layer[output] ??= []).push(e)
        }
      }
    }
    layers.push(layer)
  }
}

export function induceCollections(rows, {maxCost = 9, onSearch = () => {}} = {}) {
  if (!Number.isSafeInteger(maxCost) || maxCost < 1) throw Error('Invalid collection search budget')
  const families = new Map()
  for (const row of rows) {
    const item = example(row)
    if (!item) continue
    const key = JSON.stringify([row.goal.rel, item.values.length])
    if (!families.has(key)) families.set(key, [])
    families.get(key).push(item)
  }
  const found = new Map()
  for (const [key, examples] of families) {
    const [rel, arity] = JSON.parse(key)
    const groups = new Set(examples.map(x => x.group))
    const answers = new Set(examples.map(x => Number.isSafeInteger(x.answer) ? x.answer : x.answer === 'yes'))
    const report = {rel, arity, maxCost, examples: examples.length, groups: groups.size,
      outcomes: answers.size, checked: 0, cost: null, matched: 0, ids: []}
    if (groups.size < 2 || answers.size < 2) {
      onSearch({...report, status: 'insufficient-variation'})
      continue
    }
    // Put one witness per outcome first, but check every surviving candidate
    // against every annotation, including alternative orderings of a relation.
    const probes = [...answers].map(v => examples.find(x => matchesCollectionOutcome(v,x.answer)))
    const sorted = [...new Set([...probes, ...examples])]
    const output = [...answers].some(Number.isSafeInteger) ? 'num' : 'bool'
    for (const expr of expressions(arity, maxCost)) {
      if (report.cost !== null && expr.cost > report.cost) break
      if (expr.type !== output) continue
      report.checked++
      if (!sorted.every(x => matchesCollectionOutcome(collectionValue(expr, x.env), x.answer))) continue
      report.cost = expr.cost
      report.matched++
      const program = collectionProgram(expr, arity)
      report.ids.push(program.id)
      if (!found.has(program.id)) found.set(program.id, {program, support: new Set()})
      for (const group of groups) found.get(program.id).support.add(group)
    }
    onSearch({...report, status: report.matched ? 'consistent' : 'no-consistent-program'})
  }
  return [...found.keys()].sort().map(id => {
    const {program, support} = found.get(id)
    return {...program, support: support.size, maxCost}
  })
}

// Multiple minimum-cost programs may fit the same observations. Do not
// teach an arbitrary tie-break or use predictions as targets.
export function collectionTargets(library, row, ids) {
  const x = example(row)
  if (!x) return []
  const output = Number.isSafeInteger(x.answer) ? 'num' : 'bool'
  return library.filter(p => p.arity === x.values.length &&
    (ids ? ids.includes(p.id) : get(p.wires[1], 'return_type') === output) &&
    matchesCollectionOutcome(runCollection(p, x.pairs, x.values), x.answer)).map(p => p.id)
}
