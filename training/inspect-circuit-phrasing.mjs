// Offline, split=train only. The default uses soplang-nlu segmentation and
// lexical metadata. --syntax additionally runs the actual syntacticChunker
// once on each selected whole turn. No inference policy or answer is scored.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {existsSync, readdirSync, readFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {parseArgs} from 'node:util'
import {gunzipSync} from 'node:zlib'
import {SOPWORLDS_ROOT} from '../scripts/workspace-root.mjs'
import {readerInput, wordsOf} from '../src/vendor/nlu/reader-input.mjs'
import {classesOf, numberOf} from '../src/vendor/nlu/words.mjs'
import {PP_MARKERS, COORD_CONJUNCTIONS, SUBORDINATORS} from '../src/kb/grammar.mjs'
import {parseNumberToken} from '../src/kb/units.mjs'
import {arithmeticTarget} from '../src/vsa/arithmetic-circuits.mjs'
import {graphShapes} from './inspect-graph-diversity.mjs'

const key = JSON.stringify
const fold = word => word.normalize('NFKC').toLowerCase()
const tokens = text => wordsOf(text).map(t => ({...t, text:fold(t.text)}))
const texts = text => tokens(text).map(t => t.text)

// A value is a quantity here only if explicit. The serving number reader
// also returns 1 for indefinite articles. Report that ambiguity separately.
function grammar(word) {
  const n = Object.hasOwn(Object.prototype, word) ? null : numberOf(word)
  if (Number.isFinite(Number(word)) || n?.kind === 'cardinal') return 'quantity'
  const tags = classesOf(word)
  if (tags.length) return tags.join('+')
  if (PP_MARKERS.has(word)) return 'preposition'
  if (COORD_CONJUNCTIONS.has(word)) return 'coordination'
  if (SUBORDINATORS.has(word)) return 'subordination'
  return 'content'
}

function entityNames(row) {
  // No capitalization heuristic. Where only an entity label is supplied,
  // whole-token equality is approximate and longest matches take priority.
  const names = row.lookup ? [row.lookup.query] : []
  if (row.edges) for (const e of row.edges) names.push(e.subject,e.object)
  if (row.premises) {
    for (const p of [...row.premises,row.conclusion]) names.push(p.subject,p.object,p.prop)
  }
  return names.filter(s => typeof s === 'string').map(texts).filter(a => a.length)
    .sort((a,b) => b.length - a.length)
}

function lexicalForms(words, names, updates, boundaries) {
  const masked = [], frame = [], categories = []
  let article = false, explicitOne = false
  for (let i = 0; i < words.length;) {
    const {text,start} = words[i]
    const span = updates.find(u => u.start === start)
    const match = names.find(parts => parts.every((s,j) => words[i+j]?.text === s))
    // Do not replace an unlabeled identical string with the value of an
    // update from a different position or turn. Avoid partial token masks.
    const end = span ? words.findIndex(w => w.end === span.exclusiveEnd) : -1
    const mention = end >= i || Boolean(match)
    const tag = mention ? 'entity' : grammar(text)
    if (!mention && classesOf(text).includes('article') && parseNumberToken(text) === 1) article = true
    if (tag === 'quantity' && parseNumberToken(text) === 1) explicitOne = true
    masked.push(mention || tag === 'quantity' ? [tag] : text)
    // Adjacent open-class words form a single content slot. This hides
    // single-use names, objects and modifiers but can also merge different
    // predicates. Count detailed chunk patterns separately when requested.
    if (i && boundaries.has(start)) {
      frame.push(['segment'])
      categories.push('segment')
    }
    if (tag !== 'content' || categories.at(-1) !== 'content') {
      frame.push(mention || tag === 'quantity' || tag === 'content' ? [tag] : text)
      categories.push(tag)
    }
    i = end >= i ? end + 1 : i + (match?.length ?? 1)
  }
  return {literal:words.map(w => w.text),masked,frame,categories,article,explicitOne}
}

// Clip by the source offsets of the original reading. No second read on
// masked text, and no word, absolute index, span width or marker text in
// the signature. Preserve argument links and changes of request.
function syntaxForm(chunks,start,end) {
  const selected = chunks.filter(c => c.start < end && c.end > start)
  const indices = new Map(selected.map((c,i) => [c.id,i]))
  return selected.map((c,i) => [c.kind,c.role,c.form,Boolean(c.negated),Boolean(c.marker),
    i > 0 && c.request !== selected[i-1].request,
    c.verb ? indices.get(c.verb) ?? 'external' : null])
}

function forms() {
  const bins = new Map(), structures = new Map()
  return {
    add(value,parent,structure) {
      const k = key(value)
      if (!bins.has(k)) bins.set(k,{count:0,parent,structure})
      const b = bins.get(k)
      b.count++
      if (b.parent !== parent) b.multiParent = true
      if (structure != null) {
        if (b.structure !== structure) b.multiStructure = true
        if (!structures.has(structure)) structures.set(structure,k)
        else if (structures.get(structure) !== k) structures.set(structure,null)
      }
    },
    summary() {
      let largest = 0, rowsSharedAcrossParents = 0, rowsInMultipleStructures = 0
      for (const b of bins.values()) {
        largest = Math.max(largest,b.count)
        if (b.multiParent) rowsSharedAcrossParents += b.count
        if (b.multiStructure) rowsInMultipleStructures += b.count
      }
      return {distinct:bins.size,largest,rowsSharedAcrossParents,
        ...(structures.size && {rowsInMultipleStructures,
          structuresWithOneForm:[...structures.values()].filter(v => v !== null).length})}
    }
  }
}

function scope() {
  const bins = new Map(), parents = new Set(), structures = new Map()
  let rows = 0, articleReadAsOne = 0, articleAndExplicitOne = 0
  return {
    add({article,explicitOne,...wording},parent,structure) {
      rows++
      parents.add(parent)
      if (structure != null) {
        if (!structures.has(structure)) structures.set(structure,{parent,rows:0})
        const shape = structures.get(structure)
        shape.rows++
        if (shape.parent !== parent) shape.multiParent = true
      }
      if (article) articleReadAsOne++
      if (article && explicitOne) articleAndExplicitOne++
      for (const [name,value] of Object.entries(wording)) {
        if (!bins.has(name)) bins.set(name,forms())
        bins.get(name).add(value,parent,structure)
      }
    },
    summary() {
      const single = [...structures.values()].filter(s => !s.multiParent)
      return {rows,parents:parents.size,structures:structures.size,
        singleParentStructures:single.length,rowsOnSingleParentStructures:single.reduce((n,s) => n+s.rows,0),
        articleReadAsOne,articleAndExplicitOne,
        ...Object.fromEntries([...bins].map(([name,h]) => [name,h.summary()]))}
    }
  }
}

// The label describes the task associated with an utterance. For changes
// use just the current source, slots and replacement flags. Absolute dialog
// positions and unrelated changes would inflate the number of structures.
function structure(row,updates) {
  if (row.expression) return arithmeticTarget(row.expression).id
  if (row.edges && row.goal) return key([row.goal.rel,graphShapes(row).query])
  if (row.lookup) return key([row.lookup.source,row.lookup.field,row.lookup.direction])
  if (updates.length) return key([row.sourceDataset,
    updates.map(u => key([u.service,u.slot,Boolean(u.previous)])).sort()])
  if (row.premises) {
    const ids = new Map()
    function id(value) {
      if (value == null) return null
      if (!ids.has(value)) ids.set(value,ids.size)
      return ids.get(value)
    }
    return key([...row.premises,row.conclusion].map(p =>
      [p.rel,id(p.subject),id(p.object),id(p.prop),p.polarity,p.weight]))
  }
  return null
}

export function inspectPhrasing(rows, reader = null) {
  const summaries = new Map()
  let unalignedUpdates = 0, updates = 0, noSegments = 0
  for (const row of rows) {
    if (row.split !== 'train') continue
    const turns = row.turns ?? [{say:row.say}]
    assert(turns.length && row.group != null)
    const names = entityNames(row)
    for (const [turn,{say}] of turns.entries()) {
      const final = turn === turns.length - 1
      const annotations = row.updates?.filter(u => u.turn === turn) ?? []
      if (!final && !annotations.length && !row.premises && !row.expression && !row.edges) continue
      const words = tokens(say)
      for (const u of annotations) {
        assert(say.slice(u.start,u.exclusiveEnd) === u.value, 'Invalid annotated span')
        updates++
        if (!words.some(w => w.start === u.start) || !words.some(w => w.end === u.exclusiveEnd)) unalignedUpdates++
      }
      const {segments} = readerInput(say,{segments:true})
      const boundaries = new Set(segments.slice(1).map(s => words.find(w => w.start >= s.start)?.start))
      const chunks = reader?.read(say).chunks
      const task = structure(row,annotations)
      function record(label,start = 0,end = say.length) {
        const local = words.filter(w => w.start >= start && w.end <= end)
        const details = lexicalForms(local,names,annotations,boundaries)
        if (chunks) details.syntax = syntaxForm(chunks,start,end)
        if (!summaries.has(label)) summaries.set(label,scope())
        summaries.get(label).add(details,row.group,task)
      }
      if (final) {
        record('finalTurns')
        if (segments.length) record('finalSegments',segments.at(-1).start,segments.at(-1).end)
        else noSegments++
      }
      if (row.expression || row.premises || row.edges) {
        const setup = final ? segments.slice(0,-1) : segments
        for (const part of setup) record('setupSegments',part.start,part.end)
      }
      if (annotations.length) {
        record('labeledTurns')
        if (annotations.some(u => u.previous)) record('replacementTurns')
      }
    }
  }
  return {noSegments,updates,unalignedUpdates,...Object.fromEntries([...summaries].map(([k,v]) => [k,v.summary()]))}
}

async function main() {
  const {values} = parseArgs({options:{syntax:{type:'boolean'},batch:{type:'string',multiple:true}}})
  const root = join(SOPWORLDS_ROOT,'sop-llm-dataset/datasets/common/simulation/batches/vsaLLM')
  const selected = new Set(values.batch)
  const reading = values.syntax && await (await import('../scripts/circuit-runtime.mjs')).openReader()
  const report = {split:'train',chunker:reading?.chunker,wasm:reading?.wasm,batches:{}}
  for (const folder of readdirSync(root,{withFileTypes:true}).filter(d => d.isDirectory())) {
    for (const batch of readdirSync(join(root,folder.name))) {
      if (selected.size && !selected.has(batch)) continue
      const dir = join(root,folder.name,batch), file = 'fit/train.jsonl.gz'
      if (!existsSync(join(dir,file))) continue
      const manifest = JSON.parse(readFileSync(join(dir,'manifest.json')))
      const bytes = readFileSync(join(dir,file))
      const sha256 = createHash('sha256').update(bytes).digest('hex')
      assert.equal(sha256,manifest.files[file].sha256)
      const rows = gunzipSync(bytes).toString().trim().split('\n').map(JSON.parse)
      assert.equal(rows.length,manifest.files[file].rows)
      const result = inspectPhrasing(rows,reading?.reader)
      assert.equal(result.finalTurns.rows,manifest.train)
      report.batches[folder.name + '/' + batch] = {sha256,...result}
    }
  }
  const count = Object.keys(report.batches).length
  assert(count && (!selected.size || count === selected.size), 'Missing training batch')
  console.log(JSON.stringify(report,null,2))
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) await main()
