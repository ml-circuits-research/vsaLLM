// Audit only. All labels used to mask wording stay outside runtime.
// No scalar quality score. Count concentration and generalization separately.
import {readFileSync,readdirSync,existsSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {join,resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import assert from 'node:assert/strict'
import {REPO_ROOT, SOPWORLDS_ROOT} from '../../scripts/workspace-root.mjs'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {parseNumberToken} from '../../src/reading/numbers.mjs'
import {arithmeticTarget} from '../induction/arithmetic.mjs'
import {graphShapes} from './inspect-graph-diversity.mjs'

const key = JSON.stringify
const words = s => wordsOf(String(s)).map(w=>w.text.normalize('NFKC').toLowerCase())
const group = (m,k) => m.set(k,(m.get(k)??0)+1)
function histogram(list) {
  const counts=new Map()
  for (const k of list) group(counts,k)
  const peak = [...counts.values()].reduce((a,b)=>Math.max(a,b),0)
  return {distinct:counts.size,largest:peak,largestShare:list.length?peak/list.length:null}
}
function present(tokens,target,i) {
  return target.length>0 && target.every((s,j)=>s===tokens[i+j])
}
function measure(row) {
  const inputs = (row.turns??[{say:row.say}]).map(t=>words(t.say))
  const question = inputs.at(-1)
  const names = []
  let structure,answer
  if (row.expression) {
    structure = arithmeticTarget(row.expression).id
    answer = row.result
  } else if (row.edges && row.goal) {
    for (const e of row.edges) names.push(words(e.subject),words(e.object))
    structure=[row.goal.rel,graphShapes(row).query]
    answer=row.answer
  } else if (row.premises) {
    const referents = new Map()
    function id(s) {
      if (s==null) return null
      names.push(words(s))
      if (!referents.has(s)) referents.set(s,referents.size)
      return referents.get(s)
    }
    const signature = p=>[p.rel,id(p.subject),id(p.object),id(p.prop),p.polarity??null,p.weight??null]
    structure = [row.premises.map(signature),signature(row.conclusion)]
    answer = row.verdict
  } else if (row.lookup) {
    const {source,field,direction,query} = row.lookup
    names.push(words(query))
    structure=[source,field,direction]
    answer=row.answer
  } else if (row.updates) {
    structure = row.updates.map(u=>[u.service,u.slot,u.turn,u.previous?.turn??null])
    for (const u of row.updates) names.push(words(u.value))
  } else if (row.action==='recall') {
    const target=words(row.answer)
    structure=[]
    for (const [t,line] of inputs.slice(0,-1).entries()) {
      for (let i=0;i<line.length;i++) if (present(line,target,i)) {
        structure.push([inputs.length-t-1,i,target.length])
      }
    }
    answer=row.answer
    const prior = new Set(inputs.slice(0,-1).flat())
    for (const term of question) if (prior.has(term)) names.push([term])
  } else throw Error('Unknown supervision structure')
  // Replace entire labeled mentions, not substrings. Use only the part
  // being compared to assign local identifiers. No parsing or tagger.
  const longest=names.filter(x=>x.length).sort((a,b)=>b.length-a.length)
  function mask(tokens) {
    const ids=new Map(),result=[]
    for(let i=0;i<tokens.length;) {
      const mention=longest.find(n=>present(tokens,n,i))
      const value=parseNumberToken(tokens[i])
      if (!mention && !Number.isFinite(value)) { result.push(tokens[i++]); continue }
      const identity=key(mention??value)
      if(!ids.has(identity)) ids.set(identity,ids.size)
      result.push([mention?'mention':'quantity',ids.get(identity)])
      i+=mention?.length??1
    }
    return key(result)
  }
  return {split:row.split,parent:row.group,prompt:key(inputs),question:key(question),masked:mask(question),
    shape:key(structure),answer:key(answer)}
}

export function inspectDiversity(rows) {
  const all=rows.map(measure)
  const train=all.filter(r=>r.split==='train'),held=all.filter(r=>r.split==='held')
  assert(train.length && held.length && all.length===train.length+held.length)
  const result={train:train.length,held:held.length}
  for(const field of ['parent','prompt','question','masked','shape','answer']) {
    const values=train.map(r=>r[field]).filter(x=>x!==undefined)
    if(!values.length) continue
    const known=new Set(values)
    const kept=held.map(r=>r[field]).filter(x=>x!==undefined)
    const novel=kept.filter(v=>!known.has(v))
    result[field]={...histogram(values),unseenHeldRows:novel.length,unseenHeldDistinct:new Set(novel).size}
  }
  assert.equal(result.parent.unseenHeldRows,held.length)
  const shapes=new Map(),forms=new Map()
  for(const r of train) {
    if(!shapes.has(r.shape)) shapes.set(r.shape,new Set())
    if(!forms.has(r.masked)) forms.set(r.masked,new Set())
    shapes.get(r.shape).add(r.masked)
    forms.get(r.masked).add(r.shape)
  }
  result.shapesWithSingleWording=[...shapes.values()].filter(s=>s.size===1).length
  result.wordingsWithSingleShape=[...forms.values()].filter(s=>s.size===1).length
  return result
}

function historicalArithmetic(folder) {
  const batch=join(folder,'..','vsallm-public-train-v7')
  const file='authored/train.jsonl.gz'
  const spec=JSON.parse(readFileSync(join(batch,'manifest.json'))).files[file]
  const bytes=readFileSync(join(batch,file))
  assert.equal(createHash('sha256').update(bytes).digest('hex'),spec.sha256)
  const rows=gunzipSync(bytes).toString().trim().split('\n').map(s=>JSON.parse(s))
  assert.equal(rows.length,spec.rows)
  const raw=execFileSync(process.env.CIRCUIT_PYTHON||join(process.env.HOME,'nlp-venv/bin/python'),
    ['-B',join(REPO_ROOT,'training/data/extract-circuit-arithmetic.py')],{maxBuffer:32*1024*1024})
  const verified=raw.toString().trim().split('\n').map(s=>JSON.parse(s))
  const formulas=new Map(verified.map(v=>[v.sourceItemId,v.expression]))
  const source=rows.filter(r=>r.sourceDataset===verified[0].sourceDataset)
  const expressions=source.map(r=>formulas.get(r.sourceItemId)).filter(Boolean)
  const counts=xs=>Object.fromEntries(Object.entries(Object.groupBy(xs,x=>x[0])).map(([k,v])=>[k,v.length]))
  return {source:spec.sha256,rows:source.length,exact:expressions.length,
    outer:counts(expressions),single:counts(expressions.filter(x=>!x.slice(1).some(Array.isArray)))}
}

function main() {
  const folder=join(SOPWORLDS_ROOT,'sop-llm-dataset/datasets/common/simulation/batches/vsaLLM')
  if (process.argv.includes('--historical-mawps')) {
    console.log(JSON.stringify(historicalArithmetic(folder)))
    return
  }
  const report={}
  for(const model of readdirSync(folder,{withFileTypes:true}).filter(e=>e.isDirectory())) {
    for(const batch of readdirSync(join(folder,model.name))) {
      const dir=join(folder,model.name,batch)
      const file='fit/train.jsonl.gz'
      if(!existsSync(join(dir,file))) continue
      const spec=JSON.parse(readFileSync(join(dir,'manifest.json'))).files[file]
      const bytes=readFileSync(join(dir,file))
      assert.equal(createHash('sha256').update(bytes).digest('hex'),spec.sha256)
      const rows=gunzipSync(bytes).toString().trim().split('\n').map(line=>JSON.parse(line))
      assert.equal(rows.length,spec.rows)
      report[model.name+'/'+batch]={sha256:spec.sha256,...inspectDiversity(rows)}
    }
  }
  console.log(JSON.stringify(report,null,2))
}
if(process.argv[1] && pathToFileURL(resolve(process.argv[1])).href===import.meta.url) main()
