// Local, rebuildable fits. Submit via pworker. Verification also runs on a
// cache hit. Neither model selection nor inference can see this registry.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {readFileSync,existsSync,mkdirSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {fitKey,reusableFit} from './cache.mjs'
import {source} from './specialist-run.mjs'
import {digest} from '../scripts/fit-assets.mjs'
import {REPO_ROOT,SOPWORLDS_ROOT} from '../scripts/workspace-root.mjs'

const root=REPO_ROOT, data=join(SOPWORLDS_ROOT,'sop-llm-dataset/datasets/common/simulation/batches')
const bytes=file=>readFileSync(join(root,file))
const sources={
  facts:['deductionVSA','relations-v1'],
  arithmetic:['proceduralVSA','arithmetic-v1'],
  formulas:['proceduralVSA','compositions-v1'],
  graphs:['proceduralVSA','graphs-v1'],
  updates:['vsaLLM','updates-v1'],
  memory:['vsaLLM','dialogue-v1'],
  knowledge:['vsaLLM','knowledge-v1']
}
export const stages={
  derive:{model:'deductionVSA',task:'deduction',inputs:['facts']},
  solve:{model:'proceduralVSA',task:'composition',inputs:['arithmetic','formulas'],flags:['--extended'],reading:true},
  collections:{model:'proceduralVSA',task:'collections',inputs:['graphs']},
  updates:{model:'vsaLLM',task:'update-head',inputs:['updates'],reading:true},
  dialogue:{model:'vsaLLM',task:'dialogue',inputs:Object.keys(sources),reading:true,
    requires:['derive','solve','collections','updates']}
}
const verified=new Map()
function check(id) {
  if (!verified.has(id)) {
    const [model,batch]=sources[id]
    const {provenance}=source(model,batch)
    verified.set(id,{model,batch,sha256:provenance.checks.sha256,
      manifest:digest(readFileSync(join(data,'vsaLLM',model,batch,'manifest.json')))})
  }
  return verified.get(id)
}

function keyFor(stage,dependencies) {
  const entry='training/'+stage.model+'/fit-'+stage.task+'.mjs'
  const inputs={datasets:stage.inputs.map(check),dependencies}
  if (stage.reading) {
    const base=join(SOPWORLDS_ROOT,'wireVM-webmeet/models')
    inputs.syntax=digest(readFileSync(join(base,'textVSA/weights/chunker-i8.sc.gz')))
    inputs.wasm=digest(readFileSync(join(base,'common/assets/kernels.wasm')))
  }
  if (stage.task==='dialogue') {
    inputs.catalog=digest(readFileSync(join(SOPWORLDS_ROOT,'nlu-demo/docs/vsaLLM/assets/knowledge/index.json')))
    inputs.align=digest(bytes('training/data/align-circuit-slots.py'))
    inputs.recall=digest(bytes('training/data/extract-circuit-recall.py'))
    inputs.upstream=digest(readFileSync(join(data,'vsallm-public-train-v7/sources.json')))
    inputs.python=execFileSync('python3',['--version'],{encoding:'utf8'}).trim()
  }
  return fitKey({entries:[entry],inputs,options:{flags:stage.flags??[]}})
}

export function build(target,{inspect=false}={}) {
  assert(Object.hasOwn(stages,target),'Unknown fit target')
  mkdirSync(join(root,'runs'),{recursive:true})
  const complete=new Map()
  function visit(id) {
    if (complete.has(id)) return complete.get(id)
    const stage=stages[id], flags=[...(stage.flags??[])], deps={}
    for (const prior of stage.requires??[]) {
      const dep=visit(prior)
      if (!dep) return null
      flags.push('--'+prior+'='+dep.name)
      deps[prior]=dep.sha256
    }
    const key=keyFor(stage,deps)
    const name=id+'-'+key.sha256, folder=join(root,'runs',name)
    const reuse=reusableFit(folder,key)
    console.log(JSON.stringify({stage:id,name,reuse}))
    if (!reuse) {
      if (inspect) return null
      assert(!existsSync(folder),'Incomplete or corrupt artifact. Keep it for diagnosis and move it out of the active run path.')
      const args=[key.entries[0],name,...flags]
      const options={cwd:root,stdio:'inherit',env:{...process.env,VSA_FIT_KEY:JSON.stringify(key)}}
      execFileSync(process.execPath,[...args,'--trial'],options)
      execFileSync(process.execPath,args,options)
      assert(reusableFit(folder,key),'Fit did not produce a complete verified artifact')
      assert.deepEqual(keyFor(stage,deps),key,'Inputs changed during training')
    }
    const result=JSON.parse(readFileSync(join(folder,'results.json')))
    const artifact={name,sha256:result.profile.sha256}
    complete.set(id,artifact)
    return artifact
  }
  return visit(target)
}
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href===import.meta.url) {
  const [target,...flags]=process.argv.slice(2)
  assert(flags.every(f=>f==='--inspect'))
  const result=build(target,{inspect:flags.includes('--inspect')})
  if (result) console.log(JSON.stringify({completed:target,...result}))
}
