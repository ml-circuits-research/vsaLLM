import {test} from 'node:test'
import assert from 'node:assert/strict'
import {learnProjections,signature} from '../training/induction/projections.mjs'

test('resolve arbitrary fields from cited records only and withhold ties and contradictions', async()=>{
  const lookup={source:'source',field:'opaque',direction:'out',query:'entity'}
  const first={split:'train',action:'lookup',lookup,evidenceId:'one',answer:3}
  const next={...first,evidenceId:'two',answer:5}
  const kb={find:async()=>({status:'found',records:[
    {id:'one',source:'catalog',fields:{other:3,sample:3}},
    {id:'two',source:'catalog',fields:{other:2,sample:[5,7]}}
  ]})}
  assert.equal((await learnProjections([first,{...next,split:'held'}],kb)).bindings.size,0)
  const learned=await learnProjections([first,next],kb)
  assert.equal(learned.bindings.get(signature(lookup)),'sample')
  assert.equal((await learnProjections([first,next,{...next,answer:2}],kb)).bindings.size,0)
  assert.equal((await learnProjections([first,next],{find:async()=>({status:'incomplete'})})).bindings.size,0)
})
