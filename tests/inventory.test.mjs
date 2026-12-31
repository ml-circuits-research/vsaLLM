import assert from 'node:assert/strict'
import {test} from 'node:test'
import {inventory} from '../proceduralMemory/inventory.mjs'

test('count distinct procedures across segments without crediting failed calls or composed identifiers',()=>{
  const sources={math:{library:[{id:'one'},{id:'unused'}]},deduce:{library:[{id:'rule'}]},collections:{library:[{id:'test'}]}}
  const trace={parts:[
    {trace:{derivation:{derived:[{id:'rule'}]},solution:{calls:[{id:'one',result:0},{id:'unused',result:null}]}}},
    {trace:{solution:{id:'test',status:'returned',result:false}}},
    {trace:{solution:{id:'composite',status:'returned',calls:[{id:'one',result:1}]}}}
  ]}
  const report={predictions:[{steps:[{trace}]}]}
  const data=inventory(sources,report)
  assert.equal(data.available,4)
  assert.equal(data.distinctExecuted,3)
  assert.equal(data.totals.math.executed,2)
  assert.equal(data.totals.collections.executed,1)
  assert.throws(()=>inventory({...sources,collections:{library:[]}},report))
})
