import assert from 'node:assert/strict'
import test from 'node:test'
import {projectUpdates} from '../training/data/build-circuit-updates.mjs'

function example() {
  const first = {turn:0,start:2,exclusiveEnd:5,value:'Red'}
  const field = {service:'test',slot:'color'}
  return {sourceDataset:'MultiWOZ_2.2',sourceItemId:'multiwoz22_train_fixture',sourceTask:'updates',id:'fixture',
    turns:[{speaker:'USER',say:'🌈 Red.'},{speaker:'SYSTEM',say:'Which shade?'},{speaker:'USER',say:'Blue.'}],
    updates:[{...first,...field},{turn:2,start:0,exclusiveEnd:4,value:'Blue',previous:first,...field}]}
}
test('replacements keep verified text spans after user-only projection and UTF-16 conversion',()=>{
  const {row,gap} = projectUpdates(example())
  assert(!gap)
  assert.equal(row.turns.length,2)
  const second = row.updates[1]
  assert.equal(second.turn,1)
  assert.equal(second.previous.start,3)
  assert.equal(row.turns[0].say.slice(second.previous.start,second.previous.exclusiveEnd),'Red')
})
test('reappearance without a proven predecessor is a gap, not a replacement',()=>{
  const raw = example()
  delete raw.updates[1].previous
  assert(projectUpdates(raw).gap)
})
test('changed provenance or offset cannot silently enter the projection',()=>{
  const raw = example()
  raw.sourceItemId='wrong'
  assert.throws(()=>projectUpdates(raw))
  const changed = example()
  changed.updates[1].start++
  assert.throws(()=>projectUpdates(changed))
})
