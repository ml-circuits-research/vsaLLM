import test from 'node:test'
import assert from 'node:assert/strict'
import {checkReplay, makeTrio, oracle, openReplay, verifyTrio} from '../training/gen-graph-composition.mjs'
import {createRng} from '../training/gen-vsallm-review19-v8.mjs'
import {replayConversation, verifyReplayedTurnOutcome} from '../training/replay-and-pack.mjs'

const env = await openReplay()

test('A single graph assertion saves just its own edge, including in story memory', async () => {
  const say = 'Ventra is connected to Denor. Denor is connected to Pelma. Satram is connected to Vondon.'
  const call = {type:'tool.reason-assert',args:{rel:'rel.connected_to',subject:'Ventra',object:'Denor',polarity:'mod.pos',weight:'wt.all'}}
  const r = await replayConversation({id:'one',turns:[{say,partCalls:[[call]]}]},env)
  assert.equal(r.ok,true)
  assert.deepEqual(r.finalState.reasonState.premises.map(p => [p.rawSubject,p.rawObject]),[['Ventra','Denor']])
  assert.deepEqual(r.finalState.toldFacts.map(f => [f.kind,f.rel,f.subject,f.object]),
    [['story','connected_to','Ventra','Denor']])
  assert.equal(r.history[0].outcomes[0].count,1)
})

test('An explicit fallback is a tool intervention in training diagnostics', () => {
  const check = verifyReplayedTurnOutcome({conv:{},turn:{},calls:[],outcomes:[{resolutions:[{evidence:'fallback:other-clause'}]}]})
  assert.equal(check.toolCorrected,true)
})

test('Independent graph expectations distinguish distance from degree and disconnected from false', () => {
  const edges = [['a','b'], ['b','c'], ['c','d'], ['b','d'], ['e','f']]
  assert.deepEqual(oracle(edges,'b','d'),{degree:3,distance:1})
  assert.deepEqual(oracle(edges,'a','d'),{degree:1,distance:2})
  assert.deepEqual(oracle(edges,'b','f'),{degree:3,distance:Infinity})
})

test('Matched training variants preserve wording and state with different turn boundaries', async () => {
  const rng = createRng(3126129)
  const world = makeTrio({rng,id:'g9-00001',shape:'disjoint',n:4,task:'reach'})
  assert.equal(world.verdict,'unknown')
  assert.deepEqual(world.rows.map(row => row.turns.length),[1,2,5])
  assert.equal(new Set(world.rows.map(row => row.turns.map(t => t.say).join(' '))).size,1)
  assert.equal(await verifyTrio(world,env),null)
  const row = world.rows[0]
  const res = await replayConversation(row,env)
  res.finalState.reasonState.premises.pop()
  assert.equal(checkReplay(world,row,res),'premises')
})
