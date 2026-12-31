import test from 'node:test'
import assert from 'node:assert/strict'
import {get} from '../src/wires/slots.mjs'
import {runCollection, collectionInputs, collectionNode, collectionProgram} from '../src/execution/collections.mjs'
import {induceCollections, collectionTargets} from '../training/induction/collections.mjs'

function row(group, pairs, rel, args, answer) {
  const [subject, object] = args
  return {group, split: 'train', answer, goal: {rel, subject, object},
    edges: pairs.map(([x,y]) => ({rel: 'rel.connected_to', subject: x, object: y,
      polarity: 'mod.pos', weight: 'wt.all'}))}
}
const worlds = [
  ['a', [['A','B'],['C','B'],['D','C'],['D','E'],['D','F']], 'A', 'E', 1, 4],
  ['b', [['A','B'],['C','B'],['D','C']], 'C', 'A', 2, 2],
  ['c', [['A','C'],['C','D'],['C','F']], 'C', 'F', 3, 1],
  ['d', [['A','B'],['C','B'],['G','H']], 'B', 'G', 2, null],
  ['e', [['B','A'],['B','F'],['C','B'],['D','C'],['D','E']], 'E', 'A', 1, 4]
]
const rows = worlds.flatMap(([id,pairs,a,b,n,d]) => [
  row(id, pairs, 'goalA', [a], n),
  row(id, pairs, 'goalB', [a,b], d === null ? 'unknown' : 'yes'),
  ...(d === null ? [] : [row(id, pairs, 'goalC', [a,b], d)])
])
const reports = []
const library = JSON.parse(JSON.stringify(induceCollections(rows, {onSearch: log => reports.push(log)})))

test('induction needs distinct groups and varying answers and does not read task names as programs', () => {
  const a = rows[0], b = rows[3]
  const invalid = [{...b, group:a.group}, {...b, split:'held'}, {...b, partial:true}]
  assert.deepEqual(induceCollections([a, ...invalid]), [])
  assert.deepEqual(induceCollections([a, {...b, answer:a.answer}]), [])
  assert.deepEqual(induceCollections([a, b], {maxCost: 1}), [])
  assert.equal(reports.length, 3)
  for (const r of reports) {
    assert.equal(r.status, 'consistent')
    assert(r.cost <= r.maxCost && r.checked >= r.matched && r.matched > 0)
  }
  assert.doesNotMatch(JSON.stringify(library), /goalA|goalB|goalC|connected_to/)
  for (const item of rows) {
    const {ids} = reports.find(r => r.rel === item.goal.rel)
    assert.deepEqual(collectionTargets(library, item, ids).sort(), [...ids].sort())
    assert.deepEqual(collectionTargets(library, {...item, split:'held'}), [])
  }
})

test('iteration transfers to longer inputs, duplicates, cycles, mixed order and missing support', () => {
  const pairs = Array.from({length: 42}, (_, i) => i % 2 ? [String(i), String(i+1)] : [String(i+1), String(i)])
  pairs.push(['1','0'], ['0','1'], ['0','branch'], ['42','tail'], ['other','island'])
  for (const p of library) {
    const op = get(p.wires.at(-2), 'op')
    if (p.arity === 1) {
      assert.equal(runCollection(p,pairs,['0']), 2)
      continue
    }
    assert.equal(runCollection(p,pairs,['0','42']), op === 'first_true' ? 42 : true)
    assert.equal(runCollection(p,[...pairs].reverse(),['tail','branch']), op === 'first_true' ? 44 : true)
    assert.deepEqual(runCollection(p,pairs,['0','island']), op === 'first_true' ? {empty:true} : false)
    if (op === 'first_true') {
      const ops = p.wires.map(w => get(w, 'op'))
      for (const name of ['scan','union','member','map','first_true']) assert(ops.includes(name))
    }
  }
})

test('directionality comes from outcomes, without reversing the supplied relation by default', () => {
  const a = row('first', [['a','b']], 'goalA', ['a'], 1)
  const b = row('second', [['a','b'],['c','b']], 'goalA', ['b'], 0)
  const programs = induceCollections([a, b])
  assert.equal(programs.length, 1)
  const [p] = programs
  assert.equal(runCollection(p, [['x','y'],['x','z']], ['x']), 2)
  assert.equal(runCollection(p, [['y','x'],['z','x']], ['x']), 0)
  assert.deepEqual(induceCollections([b, a]), programs)
})

test('invalid or ungrounded bindings and forged wires return no result', () => {
  const p = library[0]
  const pairs = [['east','west']]
  const args = ['east','west'].slice(0,p.arity)
  assert.equal(runCollection(p,pairs,['missing']), null)
  assert.equal(runCollection(p,[],args), null)
  assert.equal(runCollection(p,[['east']],args), null)
  assert.equal(runCollection({...p,id:'different'},pairs,args), null)
  const wires = structuredClone(p.wires)
  const w = wires.at(-2)
  w.slots.find(([key]) => key === 'a')[2] = w.id
  assert.equal(runCollection({...p,wires},pairs,args), null)
  const [relation,key,item] = collectionInputs(1)
  assert.equal(collectionNode('member',relation,key), null)
  // A shrinking transformation may not silently become a union.
  const body = collectionNode('image', item, relation)
  const scan = collectionNode('scan', collectionNode('singleton', key), body)
  const invalid = collectionProgram(collectionNode('count', collectionNode('last', scan)), 1)
  assert.equal(runCollection(invalid,pairs,['east']), null)
})
