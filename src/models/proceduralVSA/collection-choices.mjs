// A proceduralVSA head for explicit typed goals. Only declared inputs are
// available. The executor sees the chosen bindings in their chosen order.
import {choose} from '../common/choice-memory.mjs'
import {runCollection} from '../../execution/collections.mjs'

function menu(decision, items, features) {
  const role = 'collection/' + decision
  return {decision, candidates: [null, ...items],
    alternatives: [[[role, 'abstain']], ...items.map(x => features(x).map(k => [role,k]))]}
}

const term = x => typeof x === 'string' && !!x.trim()

// Separate sources by both relation and scope. These programs take a
// binary collection of unqualified, positive assertions. Never downgrade
// uncertain or negative facts to certain positive pairs.
function collections(facts) {
  const groups = []
  for (const [index, f] of facts.entries()) {
    if (!f || f.active === false || !term(f.rel) || !term(f.subject) || !term(f.object) ||
        f.polarity !== 'mod.pos' || f.weight !== 'wt.all' || f.prop !== undefined) continue
    let group = groups.find(g => g.rel === f.rel && g.scope === f.scope)
    if (!group) {
      group = {rel: f.rel, scope: f.scope, indices: []}
      groups.push(group)
    }
    group.indices.push(index)
  }
  return groups
}

export function* collectionSteps(library, facts, goal) {
  const refs = [], inputs = [], support = []
  let id = null, relation = null
  const finish = (status, result = null) => ({status, result, id, relation, refs, inputs, support})
  if (!term(goal?.rel) || !term(goal.subject) || (goal.object !== undefined && !term(goal.object))) {
    return finish('invalid-goal')
  }
  const symbols = goal.object === undefined ? [goal.subject] : [goal.subject, goal.object]
  const groups = collections(facts)
  if (!groups.length) return finish('no-collection')
  const groupMenu = menu('relation', groups, g => {
    const names = new Set(g.indices.flatMap(i => [facts[i].subject, facts[i].object]))
    return ['type:' + g.rel, 'pair:' + g.rel + '/' + goal.rel,
      'arity:' + symbols.length, 'visible:' + symbols.map(x => +names.has(x)).join('')]
  })
  const group = groupMenu.candidates[yield groupMenu]
  if (!group) return finish('abstain-relation')
  relation = group.rel
  const pairs = group.indices.map(index => {
    const {subject, object, turn, scope, version} = facts[index]
    support.push({index, turn, scope, version})
    return [subject, object]
  })
  if (!library.length) return finish('no-method')
  // All methods compete, including those with a different arity. An invalid
  // selection is logged and rejected, never redirected to a compatible one.
  const methods = menu('method', library, p => [
    'id:' + p.id, 'goal:' + goal.rel + '/' + p.id,
    'relation:' + relation + '/' + p.id, 'arity:' + symbols.length + '/' + p.arity
  ])
  methods.candidates = [null, ...library.map(p => p.id)]
  const chosen = yield methods
  id = methods.candidates[chosen]
  if (!id) return finish('abstain-method')
  const procedure = library[chosen - 1]
  if (procedure.arity !== symbols.length) return finish('wrong-arity')
  for (let i = 0; i < procedure.arity; i++) {
    const pointers = menu('bind', symbols.map((_, k) => k), k => [
      'slot:' + i + '/' + k, 'typed:' + goal.rel + '/' + i + '/' + k,
      'method:' + id + '/' + i + '/' + k, 'previous:' + refs.includes(k)
    ])
    pointers.slot = i
    const ref = pointers.candidates[yield pointers]
    if (ref == null) return finish('abstain-bind')
    if (refs.includes(ref)) return finish('duplicate-role')
    refs.push(ref)
    inputs.push(symbols[ref])
  }
  const value = runCollection(procedure, pairs, inputs)
  if (value === null) return finish('invalid-execution')
  const end = menu('finish', ['stop'], () => ['stop', 'type:' + typeof value, 'goal:' + goal.rel])
  end.computed = value
  return end.candidates[yield end] === 'stop' ? finish('returned', value) : finish('abstain-finish')
}

export function solveCollection({model, library}, facts, goal) {
  const steps = collectionSteps(library, facts, goal)
  const trace = []
  let state = steps.next()
  while (!state.done) {
    const {alternatives, ...menu} = state.value
    const choice = choose(model, alternatives)
    trace.push({origin: 'proceduralVSA', ...menu, ...choice, selected: menu.candidates[choice.best]})
    state = steps.next(choice.best)
  }
  return {...state.value, trace}
}
