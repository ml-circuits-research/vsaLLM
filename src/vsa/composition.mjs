// A shared execution path for teacher forcing and learned inference. Only
// goalView and outputs of completed, selected procedures enter the menus.
import {choose} from './choice-memory.mjs'
import {runArithmetic} from './arithmetic-circuits.mjs'

const bind = (role, features) => features.map(k => [role, k])

function methodMenu(library, view, calls, usedInputs, usedCalls) {
  const remaining = view.amounts.filter(a => !usedInputs.has(a.value))
  const step = calls.length
  const frontier = step - usedCalls.size
  const state = ['step=' + step, 'last=' + calls.at(-1)?.id,
    'unread=' + remaining.length, 'pending=' + frontier,
    'open=' + remaining.length + '/' + frontier,
    'arity-step=' + (view.amounts.length - step)]
  // Local words are features, never instructions. The model can choose any
  // earlier result or input, including one already used in a previous call.
  for (const [i, {index}] of remaining.entries()) {
    state.push('left=' + i + '/' + view.tokens[index - 1], 'right=' + i + '/' + view.tokens[index + 1])
  }
  const candidates = [null, ...library.map(p => p.id)]
  if (step) candidates.push('stop')
  const keys = [...view.keys, ...state]
  return {decision:'method', step, candidates,
    alternatives:candidates.map(id => bind('compose/' + id, keys))}
}

function pointerMenu(procedure, view, calls, usedInputs, usedCalls, refs) {
  const slot = refs.length, step = calls.length, n = view.amounts.length
  const first = refs[0]
  const refValue = i => i < n ? view.amounts[i].value : calls[i - n].result
  const role = 'arg/' + slot
  const specific = role + '/' + procedure.id
  const candidates = [null]
  const alternatives = [[[role,'unbound'], [specific,'unbound']]]
  let unused = 0
  for (let ref = 0; ref < n + step; ref++) {
    const input = ref < n
    const kind = input ? 'input' : 'result'
    const value = refValue(ref)
    const used = input ? usedInputs.has(value) : usedCalls.has(ref - n)
    const keys = ['kind=' + kind, 'step=' + step + '/' + kind,
      'used=' + used + '/' + kind, 'at=' + ref + '/' + kind]
    if (input) {
      const {index} = view.amounts[ref]
      if (view.amounts[ref].implicit) keys.push('implicit')
      keys.push('rev=' + (n - 1 - ref), 'unusedBefore=' + unused,
        'step/at=' + step + '/' + ref, 'rank=' + view.amounts.filter(a => a.value < value).length)
      if (!used) unused++
      for (const d of [-2,-1,1,2]) keys.push('near=' + d + '/' + view.tokens[index + d])
    } else {
      keys.push('age=' + (step + n - ref), 'producer=' + calls[ref - n].id)
    }
    // Tied input occurrences carry equal supervision. Conditioning only on
    // their shared value keeps the next menu independent of a forced tie.
    if (slot) {
      keys.push('pair=' + (first < n ? 'input' : 'result') + '/' + kind,
        'order=' + Math.sign(value - refValue(first)))
      if (first >= n && !input) keys.push('sameCall=' + (first === ref))
    }
    candidates.push(ref)
    alternatives.push([...bind(role, keys), ...bind(specific, keys)])
  }
  return {decision:'bind', step, slot, candidates, alternatives}
}

// Record a tree identity comparable with the atomic baseline when the
// returned computation is a tree. Do not expand a shared DAG exponentially.
function identity(view, calls) {
  const n = view.amounts.length, visited = new Set(), values = []
  let shape = ''
  const stack = [n + calls.length - 1]
  while (stack.length) {
    const ref = stack.pop()
    if (typeof ref === 'string') shape += ref
    else if (ref < n) {
      values.push(view.amounts[ref].value)
      shape += 'x'
    } else {
      if (visited.has(ref)) return {id:null, values:null}
      visited.add(ref)
      const call = calls[ref - n]
      stack.push(call.id.at(-1), call.refs[1], call.refs[0])
    }
  }
  return {id:'arith.' + shape, values}
}

// Reference space: input i points to view.amounts[i], and n+j points to
// calls[j]. A selection is always a menu index. Null explicitly abstains,
// including after partial work. Only 'stop' returns the last computed value.
// The default work guard allows one binary execution per visible token.
// It is independent of the gold plan and can be set by the host.
export function* compositionSteps(library, view, maxCalls = view.tokens.length) {
  if (!Number.isSafeInteger(maxCalls) || maxCalls < 0) throw Error('Invalid composition budget')
  if (library.some(p => p.arity !== 2)) throw Error('Composition expects a binary library')
  const calls = [], usedInputs = new Set(), usedCalls = new Set()
  const n = view.amounts.length
  const fail = status => ({status, result:null, id:null, values:null, calls, maxCalls})
  while (true) {
    const menu = methodMenu(library, view, calls, usedInputs, usedCalls)
    const selected = yield {...menu, previous:calls.at(-1)?.result}
    const id = menu.candidates[selected]
    if (id === null) return fail('abstained')
    if (id === 'stop') return {status:'returned', result:calls.at(-1).result,
      ...identity(view, calls), calls, maxCalls}
    const p = library[selected - 1]
    if (!p) return fail('invalid-method')
    if (calls.length >= maxCalls) return fail('call-budget')
    const refs = []
    for (let slot = 0; slot < p.arity; slot++) {
      const pointer = pointerMenu(p, view, calls, usedInputs, usedCalls, refs)
      const index = yield pointer
      const ref = pointer.candidates[index]
      if (ref == null) return fail('unbound')
      refs.push(ref)
    }
    const values = refs.map(i => i < n ? view.amounts[i].value : calls[i - n].result)
    const result = runArithmetic(p, values)
    calls.push({id, refs, values, result})
    if (result == null) return fail('invalid-execution')
    for (const i of refs) {
      if (i < n) usedInputs.add(view.amounts[i].value)
      else usedCalls.add(i - n)
    }
  }
}

export function solveComposed({model, library, maxCalls}, view) {
  const steps = compositionSteps(library, view, maxCalls)
  const trace = []
  let state = steps.next()
  while (!state.done) {
    const {alternatives, ...menu} = state.value
    const choice = choose(model, alternatives)
    trace.push({...menu, ...choice, selected:menu.candidates[choice.best]})
    state = steps.next(choice.best)
  }
  return {...state.value, trace}
}
