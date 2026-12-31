// Offline supervision. No tree, target value or source identifier is given
// to the policy. Menus and intermediate computations are shared with runtime.
import {arithmeticTarget, induceArithmetic} from '../src/vsa/arithmetic-circuits.mjs'
import {compositionSteps} from '../src/vsa/composition.mjs'

// A binary procedure must itself recur as a verified two-leaf subtree in
// distinct training groups. No operation is added just because the executor
// could run it or a larger program contains it.
export function compositionLibrary(train) {
  return induceArithmetic(train).filter(p => p.arity === 2)
}

// Postorder preserves operand order. A computed operand must refer to its
// actual producer, even when an input has the same value. A literal, on the
// other hand, can point to any of its occurrences in the request.
function plan(expression, amounts) {
  const steps = []
  function visit(node) {
    if (Number.isFinite(node)) {
      // A literal in a supplied expression does not label an implicit
      // occurrence in a sentence as evidence for that operand.
      return {value:node, refs:amounts.flatMap(({value,implicit}, i) => !implicit && value === node ? [i] : [])}
    }
    const left = visit(node[1]), right = visit(node[2])
    const output = {refs:[amounts.length + steps.length]}
    steps.push({op:node[0], left, right, output})
    return output
  }
  visit(expression)
  return steps
}

export function* compositionDecisions(library, row, view) {
  if (row.split !== 'train') throw Error('Composition supervision requires a training row')
  if (!arithmeticTarget(row.expression)) throw Error('Invalid arithmetic supervision')
  const machine = compositionSteps(library, view)
  let state = machine.next()
  for (const {op, left, right, output} of plan(row.expression, view.amounts)) {
    const id = arithmeticTarget([op, left.value, right.value])?.id
    const method = state.value.candidates.indexOf(id)
    // A missing method or operand teaches only the explicit abstention at
    // that decision. Never substitute an earlier result for a missing input.
    yield {alternatives:state.value.alternatives, targets:[method < 0 ? 0 : method]}
    if (method < 0) return
    state = machine.next(method)
    for (const {refs} of [left, right]) {
      if (state.done) throw Error('Training trace stopped early: ' + state.value.status)
      const {candidates, alternatives} = state.value
      const targets = refs.length ? refs.map(i => candidates.indexOf(i)) : [0]
      if (targets.some(i => i < 0)) throw Error('Unavailable composition reference')
      yield {alternatives, targets}
      if (!refs.length) return
      // All equivalent mentions produce identical state features downstream.
      state = machine.next(targets[0])
    }
    if (state.done) throw Error('Training execution failed: ' + state.value.status)
    output.value = state.value.previous
  }
  const {alternatives, candidates} = state.value
  const stop = candidates.indexOf('stop')
  if (stop < 0) throw Error('Missing final stop decision')
  yield {alternatives, targets:[stop]}
}
