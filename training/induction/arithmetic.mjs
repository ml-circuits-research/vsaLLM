// Discover repeated programs only from verified training expressions.
import {primitives, moduleWire, entry, param, node, output} from '../../src/execution/arithmetic.mjs'

function analyze(expression) {
  const active = new Set()
  const values = []
  const shapes = new Set()
  function visit(tree) {
    if (Number.isFinite(tree)) {
      values.push(tree)
      return {shape: 'x', result: tree}
    }
    if (!Array.isArray(tree) || tree.length !== 3 || active.has(tree)) return null
    const op = primitives.find(p => p.symbol === tree[0])
    if (!op) return null
    active.add(tree)
    const a = visit(tree[1])
    const b = visit(tree[2])
    active.delete(tree)
    if (!a || !b) return null
    const result = op.apply(a.result, b.result)
    if (!Number.isFinite(result)) return null
    const shape = a.shape + b.shape + op.code
    shapes.add(shape)
    return {shape, result}
  }
  const root = visit(expression)
  return root && values.length > 1 ? {...root, values, shapes} : null
}

// Supervision only. Equal numbers in different leaf positions are independent
// parameters. The model must bind each position to its own source reference.
export function arithmeticTarget(expression) {
  const t = analyze(expression)
  return t && {id: 'arith.' + t.shape, values: t.values}
}

function compile(shape, support) {
  const wires = [moduleWire(), entry()]
  const stack = []
  let arity = 0
  let nodes = 0
  for (const code of shape) {
    const op = primitives.find(p => p.code === code)
    const next = code === 'x' ? param(++arity) : node(++nodes, op.op, ...stack.splice(-2))
    wires.push(next)
    stack.push(next.id)
  }
  wires.push(output(stack.pop()))
  return {id: 'arith.' + shape, arity, support, wires}
}

export function induceArithmetic(rows) {
  const support = new Map()
  for (const {expression, group, result, split} of rows) {
    if (split !== 'train') continue
    if (!Number.isFinite(group) && !(typeof group === 'string' && group.trim())) continue
    const t = analyze(expression)
    if (!t || !Number.isFinite(result)) continue
    // The upstream labels were checked as rationals. Allow for binary64 rounding.
    const scale = Math.max(1, Math.abs(result), Math.abs(t.result))
    if (Math.abs(t.result - result) > Number.EPSILON * scale * t.values.length) continue
    for (const shape of t.shapes) {
      if (!support.has(shape)) support.set(shape, new Set())
      support.get(shape).add(String(group))
    }
  }
  return [...support.keys()].sort().filter(shape => support.get(shape).size >= 2)
    .map(shape => compile(shape, support.get(shape).size))
}
