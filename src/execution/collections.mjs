// Pure typed expressions over a supplied binary relation and named inputs.
// No goal, text, scope selection or automatic reversal enters this executor.
import {atom, get, ref, str, wire} from '../wires/slots.mjs'

// The body of a scan must return a superset. All members come from the
// finite inputs, so each successful step either terminates or adds a value.
// The scan itself neither joins pairs nor adds anything to the result.
function* scan(seed, body) {
  let current = seed
  for (;;) {
    yield current
    const next = body(current)
    for (const item of current) if (!next.has(item)) throw Error('Non-inflationary scan')
    if (current.size === next.size) return
    current = next
  }
}

function* map(items, body) {
  for (const item of items) yield body(item)
}

function firstTrue(flags) {
  let index = 0
  for (const flag of flags) {
    if (flag) return index
    index++
  }
  return null
}

function last(items) {
  let result
  for (const item of items) result = item
  return result
}

const pair = (x, y) => JSON.stringify([x, y])
const flip = pairs => new Set(Array.from(pairs, key => {
  const [x, y] = JSON.parse(key)
  return pair(y, x)
}))
const union = (x, y) => new Set([...x, ...y])
function image(keys, pairs) {
  const out = new Set()
  for (const key of pairs) {
    const [x, y] = JSON.parse(key)
    if (keys.has(x)) out.add(y)
  }
  return out
}

// Input and output types belong to the existing js-ir node/param schema.
// "item" is the locally bound element of a map or scan body.
const ops = {
  singleton: ['select', 'members', ['key'], x => new Set([x])],
  transpose: ['transform', 'pairs', ['pairs'], flip],
  merge: ['combine', 'pairs', ['pairs', 'pairs'], union],
  union: ['combine', 'members', ['members', 'members'], union],
  image: ['combine', 'members', ['members', 'pairs'], image],
  scan: ['iterate', 'sets', ['members', 'members'], scan],
  map: ['transform', 'flags', ['sets', 'bool'], map],
  last: ['select', 'members', ['sets'], last],
  first_true: ['select', 'num', ['flags'], firstTrue],
  member: ['filter', 'bool', ['members', 'key'], (s, x) => s.has(x)],
  count: ['aggregate', 'num', ['members'], s => s.size]
}
export const collectionOperators = Object.entries(ops).map(([name, [, output, inputs]]) =>
  ({name, output, inputs: [...inputs]}))

// An expression carries its free (unbound) item, input dependencies, and
// operation count. These properties are reconstructed from wires on load.
export function collectionInputs(arity) {
  if (arity !== 1 && arity !== 2) throw Error('Invalid collection arity')
  const terms = ['pairs', ...Array(arity).fill('key')]
  return [...terms.map((type, i) => ({type, id: 'p' + i, mask: 1 << i, cost: 0,
    evaluate: args => args[i]})), {type: 'members', id: 'item', mask: 0, cost: 0, free: true,
    evaluate: (_, x) => x}]
}

export function collectionNode(name, a, b) {
  if (!Object.hasOwn(ops, name)) return null
  const [family, type, inputs, apply] = ops[name]
  if (a?.type !== inputs[0] || b?.type !== inputs[1]) return null
  const binds = name === 'scan' || name === 'map'
  if (binds && (a.free || !b.free)) return null
  const args = b ? [a, b] : [a]
  return {name, family, type, args, mask: a.mask | (b?.mask ?? 0),
    id: args.map(x => x.id).join('.') + '.' + name,
    cost: 1 + a.cost + (b?.cost ?? 0), free: !binds && !!(a.free || b?.free),
    evaluate(env, item) {
      const x = a.evaluate(env, item)
      if (binds) return apply(x, v => b.evaluate(env, v))
      return b ? apply(x, b.evaluate(env, item)) : apply(x)
    }}
}

// A relation is an exact set of ordered pairs. Query bindings must be
// grounded in the supplied relation. No fresh entities can be invented.
export function collectionInputsFor(pairs, values) {
  const valid = v => typeof v === 'string' && v.trim().length > 0
  if (!Array.isArray(pairs) || !Array.isArray(values) ||
      !pairs.every(t => Array.isArray(t) && t.length === 2 && t.every(valid))) return null
  const names = new Set(pairs.flat())
  if (!values.every(v => names.has(v))) return null
  return [new Set(pairs.map(([x,y]) => pair(x,y))), ...values]
}

export function collectionValue(expr, env) {
  if (!expr || !env || expr.free || expr.mask !== (1 << env.length) - 1) return null
  try {
    const value = expr.evaluate(env)
    // Only report what the expression computed on its supplied inputs.
    // false, a completed search without a number, and invalid execution
    // are distinct. The executor has no authority to issue a verdict.
    if (expr.type === 'bool' && typeof value === 'boolean') return value
    if (expr.type === 'num') return value === null ? {empty:true} : Number.isSafeInteger(value) ? value : null
  } catch { return null }
  return null
}

export function collectionProgram(expr, arity) {
  const inputs = collectionInputs(arity)
  const wires = [
    wire('mod', 'js-ir.module', str('path', 'collections'), atom('revision', 1)),
    wire('fn', 'js-ir.fn', ref('module', 'mod'), atom('kind', 'entry'),
      atom('return_type', expr.type), str('export_name', 'solve'))
  ]
  for (const [i, p] of inputs.slice(0, -1).entries()) {
    wires.push(wire(p.id, 'js-ir.param', ref('fn', 'fn'), atom('index', i + 1), atom('ptype', p.type)))
  }
  function emit(e) {
    if (!e.args && e.id !== 'item') return e.id
    const refs = (e.args ?? []).map((a, i) => ref(i ? 'b' : 'a', emit(a)))
    const id = 'n' + wires.length
    wires.push(wire(id, 'js-ir.node', ref('fn', 'fn'), atom('op', e.name ?? 'item'),
      atom('family', e.family ?? 'select'), atom('out_type', e.type), ...refs))
    return id
  }
  const result = emit(expr)
  wires.push(wire('ret', 'js-ir.return', ref('fn', 'fn'), ref('value', result)))
  return {id: 'collection.' + expr.id, arity, cost: expr.cost, wires}
}

export function runCollection(procedure, pairs, values) {
  const {arity, wires, id, cost} = procedure ?? {}
  if (![1, 2].includes(arity) || !Array.isArray(wires) || !Array.isArray(values) ||
      values.length !== arity || !Number.isSafeInteger(cost) || cost > wires.length) return null
  const decl = collectionInputs(arity)
  const item = decl.pop()
  const known = new Map(decl.map(p => [p.id, p]))
  try {
    for (const w of wires.slice(3 + arity, -1)) {
      const op = get(w, 'op')
      const expr = op === 'item' ? item : collectionNode(op, known.get(get(w, 'a')), known.get(get(w, 'b')))
      if (!expr || known.has(w.id) || expr.cost > wires.length) return null
      known.set(w.id, expr)
    }
    const expr = known.get(get(wires.at(-1), 'value'))
    if (!expr || expr.cost !== cost || id !== 'collection.' + expr.id ||
        JSON.stringify(wires) !== JSON.stringify(collectionProgram(expr, arity).wires)) return null
    return collectionValue(expr, collectionInputsFor(pairs, values))
  } catch { return null }
}
