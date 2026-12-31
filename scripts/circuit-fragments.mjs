// Offline structural analysis of archived training programs. Never used at inference.
import assert from 'node:assert/strict'

const slots = ['a', 'b', 'c']
const refs = n => slots.map(k => n.args[k])
const elementary = op => op.startsWith('op.arith_') || op.startsWith('op.cmp_') ||
  op.startsWith('op.logic_') || ['op.branch_if', 'op.select_at', 'op.select_len', 'op.select_field'].includes(op)

// A conservative set of expressions that depend on a parameter or a function.
// Constant-building instructions emitted by the old editor must not earn reuse.
export function inspectGraph(graph, constants) {
  const nodes = new Map(graph.nodes.map(n => [n.id, n]))
  const types = new Map(graph.params.map(p => [p.id, p.ptype]))
  for (const f of graph.functions) types.set(f.id, 'type.fn')
  const dynamic = new Set(types.keys())
  const users = new Map()
  const pending = [...dynamic]
  for (const n of graph.nodes) {
    assert(!n.deleted && !n.native)
    types.set(n.id, n.outType)
    for (const ref of refs(n)) {
      if (!users.has(ref)) users.set(ref, new Set())
      users.get(ref).add(n.id)
    }
  }
  for (const ref of pending) {
    for (const id of users.get(ref) ?? []) {
      if (!dynamic.has(id)) {
        dynamic.add(id)
        pending.push(id)
      }
    }
  }

  const fragments = []
  const body = graph.nodes.filter(n => n.op !== 'op.return')
  const eligible = n => dynamic.has(n.id) && elementary(n.op)
  for (const root of body.filter(eligible)) {
    // Grow a region one dependency layer at a time. Cross-function reads
    // and shared producers stay at the boundary, including captured inputs.
    const inside = new Set([root.id])
    let frontier = [root]
    while (frontier.length) {
      const next = []
      for (const n of frontier) {
        for (const ref of refs(n)) {
          const child = nodes.get(ref)
          if (!child || inside.has(ref) || !eligible(child) ||
              child.fnId !== root.fnId || users.get(ref).size !== 1) continue
          inside.add(ref)
          next.push(child)
        }
      }
      if (!next.length) break
      frontier = next
      const ids = [...inside]
      const inputs = new Map()
      const encode = ref => {
        if (ref === 'arg.none') return null
        if (inside.has(ref)) return ids.indexOf(ref)
        if (!inputs.has(ref)) inputs.set(ref, inputs.size)
        return -1 - inputs.get(ref)
      }
      // Positive or zero references are internal. Negative references are
      // parameters ordered by first use. Repeated uses keep the same identity.
      const code = ids.map(id => [nodes.get(id).op, ...refs(nodes.get(id)).map(encode)])
      const args = [...inputs.keys()]
      const signature = args.map(id => {
        const t = types.get(id) ?? constants.get(id)?.ptype ?? graph.literals[id]?.ptype
        assert(t, 'Missing type for ' + id)
        return [t, dynamic.has(id)]
      })
      const definition = {code, signature}
      fragments.push({key: JSON.stringify(definition), definition, ids, args})
    }
  }
  const shape = JSON.stringify(graph.functions.map(f => graph.nodes
    .filter(n => n.fnId === f.id && dynamic.has(n.id)).map(n => n.op)))
  return {shape, fragments, nodes: body.length, staticNodes: body.filter(n => !dynamic.has(n.id)).length,
    eligibleNodes: body.filter(eligible).length}
}

export function discover(examples) {
  const entries = new Map()
  for (const example of examples) {
    for (const {key, definition} of example.fragments) {
      if (!entries.has(key)) entries.set(key, {definition, shapes: new Set()})
      entries.get(key).shapes.add(example.shape)
    }
  }
  // A repeated program, its renamings and its paraphrases have only one vote.
  return new Map([...entries].filter(([, entry]) => entry.shapes.size > 1))
}

// A reference program is visible here. This produces possible training labels,
// never evidence that a policy selected the right fragment from a request.
export function reconstruct(graph, fragments, library) {
  const edits = new Map()
  const matches = []
  const options = fragments.filter(f => library.has(f.key))
    .sort((a, b) => b.ids.length - a.ids.length)
  for (const {key, ids, args} of options) {
    if (ids.some(id => edits.has(id))) continue
    const {code, signature} = library.get(key).definition
    assert.equal(code.length, ids.length)
    assert.equal(signature.length, args.length)
    const decode = i => i === null ? 'arg.none' : i >= 0 ? ids[i] : args[-1 - i]
    for (const [i, [op, a, b, c]] of code.entries()) {
      edits.set(ids[i], {op, args: {a: decode(a), b: decode(b), c: decode(c)}})
    }
    matches.push({key, ids, args})
  }
  const expanded = {...graph, nodes: graph.nodes.map(n => ({...n, ...edits.get(n.id)}))}
  assert.deepEqual(expanded, graph, 'Expansion changed the program or its argument order')
  return {expanded, matches}
}
