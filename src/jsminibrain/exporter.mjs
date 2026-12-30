// Clean Non-Mutating JavaScript Source Exporter (`src/jsminibrain/exporter.mjs`) — jsMiniBrain.md §1, §3, §4.
// Browser-safe ES module (zero `node:` imports, zero open-class word lists).
//
// Translates the typed SOPLang program graph (`sessionState.program`) into clean, standard, readable
// ES module JavaScript source with:
//   - Lazy branch emission (`op.branch_if`, `op.logic_and`, `op.logic_or`) so recursive calls and branch-specific
//     sub-expressions execute ONLY inside the selected branch (100% behavioral parity with `preview.mjs`!).
//   - Non-mutating collection semantics (sorting/reversing always clone inputs; inputs stay untouched).
//   - Explicit step/tick instrumentation hook (`__tick`) for isolated native JS execution budgets in `runner.mjs`
//     while exporting clean, uninstrumented human-facing JS for the user project files!

import {JS_CONST_BY_ID, findReturnNode, findUnfilledHoles} from './ir.mjs'

function jsLiteral(val) {
  if (val === null || val === undefined) return 'null'
  if (typeof val === 'bigint') return `${val.toString()}n`
  if (typeof val === 'number') {
    if (Object.is(val, -0)) return '-0'
    if (!Number.isFinite(val)) return String(val)
    return String(val)
  }
  if (typeof val === 'boolean') return val ? 'true' : 'false'
  if (typeof val === 'string') return JSON.stringify(val)
  if (Array.isArray(val)) return `[${val.map(jsLiteral).join(', ')}]`
  if (typeof val === 'object') {
    const pairs = Object.entries(val).map(([k, v]) => `${JSON.stringify(k)}: ${jsLiteral(v)}`)
    return `{${pairs.join(', ')}}`
  }
  return 'null'
}

// Compact runtime preamble emitted only when operators requiring structural deep equality / numeric-lex ordering / gcd / range are used.
function buildRuntimeHelpersJs(usedOps, instrumented) {
  const lines = []
  const tickCall = instrumented ? '__tick(); ' : ''

  const needsEq =
    ['op.cmp_eq', 'op.cmp_neq', 'op.combine_contains', 'op.combine_index_of', 'op.combine_count_val'].some(o =>
      usedOps.has(o)
    )
  const needsKey =
    ['op.group_unique', 'op.combine_intersect', 'op.combine_union', 'op.combine_diff'].some(o => usedOps.has(o))
  const needsCmp =
    ['op.order_asc', 'op.order_desc', 'op.agg_min', 'op.agg_max', 'op.cmp_lt', 'op.cmp_lte', 'op.cmp_gt', 'op.cmp_gte'].some(
      o => usedOps.has(o)
    )
  const needsGcd = usedOps.has('op.math_gcd') || usedOps.has('op.math_lcm')
  const needsRange = usedOps.has('op.iter_range')
  const needsStep = usedOps.has('op.select_step')
  const needsAsArr = true

  if (needsAsArr) {
    lines.push(
      `const __arr = v => { ${tickCall}if (Array.isArray(v)) return v; if (typeof v === 'string') return [...v]; throw new TypeError('expected_list'); };`
    )
  }
  if (needsEq) {
    lines.push(
      `function __eq(a, b) { ${tickCall}if (Object.is(a, b)) return true; if (typeof a === 'number' && typeof b === 'number') return Math.abs(a - b) <= 1e-7 * Math.max(1, Math.abs(a), Math.abs(b)); if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((v, i) => __eq(v, b[i])); if (a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(a) && !Array.isArray(b)) { const ka = Object.keys(a).sort(), kb = Object.keys(b).sort(); return ka.length === kb.length && ka.every((k, i) => k === kb[i] && __eq(a[k], b[k])); } return false; }`
    )
  }
  if (needsKey) {
    lines.push(
      `function __key(v) { ${tickCall}if (v === null) return 'null'; if (typeof v === 'bigint') return 'bi:' + v; if (typeof v !== 'object') return typeof v + ':' + String(v); if (Array.isArray(v)) return '[' + v.map(__key).join(',') + ']'; return '{' + Object.keys(v).sort().map(k => JSON.stringify(k) + ':' + __key(v[k])).join(',') + '}'; }`
    )
  }
  if (needsCmp) {
    lines.push(
      `function __cmp(a, b) { ${tickCall}if ((typeof a === 'number' || typeof a === 'bigint') && (typeof b === 'number' || typeof b === 'bigint')) { const na = Number(a), nb = Number(b); return na < nb ? -1 : na > nb ? 1 : 0; } if (typeof a === 'string' && typeof b === 'string') return a < b ? -1 : a > b ? 1 : 0; if (Array.isArray(a) && Array.isArray(b)) { const n = Math.min(a.length, b.length); for (let i = 0; i < n; i++) { ${tickCall}const c = __cmp(a[i], b[i]); if (c !== 0) return c; } return a.length - b.length; } const sa = JSON.stringify(a) ?? '', sb = JSON.stringify(b) ?? ''; return sa < sb ? -1 : sa > sb ? 1 : 0; }`
    )
  }
  if (needsGcd) {
    lines.push(
      `function __gcd(a, b) { let x = Math.abs(Math.trunc(Number(a))), y = Math.abs(Math.trunc(Number(b))); while (y !== 0) { ${tickCall}const t = x % y; x = y; y = t; } return x; }`
    )
  }
  if (needsRange) {
    lines.push(
      `function __range(a, b, hasB, c, hasC) { const start = hasB ? Math.trunc(Number(a)) : 0, stop = hasB ? Math.trunc(Number(b)) : Math.trunc(Number(a)), step = hasC ? Math.trunc(Number(c)) : 1; if (step === 0) throw new Error('range_step_zero'); const out = []; if (step > 0) { for (let i = start; i < stop; i += step) { ${tickCall}out.push(i); } } else { for (let i = start; i > stop; i += step) { ${tickCall}out.push(i); } } return out; }`
    )
  }
  if (needsStep) {
    lines.push(
      `function __step(seq, rawStep) { const isStr = typeof seq === 'string', arr = __arr(seq), step = Math.trunc(Number(rawStep)); if (step === 0) throw new Error('slice_step_zero'); const out = []; if (step > 0) { for (let i = 0; i < arr.length; i += step) { ${tickCall}out.push(arr[i]); } } else { for (let i = arr.length - 1; i >= 0; i += step) { ${tickCall}out.push(arr[i]); } } return isStr ? out.join('') : out; }`
    )
  }
  return lines
}

export function exportProgramToJavaScript(
  prog,
  {
    esModule = true,
    instrumented = false
  } = {}
) {
  const holes = findUnfilledHoles(prog)
  if (holes.length > 0) {
    return {
      ok: false,
      reason: 'incomplete_holes',
      holes,
      code: '',
      files: {}
    }
  }
  if (!prog.functions?.length) {
    return {
      ok: false,
      reason: 'no_functions_defined',
      holes: [],
      code: '',
      files: {}
    }
  }

  const fnNames = new Map()
  for (let i = 0; i < prog.functions.length; i++) {
    const fn = prog.functions[i]
    const cleanName =
      i === 0
        ? (prog.exportName || fn.name || 'solve').replace(/[^A-Za-z0-9_$]/g, '_')
        : `fn_${i + 1}`
    fnNames.set(fn.id, cleanName)
  }

  const paramNames = new Map()
  const paramsByFn = new Map()
  for (const p of prog.params ?? []) {
    if (!paramsByFn.has(p.fnId)) paramsByFn.set(p.fnId, [])
    paramsByFn.get(p.fnId).push(p)
  }
  for (const list of paramsByFn.values()) {
    list.sort((a, b) => a.index - b.index)
    list.forEach((p, idx) => {
      paramNames.set(p.id, p.name || `p${idx + 1}`)
    })
  }

  const activeNodes = (prog.nodes ?? []).filter(n => !n.deleted)
  const usedOps = new Set(activeNodes.map(n => n.op))
  const helperLines = buildRuntimeHelpersJs(usedOps, instrumented)

  const fnBlocks = []
  for (let fi = 0; fi < prog.functions.length; fi++) {
    const fn = prog.functions[fi]
    const fName = fnNames.get(fn.id)
    const fParams = (paramsByFn.get(fn.id) ?? []).map(p => paramNames.get(p.id))
    const fnNodes = activeNodes.filter(n => n.fnId === fn.id)
    const nodeById = new Map(fnNodes.map(n => [n.id, n]))
    const retNode = findReturnNode(prog, fn.id)

    // Demand-driven lazy thunk binding inside each function:
    // Every `@node.K` is compiled as a memoized local getter `nK()` (`let _hK = false, _vK; const nK = () => (_hK ? _vK : (_hK = true, _vK = <expr>));`)
    // whenever `fn` contains `op.branch_if` / `op.logic_and` / `op.logic_or` (guaranteeing 100% lazy branch semantics
    // AND exact DAG memoization without ever duplicating side-computations!), or clean `const vK = <expr>;` when straight-line!
    const hasLazyOp = fnNodes.some(n => ['op.branch_if', 'op.logic_and', 'op.logic_or'].includes(n.op))
    const varIdent = nid => `${nid.startsWith('native.') ? '__nat' : '__n'}${nid.split('.')[1]}`

    const refExpr = handle => {
      if (!handle || handle === 'arg.none') return 'undefined'
      if (JS_CONST_BY_ID.has(handle)) {
        const c = JS_CONST_BY_ID.get(handle)
        if (c.id === 'const.pi') return 'Math.PI'
        return jsLiteral(c.value)
      }
      if (prog.literals?.[handle]) return jsLiteral(prog.literals[handle].value)
      if (paramNames.has(handle)) return paramNames.get(handle)
      if (fnNames.has(handle)) return fnNames.get(handle)
      if (nodeById.has(handle)) return hasLazyOp ? `${varIdent(handle)}()` : varIdent(handle)
      return 'null'
    }

    const bodyLines = []
    if (instrumented) bodyLines.push('  __tick();')

    // Emit only reachable nodes from `retNode` in topological order
    const reachable = []
    const visited = new Set()
    const visit = nid => {
      if (!nid || visited.has(nid) || !nodeById.has(nid)) return
      visited.add(nid)
      const node = nodeById.get(nid)
      for (const sk of ['a', 'b', 'c']) {
        const dep = node.args[sk]
        if (dep && dep !== 'arg.none' && nodeById.has(dep)) visit(dep)
      }
      reachable.push(node)
    }
    visit(retNode.id)

    for (const node of reachable) {
      if (node.id === retNode.id) continue
      const expr = node.isNative
        ? emitNativeNodeExpr(node, refExpr, instrumented)
        : emitNodeExpr(node, refExpr, instrumented)
      const vName = varIdent(node.id)
      const thunkTick = instrumented ? '__tick(), ' : ''
      if (hasLazyOp) {
        bodyLines.push(`  let _h_${vName} = false, _m_${vName};`)
        bodyLines.push(`  const ${vName} = () => (_h_${vName} ? _m_${vName} : (_h_${vName} = true, (${thunkTick}_m_${vName} = ${expr})));`)
      } else {
        bodyLines.push(`  const ${vName} = ${expr};`)
      }
    }

    const retValExpr = refExpr(retNode.args.a)
    bodyLines.push(`  return ${retValExpr};`)

    const exportPrefix = esModule && fi === 0 ? 'export ' : ''
    fnBlocks.push(`${exportPrefix}function ${fName}(${fParams.join(', ')}) {\n${bodyLines.join('\n')}\n}`)
  }

  const parts = []
  if (helperLines.length > 0) parts.push(helperLines.join('\n'))
  parts.push(fnBlocks.join('\n\n'))
  const code = parts.join('\n\n') + '\n'
  const modPath = prog.modulePath || 'src/solution.mjs'

  return {
    ok: true,
    entryName: fnNames.get(prog.functions[0].id),
    modulePath: modPath,
    code,
    files: {[modPath]: code}
  }
}

// Lexer-aware JS block-entry instrumenter for `js.native` expressions and raw JS strings in `runner.mjs`.
// Injects `__tick();` immediately after the opening `{` of every `function`, `=> {`, `while`, `for`, and `do`
// block while skipping string/template literals and comments.
export function instrumentRawJsCode(source) {
  const src = String(source ?? '')
  if (!src) return ''
  const n = src.length
  let out = ''
  let i = 0
  let awaitParenThenBrace = false
  let awaitDirectBrace = false
  let parenDepth = 0
  let seenParen = false

  const isIdentStart = c => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c === '_' || c === '$'
  const isIdentPart = c => isIdentStart(c) || (c >= '0' && c <= '9')

  while (i < n) {
    const ch = src[i]
    const next = src[i + 1] ?? ''

    // Line comment
    if (ch === '/' && next === '/') {
      const start = i
      i += 2
      while (i < n && src[i] !== '\n') i++
      out += src.slice(start, i)
      continue
    }
    // Block comment
    if (ch === '/' && next === '*') {
      const start = i
      i += 2
      while (i < n && !(src[i] === '*' && src[i + 1] === '/')) i++
      if (i < n) i += 2
      out += src.slice(start, i)
      continue
    }
    // String or template literal
    if (ch === "'" || ch === '"' || ch === '`') {
      const q = ch
      const start = i
      i++
      while (i < n) {
        if (src[i] === '\\') {
          i += 2
          continue
        }
        if (src[i] === q) {
          i++
          break
        }
        i++
      }
      out += src.slice(start, i)
      continue
    }

    // Arrow block `=> {`
    if (ch === '=' && next === '>') {
      out += '=>'
      i += 2
      let k = i
      while (k < n && /\s/.test(src[k])) k++
      if (src[k] === '{') {
        awaitDirectBrace = true
      }
      continue
    }

    if (awaitParenThenBrace) {
      if (ch === '(') {
        parenDepth++
        seenParen = true
        out += ch
        i++
        continue
      }
      if (ch === ')' && parenDepth > 0) {
        parenDepth--
        out += ch
        i++
        if (seenParen && parenDepth === 0) {
          awaitParenThenBrace = false
          seenParen = false
          let k = i
          while (k < n && /\s/.test(src[k])) k++
          if (src[k] === '{') awaitDirectBrace = true
        }
        continue
      }
    }

    if (ch === '{') {
      if (awaitDirectBrace) {
        out += '{ __tick(); '
        awaitDirectBrace = false
      } else {
        out += '{'
      }
      i++
      continue
    }

    if (awaitDirectBrace && !/\s/.test(ch)) {
      awaitDirectBrace = false
    }

    if (isIdentStart(ch)) {
      const prev = i > 0 ? src[i - 1] : ''
      const start = i
      i++
      while (i < n && isIdentPart(src[i])) i++
      const word = src.slice(start, i)
      out += word
      if (prev !== '.' && parenDepth === 0) {
        if (word === 'function' || word === 'while' || word === 'for') {
          awaitParenThenBrace = true
          parenDepth = 0
          seenParen = false
        } else if (word === 'do') {
          let k = i
          while (k < n && /\s/.test(src[k])) k++
          if (src[k] === '{') awaitDirectBrace = true
        }
      }
      continue
    }

    out += ch
    i++
  }
  return out
}

function emitNativeNodeExpr(node, refExpr, instrumented = false) {
  const hasA = node.args.a && node.args.a !== 'arg.none'
  const hasB = node.args.b && node.args.b !== 'arg.none'
  const argA = hasA ? refExpr(node.args.a) : 'undefined'
  const argB = hasB ? refExpr(node.args.b) : 'undefined'
  const bodySrc = instrumented ? instrumentRawJsCode(node.sourceCode) : node.sourceCode
  const tickPrefix = instrumented ? '__tick(), ' : ''
  return `((($a, $b) => (${tickPrefix}(${bodySrc})))(${argA}, ${argB}))`
}

function emitNodeExpr(node, refExpr, instrumented) {
  const {op, args} = node
  const hasA = args.a && args.a !== 'arg.none'
  const hasB = args.b && args.b !== 'arg.none'
  const hasC = args.c && args.c !== 'arg.none'
  const A = () => refExpr(args.a)
  const B = () => refExpr(args.b)
  const C = () => refExpr(args.c)
  const tickExpr = instrumented ? '__tick(), ' : ''
  const tickStmt = instrumented ? '__tick(); ' : ''

  switch (op) {
    case 'op.lit':
    case 'op.return':
      return A()
    case 'op.list_make': {
      const items = []
      if (hasA) items.push(A())
      if (hasB) items.push(B())
      if (hasC) items.push(C())
      return `[${items.join(', ')}]`
    }
    case 'op.record_empty':
      return '({})'
    case 'op.record_set':
      return `({...(${A()} || {}), [String(${B()})]: ${C()}})`

    // 1. Select
    case 'op.select_len':
      return `((v => Array.isArray(v) || typeof v === 'string' ? v.length : (v && typeof v === 'object' ? Object.keys(v).length : 0))(${A()}))`
    case 'op.select_at': {
      const fb = hasC ? C() : 'null'
      return `(((s, i, fb) => { if (!Array.isArray(s) && typeof s !== 'string') return fb; const k = i < 0 ? s.length + Math.trunc(i) : Math.trunc(i); return k >= 0 && k < s.length ? s[k] : fb; })(${A()}, Number(${B()}), ${fb}))`
    }
    case 'op.select_rank': {
      const fb = hasC ? C() : 'null'
      return `(((s, r, fb) => Array.isArray(s) && r >= 1 && r <= s.length ? s[Math.trunc(r) - 1] : fb)(${A()}, Number(${B()}), ${fb}))`
    }
    case 'op.select_first': {
      const fb = hasB ? B() : 'null'
      return `(((s, fb) => (Array.isArray(s) || typeof s === 'string') && s.length > 0 ? s[0] : fb)(${A()}, ${fb}))`
    }
    case 'op.select_last': {
      const fb = hasB ? B() : 'null'
      return `(((s, fb) => (Array.isArray(s) || typeof s === 'string') && s.length > 0 ? s[s.length - 1] : fb)(${A()}, ${fb}))`
    }
    case 'op.select_slice':
      return hasC
        ? `(s => Array.isArray(s) || typeof s === 'string' ? s.slice(Math.trunc(Number(${B()})), Math.trunc(Number(${C()}))) : [])(${A()})`
        : `(s => Array.isArray(s) || typeof s === 'string' ? s.slice(Math.trunc(Number(${B()}))) : [])(${A()})`
    case 'op.select_step':
      return `__step(${A()}, ${B()})`
    case 'op.select_field': {
      const fb = hasC ? C() : 'null'
      return `(((o, k, fb) => o && typeof o === 'object' && Object.hasOwn(o, String(k)) && o[String(k)] !== undefined ? o[String(k)] : fb)(${A()}, ${B()}, ${fb}))`
    }

    // 2. Transform
    case 'op.transform_map':
      return `__arr(${A()}).map((x, i) => (${tickExpr}(${B()})(x, i)))`
    case 'op.transform_flat':
      return hasB
        ? `__arr(${A()}).flatMap((x, i) => (${tickExpr}(${B()})(x, i)))`
        : `__arr(${A()}).flat(1)`
    case 'op.list_reverse':
      return `[...__arr(${A()})].reverse()`
    case 'op.str_reverse':
      return `[...String(${A()} ?? '')].reverse().join('')`
    case 'op.str_lower':
      return `String(${A()} ?? '').toLowerCase()`
    case 'op.str_upper':
      return `String(${A()} ?? '').toUpperCase()`
    case 'op.str_trim':
      return `String(${A()} ?? '').trim()`
    case 'op.str_split':
      return hasB
        ? `String(${A()} ?? '').split(String(${B()}))`
        : `(s => { const t = String(s ?? '').trim(); return t ? t.split(/\\s+/) : []; })(${A()})`
    case 'op.str_chars':
      return `[...String(${A()} ?? '')]`
    case 'op.str_join':
      return `__arr(${A()}).map(x => String(x ?? '')).join(${hasB ? `String(${B()})` : '""'})`
    case 'op.str_replace':
      return `String(${A()} ?? '').replaceAll(String(${B()} ?? ''), String(${C()} ?? ''))`
    case 'op.char_code':
      return `(s => s.length > 0 ? s.codePointAt(0) : -1)(String(${A()} ?? ''))`
    case 'op.from_char_code':
      return `String.fromCodePoint(Math.trunc(Number(${A()})))`
    case 'op.to_str':
      return hasB
        ? `Math.trunc(Number(${A()})).toString(Math.trunc(Number(${B()})))`
        : `String(${A()} ?? '')`
    case 'op.to_num':
      return `Number(${A()})`
    case 'op.to_int':
      return hasB
        ? `Number.parseInt(String(${A()}), Math.trunc(Number(${B()})))`
        : `(v => typeof v === 'string' ? Number.parseInt(v, 10) : Math.trunc(Number(v)))(${A()})`
    case 'op.to_bigint':
      return `BigInt(${A()})`

    // 3. Filter
    case 'op.filter_keep':
      return `__arr(${A()}).filter((x, i) => (${tickExpr}Boolean((${B()})(x, i))))`
    case 'op.filter_reject':
      return `__arr(${A()}).filter((x, i) => (${tickExpr}!((${B()})(x, i))))`

    // 4. Aggregate
    case 'op.agg_count':
      return hasB
        ? `__arr(${A()}).reduce((acc, x, i) => (${tickExpr}acc + ((${B()})(x, i) ? 1 : 0)), 0)`
        : `__arr(${A()}).length`
    case 'op.agg_sum': {
      const emp = hasC ? C() : '0'
      const mapExpr = hasB ? `Number((${B()})(x, i))` : 'Number(x)'
      return `(arr => arr.length === 0 ? ${emp} : arr.reduce((acc, x, i) => (${tickExpr}acc + ${mapExpr}), 0))(__arr(${A()}))`
    }
    case 'op.agg_product': {
      const emp = hasC ? C() : '1'
      const mapExpr = hasB ? `Number((${B()})(x, i))` : 'Number(x)'
      return `(arr => arr.length === 0 ? ${emp} : arr.reduce((acc, x, i) => (${tickExpr}acc * ${mapExpr}), 1))(__arr(${A()}))`
    }
    case 'op.agg_avg': {
      const emp = hasB ? B() : 'null'
      return `(arr => arr.length === 0 ? ${emp} : arr.reduce((s, x) => (${tickExpr}s + Number(x)), 0) / arr.length)(__arr(${A()}))`
    }
    case 'op.agg_min':
    case 'op.agg_max': {
      const emp = hasC ? C() : 'null'
      const cmpSign = op === 'op.agg_max' ? '> 0' : '< 0'
      const keyFn = hasB ? `(${B()})(arr[i], i)` : 'arr[i]'
      const key0 = hasB ? `(${B()})(arr[0], 0)` : 'arr[0]'
      return `(arr => { if (arr.length === 0) return ${emp}; let bi = arr[0], bk = ${key0}; for (let i = 1; i < arr.length; i++) { ${tickStmt}const k = ${keyFn}; if (__cmp(k, bk) ${cmpSign}) { bk = k; bi = arr[i]; } } return bi; })(__arr(${A()}))`
    }
    case 'op.agg_every':
      return `__arr(${A()}).every((x, i) => (${tickExpr}Boolean((${B()})(x, i))))`
    case 'op.agg_some':
      return `__arr(${A()}).some((x, i) => (${tickExpr}Boolean((${B()})(x, i))))`
    case 'op.agg_find': {
      const fb = hasC ? C() : 'null'
      return `(arr => { for (let i = 0; i < arr.length; i++) { ${tickStmt}if ((${B()})(arr[i], i)) return arr[i]; } return ${fb}; })(__arr(${A()}))`
    }
    case 'op.agg_find_index':
      return `__arr(${A()}).findIndex((x, i) => (${tickExpr}Boolean((${B()})(x, i))))`

    // 5. Group
    case 'op.group_unique': {
      const kExpr = hasB ? `(${B()})(arr[i], i)` : 'arr[i]'
      return `(arr => { const seen = new Set(), out = []; for (let i = 0; i < arr.length; i++) { ${tickStmt}const k = __key(${kExpr}); if (!seen.has(k)) { seen.add(k); out.push(arr[i]); } } return out; })(__arr(${A()}))`
    }
    case 'op.group_freq': {
      const kExpr = hasB ? `(${B()})(arr[i], i)` : 'arr[i]'
      return `(arr => { const out = {}; for (let i = 0; i < arr.length; i++) { ${tickStmt}const k = String(${kExpr}); out[k] = (out[k] ?? 0) + 1; } return out; })(__arr(${A()}))`
    }
    case 'op.group_by':
      return `(arr => { const out = {}; for (let i = 0; i < arr.length; i++) { ${tickStmt}const k = String((${B()})(arr[i], i)); if (!Object.hasOwn(out, k)) out[k] = []; out[k].push(arr[i]); } return out; })(__arr(${A()}))`
    case 'op.record_keys':
      return `(o => o && typeof o === 'object' ? Object.keys(o) : [])(${A()})`
    case 'op.record_values':
      return `(o => o && typeof o === 'object' ? Object.values(o) : [])(${A()})`
    case 'op.record_entries':
      return `(o => o && typeof o === 'object' ? Object.entries(o) : [])(${A()})`

    // 6. Order
    case 'op.order_asc':
    case 'op.order_desc': {
      const dir = op === 'op.order_desc' ? '-1' : '1'
      const kExpr = hasB ? `(${B()})(x, i)` : 'x'
      return `__arr(${A()}).map((x, i) => (${tickExpr}{x, i, k: ${kExpr}})).sort((a, b) => { const c = __cmp(a.k, b.k) * (${dir}); return c !== 0 ? c : a.i - b.i; }).map(e => e.x)`
    }

    // 7. Combine
    case 'op.combine_concat':
      return `(((x, y) => typeof x === 'string' || typeof y === 'string' ? String(x ?? '') + String(y ?? '') : [...__arr(x), ...__arr(y)])(${A()}, ${B()}))`
    case 'op.combine_append':
      return `[...__arr(${A()}), ${B()}]`
    case 'op.combine_prepend':
      return `[${A()}, ...__arr(${B()})]`
    case 'op.combine_repeat':
      return `(((s, n) => { const t = Math.max(0, Math.trunc(Number(n))); if (typeof s === 'string') return s.repeat(t); const b = __arr(s), out = []; for (let i = 0; i < t; i++) { ${tickStmt}out.push(...b); } return out; })(${A()}, ${B()}))`
    case 'op.combine_zip': {
      const pairExpr = hasC ? `(${C()})(l1[i], l2[i], i)` : '[l1[i], l2[i]]'
      return `(((a, b) => { const l1 = __arr(a), l2 = __arr(b), n = Math.min(l1.length, l2.length), out = []; for (let i = 0; i < n; i++) { ${tickStmt}out.push(${pairExpr}); } return out; })(${A()}, ${B()}))`
    }
    case 'op.combine_intersect':
      return `(((a, b) => { const s2 = new Set(__arr(b).map(__key)), seen = new Set(), out = []; for (const x of __arr(a)) { ${tickStmt}const k = __key(x); if (s2.has(k) && !seen.has(k)) { seen.add(k); out.push(x); } } return out; })(${A()}, ${B()}))`
    case 'op.combine_union':
      return `(((a, b) => { const seen = new Set(), out = []; for (const x of [...__arr(a), ...__arr(b)]) { ${tickStmt}const k = __key(x); if (!seen.has(k)) { seen.add(k); out.push(x); } } return out; })(${A()}, ${B()}))`
    case 'op.combine_diff':
      return `(((a, b) => { const s2 = new Set(__arr(b).map(__key)); return __arr(a).filter(x => (${tickExpr}!s2.has(__key(x)))); })(${A()}, ${B()}))`
    case 'op.combine_contains':
      return `(((s, v) => typeof s === 'string' ? s.includes(String(v ?? '')) : Array.isArray(s) ? s.some(x => __eq(x, v)) : Boolean(s && typeof s === 'object' && Object.hasOwn(s, String(v))))(${A()}, ${B()}))`
    case 'op.combine_index_of':
      return `(((s, v) => typeof s === 'string' ? s.indexOf(String(v ?? '')) : Array.isArray(s) ? s.findIndex(x => __eq(x, v)) : -1)(${A()}, ${B()}))`
    case 'op.combine_count_val':
      return `(((s, v) => { if (typeof s === 'string') { const nd = String(v ?? ''); if (!nd) return 0; let c = 0, p = 0; while ((p = s.indexOf(nd, p)) !== -1) { ${tickStmt}c++; p += nd.length; } return c; } let c = 0; for (const x of __arr(s)) { ${tickStmt}if (__eq(x, v)) c++; } return c; })(${A()}, ${B()}))`

    // 8. Compute
    case 'op.arith_add':
      return `(((x, y) => typeof x === 'bigint' || typeof y === 'bigint' ? BigInt(x) + BigInt(y) : Number(x) + Number(y))(${A()}, ${B()}))`
    case 'op.arith_sub':
      return `(((x, y) => typeof x === 'bigint' || typeof y === 'bigint' ? BigInt(x) - BigInt(y) : Number(x) - Number(y))(${A()}, ${B()}))`
    case 'op.arith_mul':
      return `(((x, y) => typeof x === 'bigint' || typeof y === 'bigint' ? BigInt(x) * BigInt(y) : Number(x) * Number(y))(${A()}, ${B()}))`
    case 'op.arith_div':
      return `(Number(${A()}) / Number(${B()}))`
    case 'op.arith_idiv':
      return `(((x, y) => typeof x === 'bigint' || typeof y === 'bigint' ? BigInt(x) / BigInt(y) : Math.floor(Number(x) / Number(y)))(${A()}, ${B()}))`
    case 'op.arith_mod':
      return `(((x, y) => typeof x === 'bigint' || typeof y === 'bigint' ? ((BigInt(x) % BigInt(y)) + BigInt(y)) % BigInt(y) : ((Number(x) % Number(y)) + Number(y)) % Number(y))(${A()}, ${B()}))`
    case 'op.arith_rem':
      return `(((x, y) => typeof x === 'bigint' || typeof y === 'bigint' ? BigInt(x) % BigInt(y) : Number(x) % Number(y))(${A()}, ${B()}))`
    case 'op.arith_pow':
      return `(((x, y) => typeof x === 'bigint' || typeof y === 'bigint' ? BigInt(x) ** BigInt(y) : Number(x) ** Number(y))(${A()}, ${B()}))`
    case 'op.arith_neg':
      return `(v => typeof v === 'bigint' ? -v : -Number(v))(${A()})`
    case 'op.arith_abs':
      return `(v => typeof v === 'bigint' ? (v < 0n ? -v : v) : Math.abs(Number(v)))(${A()})`

    case 'op.math_floor':
      return `Math.floor(Number(${A()}))`
    case 'op.math_ceil':
      return `Math.ceil(Number(${A()}))`
    case 'op.math_round':
      return `Math.round(Number(${A()}))`
    case 'op.math_trunc':
      return `Math.trunc(Number(${A()}))`
    case 'op.math_sqrt':
      return `Math.sqrt(Number(${A()}))`
    case 'op.math_min2':
      return `Math.min(Number(${A()}), Number(${B()}))`
    case 'op.math_max2':
      return `Math.max(Number(${A()}), Number(${B()}))`
    case 'op.math_gcd':
      return `__gcd(${A()}, ${B()})`
    case 'op.math_lcm':
      return `(((x, y) => { const ax = Math.abs(Math.trunc(Number(x))), ay = Math.abs(Math.trunc(Number(y))); return ax === 0 || ay === 0 ? 0 : (ax / __gcd(ax, ay)) * ay; })(${A()}, ${B()}))`
    case 'op.math_sin':
      return `Math.sin(Number(${A()}))`
    case 'op.math_cos':
      return `Math.cos(Number(${A()}))`
    case 'op.math_tan':
      return `Math.tan(Number(${A()}))`
    case 'op.math_asin':
      return `Math.asin(Number(${A()}))`
    case 'op.math_acos':
      return `Math.acos(Number(${A()}))`
    case 'op.math_atan2':
      return `Math.atan2(Number(${A()}), Number(${B()}))`
    case 'op.math_log':
      return `Math.log(Number(${A()}))`
    case 'op.math_exp':
      return `Math.exp(Number(${A()}))`
    case 'op.math_sign':
      return `Math.sign(Number(${A()}))`

    case 'op.bit_and':
      return `(Math.trunc(Number(${A()})) & Math.trunc(Number(${B()})))`
    case 'op.bit_or':
      return `(Math.trunc(Number(${A()})) | Math.trunc(Number(${B()})))`
    case 'op.bit_xor':
      return `(Math.trunc(Number(${A()})) ^ Math.trunc(Number(${B()})))`
    case 'op.bit_not':
      return `(~Math.trunc(Number(${A()})))`
    case 'op.bit_shl':
      return `(Math.trunc(Number(${A()})) << Math.trunc(Number(${B()})))`
    case 'op.bit_shr':
      return `(Math.trunc(Number(${A()})) >> Math.trunc(Number(${B()})))`
    case 'op.bit_popcount':
      return `(v => { let x = Math.abs(Math.trunc(Number(v))), c = 0; while (x > 0) { ${tickStmt}c += x & 1; x = Math.floor(x / 2); } return c; })(${A()})`

    case 'op.cmp_eq':
      return `__eq(${A()}, ${B()})`
    case 'op.cmp_neq':
      return `(!__eq(${A()}, ${B()}))`
    case 'op.cmp_lt':
      return `(__cmp(${A()}, ${B()}) < 0)`
    case 'op.cmp_lte':
      return `(__cmp(${A()}, ${B()}) <= 0)`
    case 'op.cmp_gt':
      return `(__cmp(${A()}, ${B()}) > 0)`
    case 'op.cmp_gte':
      return `(__cmp(${A()}, ${B()}) >= 0)`

    case 'op.logic_and':
      return `(Boolean(${A()}) && Boolean(${B()}))`
    case 'op.logic_or':
      return `(Boolean(${A()}) || Boolean(${B()}))`
    case 'op.logic_not':
      return `(!(${A()}))`

    case 'op.type_is_int':
      return `(v => typeof v === 'bigint' || (typeof v === 'number' && Number.isInteger(v)))(${A()})`
    case 'op.type_is_num':
      return `(v => typeof v === 'number' && Number.isFinite(v))(${A()})`
    case 'op.type_is_str':
      return `(typeof (${A()}) === 'string')`
    case 'op.type_is_bool':
      return `(typeof (${A()}) === 'boolean')`
    case 'op.type_is_list':
      return `Array.isArray(${A()})`
    case 'op.type_is_record':
      return `(v => Boolean(v && typeof v === 'object' && !Array.isArray(v)))(${A()})`
    case 'op.type_is_null':
      return `((v => v === null || v === undefined)(${A()}))`

    case 'op.str_starts_with':
      return `String(${A()} ?? '').startsWith(String(${B()} ?? ''))`
    case 'op.str_ends_with':
      return `String(${A()} ?? '').endsWith(String(${B()} ?? ''))`
    case 'op.str_is_digit':
      return `/^\\d+$/.test(String(${A()} ?? ''))`
    case 'op.str_is_alpha':
      return `/^[A-Za-z]+$/.test(String(${A()} ?? ''))`
    case 'op.str_is_upper':
      return `(s => s.length > 0 && /[A-Z]/.test(s) && s === s.toUpperCase())(String(${A()} ?? ''))`
    case 'op.str_is_lower':
      return `(s => s.length > 0 && /[a-z]/.test(s) && s === s.toLowerCase())(String(${A()} ?? ''))`

    case 'op.call': {
      const callArgs = []
      if (hasB) callArgs.push(B())
      if (hasC) callArgs.push(C())
      return `(${A()})(${callArgs.join(', ')})`
    }
    case 'op.call_args':
      return `(${A()})(...__arr(${B()}))`

    // 9. Branch (lazy ternary over thunked operands!)
    case 'op.branch_if':
      return `(Boolean(${A()}) ? (${B()}) : (${C()}))`

    // 10. Iterate
    case 'op.iter_range':
      return `__range(${A()}, ${hasB ? B() : '0'}, ${hasB ? 'true' : 'false'}, ${hasC ? C() : '1'}, ${hasC ? 'true' : 'false'})`
    case 'op.iter_fold':
      return `__arr(${A()}).reduce((acc, x, i) => (${tickExpr}(${B()})(acc, x, i)), ${C()})`
    case 'op.iter_while':
      return `(s0 => { let st = s0; while ((${B()})(st)) { ${tickStmt}st = (${C()})(st); } return st; })(${A()})`

    default:
      throw new Error(`exporter_unhandled_op:${op}`)
  }
}
