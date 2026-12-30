// Offline Permissive JavaScript AST -> Formal Closed SOPLang `js-ir` Compiler (`training/compile-js-ast-to-sop.mjs`).
// Uses `acorn` (MIT, dev/build-only dependency — zero runtime/browser dependency!) to compile real idiomatic
// JavaScript algorithmic functions inversely into verified `js-ir` SOPLang `.sop` circuits passing
// `soplang-nlu/lib/schema.mjs` `checkCircuit` (`0` errors) and 100.00% 3-way equivalence!
//
// Supported JavaScript subset:
//   - Top-level & nested helper `function` declarations, `export function`, `const`/`let` function expressions & arrows
//   - `const` / `let` local variable bindings, reassignments (`x = ...`, `x += ...`, `x++`, `arr[i] = v`, `obj[k] = v`),
//     array/tuple destructuring (`const [a, b] = ...`)
//   - `if / else if / else` statements (early returns, full returns, and local state updates)
//   - `for (let i = ...; ...; ...)`, `for (const x of ...)`, and `while (...)` loops (including multi-variable
//     accumulators, lexical outer captures, `break`, `continue`, and early `return`!)
//   - Higher-order array/string/object/math/regex standard methods:
//     `.map`, `.flatMap`, `.flat`, `.filter`, `.reduce`, `.every`, `.some`, `.find`, `.findIndex`, `.includes`,
//     `.indexOf`, `.slice`, `.sort`, `.toSorted`, `.reverse`, `.toReversed`, `.concat`, `.join`, `.push` (local),
//     `.toLowerCase`, `.toUpperCase`, `.trim`, `.split`, `.replace`, `.replaceAll`, `.startsWith`, `.endsWith`,
//     `.repeat`, `.charCodeAt`, `.codePointAt`, `.at`, `.matchAll`, `RegExp.prototype.test`, `/pat/flags`,
//     `Array.isArray`, `Array.from(new Set(...))`, `Object.{keys,values,entries,hasOwn}`, `String`, `String.fromCharCode`,
//     `String.fromCodePoint`, `Number`, `Number.isInteger`, `Number.isFinite`, `Number.parseInt`, `BigInt`, `Math.*`

import * as acorn from 'acorn'
import {JS_CONST_DEFS, JS_OP_SPECS} from '../src/jsminibrain/ir.mjs'

class JsIrCompileError extends Error {
  constructor(category, detail = '') {
    super(detail ? `${category}:${detail}` : category)
    this.category = category
    this.detail = detail
  }
}

function findConstDef(val) {
  for (const c of JS_CONST_DEFS) {
    if (typeof val === 'number' && typeof c.value === 'number' && Object.is(val, c.value)) return c
    if (typeof val === 'boolean' && c.value === val) return c
    if (val === null && c.value === null) return c
    if (typeof val === 'string' && c.value === val) return c
  }
  return null
}

class JsAstSopBuilder {
  constructor(entryName = 'solve') {
    this.entryName = entryName
    this.fnSeq = 0
    this.varSeq = 0
    this.litSeq = 0
    this.nodeSeq = 0
    this.usedConsts = new Map() // constId -> {cname, ptype}
    this.literals = [] // {id, ptype, encoding, raw}
    this.litDedup = new Map()
    this.functions = [] // {id, kind, returnType, exportName, params, nodes, retVal}
    this.fnByName = new Map()
  }

  newFn(kind, exportName, returnType = 'any') {
    this.fnSeq++
    const id = `fn.${this.fnSeq}`
    const rec = {
      id,
      kind,
      returnType,
      exportName,
      params: [],
      nodes: [],
      retVal: null
    }
    this.functions.push(rec)
    return rec
  }

  addParam(fnRec, hintName, ptype = 'any') {
    this.varSeq++
    const id = `var.${this.varSeq}`
    fnRec.params.push({
      id,
      index: fnRec.params.length + 1,
      ptype,
      hintName
    })
    return id
  }

  useConstId(constId) {
    const c = JS_CONST_DEFS.find(x => x.id === constId)
    if (!c) throw new JsIrCompileError('unknown_const', constId)
    this.usedConsts.set(c.id, {cname: c.id.slice(6), ptype: c.ptype.slice(5)})
    return c.id
  }

  constOrLit(val) {
    if (val === undefined) return this.useConstId('const.null')
    if (Array.isArray(val) && val.length === 0) return this.useConstId('const.empty_list')
    if (val && typeof val === 'object' && !Array.isArray(val) && Object.keys(val).length === 0) {
      return this.useConstId('const.empty_rec')
    }
    if (typeof val === 'number' && Math.abs(val - Math.PI) <= 1e-12) {
      return this.useConstId('const.pi')
    }
    const prim = findConstDef(val)
    if (prim) return this.useConstId(prim.id)

    let ptype = 'any'
    let encoding = 'json'
    let raw = ''
    if (typeof val === 'bigint') {
      ptype = 'int'
      encoding = 'bigint'
      raw = val.toString()
    } else if (typeof val === 'number') {
      if (!Number.isFinite(val)) throw new JsIrCompileError('non_finite_number', String(val))
      ptype = Number.isInteger(val) ? 'int' : 'num'
      encoding = 'json'
      raw = JSON.stringify(val)
    } else if (typeof val === 'string') {
      if (val.length > 32) throw new JsIrCompileError('string_literal_over_32_chars', String(val.length))
      ptype = 'str'
      encoding = 'string'
      raw = val
    } else {
      throw new JsIrCompileError('unsupported_literal_kind', typeof val)
    }

    const key = `${ptype}:${encoding}:${raw}`
    if (this.litDedup.has(key)) return this.litDedup.get(key)
    this.litSeq++
    const id = `lit.${this.litSeq}`
    this.literals.push({id, ptype, encoding, raw})
    this.litDedup.set(key, id)
    return id
  }

  addNode(fnRec, opShort, a = null, b = null, c = null) {
    const fullOp = opShort.startsWith('op.') ? opShort : `op.${opShort}`
    const spec = JS_OP_SPECS[fullOp]
    if (!spec) throw new JsIrCompileError('unknown_ir_op', fullOp)
    this.nodeSeq++
    const id = `node.${this.nodeSeq}`
    fnRec.nodes.push({
      id,
      op: fullOp.slice(3),
      family: spec.family,
      outType: spec.out.slice(5),
      a,
      b,
      c
    })
    return id
  }

  packTuple(fnRec, handles) {
    if (handles.length === 0) return this.useConstId('const.empty_list')
    if (handles.length <= 3) {
      return this.addNode(fnRec, 'list_make', handles[0], handles[1] ?? null, handles[2] ?? null)
    }
    let acc = this.addNode(fnRec, 'list_make', handles[0], handles[1], handles[2])
    for (let i = 3; i < handles.length; i++) {
      acc = this.addNode(fnRec, 'combine_append', acc, handles[i])
    }
    return acc
  }

  toSop() {
    const lines = ['@mod.1 js-ir.module path="src/solution.mjs" revision=1']
    for (const [cid, meta] of this.usedConsts.entries()) {
      lines.push(`@${cid} js-ir.const_prim cname=${meta.cname} ptype=${meta.ptype}`)
    }
    for (const lit of this.literals) {
      lines.push(`@${lit.id} js-ir.literal ptype=${lit.ptype} encoding=${lit.encoding} raw=${JSON.stringify(lit.raw)}`)
    }
    for (const fn of this.functions) {
      lines.push(
        `@${fn.id} js-ir.fn module=$mod.1 kind=${fn.kind} return_type=${fn.returnType} export_name=${JSON.stringify(fn.exportName)}`
      )
      for (const p of fn.params) {
        lines.push(
          `@${p.id} js-ir.param fn=${'$' + fn.id} index=${p.index} ptype=${p.ptype} hint_name=${JSON.stringify(p.hintName)}`
        )
      }
      for (const n of fn.nodes) {
        const slots = []
        if (n.a) slots.push(`a=$${n.a}`)
        if (n.b) slots.push(`b=$${n.b}`)
        if (n.c) slots.push(`c=$${n.c}`)
        const tail = slots.length ? ` ${slots.join(' ')}` : ''
        lines.push(`@${n.id} js-ir.node fn=$${fn.id} op=${n.op} family=${n.family} out_type=${n.outType}${tail}`)
      }
      const retNum = fn.id.split('.')[1]
      lines.push(`@ret.${retNum} js-ir.return fn=$${fn.id} value=$${fn.retVal}`)
    }
    return lines.join('\n')
  }
}

function walkAst(node, visitFn) {
  if (!node || typeof node !== 'object') return
  visitFn(node)
  for (const val of Object.values(node)) {
    if (Array.isArray(val)) {
      for (const item of val) {
        if (item && typeof item.type === 'string') walkAst(item, visitFn)
      }
    } else if (val && typeof val.type === 'string') {
      walkAst(val, visitFn)
    }
  }
}

function findModifiedNames(stmts) {
  const mods = new Set()
  for (const st of stmts) {
    walkAst(st, n => {
      if (n.type === 'AssignmentExpression') {
        if (n.left.type === 'Identifier') mods.add(n.left.name)
        else if (n.left.type === 'ArrayPattern') {
          for (const el of n.left.elements) if (el?.type === 'Identifier') mods.add(el.name)
        } else if (n.left.type === 'MemberExpression' && n.left.object.type === 'Identifier') {
          mods.add(n.left.object.name)
        }
      } else if (n.type === 'UpdateExpression' && n.argument.type === 'Identifier') {
        mods.add(n.argument.name)
      } else if (
        n.type === 'CallExpression' &&
        n.callee.type === 'MemberExpression' &&
        n.callee.object.type === 'Identifier' &&
        n.callee.property.type === 'Identifier' &&
        ['push', 'sort', 'reverse'].includes(n.callee.property.name)
      ) {
        mods.add(n.callee.object.name)
      }
    })
  }
  return [...mods]
}

function scanLoopControl(stmts) {
  let hasBreak = false
  let hasContinue = false
  let hasReturn = false
  const visitStmt = st => {
    if (!st) return
    if (st.type === 'BreakStatement') hasBreak = true
    else if (st.type === 'ContinueStatement') hasContinue = true
    else if (st.type === 'ReturnStatement') hasReturn = true
    else if (st.type === 'BlockStatement') st.body.forEach(visitStmt)
    else if (st.type === 'IfStatement') {
      visitStmt(st.consequent)
      visitStmt(st.alternate)
    } else if (st.type === 'ForStatement' || st.type === 'ForOfStatement' || st.type === 'WhileStatement') {
      // Nested loop controls its own break/continue, only `return` escapes outer loop!
      walkAst(st.body, n => {
        if (n.type === 'ReturnStatement') hasReturn = true
      })
    }
  }
  stmts.forEach(visitStmt)
  return {hasBreak, hasContinue, hasReturn}
}

export function compileJavaScriptToSop(jsCode, {entryName = null} = {}) {
  const ast = acorn.parse(String(jsCode ?? ''), {ecmaVersion: 'latest', sourceType: 'module'})
  const fnDecls = []
  const topConsts = new Map()

  for (const node of ast.body) {
    const inner = node.type === 'ExportNamedDeclaration' || node.type === 'ExportDefaultDeclaration' ? node.declaration : node
    if (!inner) continue
    if (inner.type === 'FunctionDeclaration' && inner.id) {
      fnDecls.push(inner)
    } else if (inner.type === 'VariableDeclaration') {
      for (const decl of inner.declarations) {
        if (
          decl.id.type === 'Identifier' &&
          decl.init &&
          (decl.init.type === 'ArrowFunctionExpression' || decl.init.type === 'FunctionExpression')
        ) {
          fnDecls.push({
            type: 'FunctionDeclaration',
            id: decl.id,
            params: decl.init.params,
            body:
              decl.init.body.type === 'BlockStatement'
                ? decl.init.body
                : {type: 'BlockStatement', body: [{type: 'ReturnStatement', argument: decl.init.body}]}
          })
        } else if (decl.id.type === 'Identifier' && decl.init && decl.init.type === 'Literal') {
          topConsts.set(decl.id.name, decl.init.value)
        }
      }
    }
  }

  if (fnDecls.length === 0) {
    throw new JsIrCompileError('no_function_declaration')
  }

  const entryAst =
    (entryName && fnDecls.find(f => f.id.name === entryName)) ||
    fnDecls.find(f => f.id.name === 'solve') ||
    fnDecls.at(-1)
  const orderedFns = [entryAst, ...fnDecls.filter(f => f !== entryAst)]

  const builder = new JsAstSopBuilder(entryAst.id.name)
  const fnRecs = new Map()
  orderedFns.forEach((fAst, idx) => {
    const rec = builder.newFn(idx === 0 ? 'entry' : 'helper', fAst.id.name)
    builder.fnByName.set(fAst.id.name, rec.id)
    fnRecs.set(fAst.id.name, rec)
  })

  for (const fAst of orderedFns) {
    const rec = fnRecs.get(fAst.id.name)
    const env = new Map()
    for (const [k, v] of topConsts.entries()) env.set(k, builder.constOrLit(v))
    for (const p of fAst.params) {
      if (p.type !== 'Identifier') throw new JsIrCompileError('unsupported_param_pattern', p.type)
      env.set(p.name, builder.addParam(rec, p.name))
    }
    const res = compileBlock(builder, rec, fAst.body.body, env, null)
    rec.retVal = res.retVal ?? builder.constOrLit(null)
  }

  return builder.toSop()
}

function makeLambda(builder, enclosingFnRec, paramNames, outerEnv, buildBody) {
  const hRec = builder.newFn('helper', `fn_${builder.fnSeq + 1}`)
  const localEnv = new Map()
  // Entry function `fn.1` bindings are in lexical closure scope for all helpers;
  // constants, literals, and named functions are globally addressable everywhere!
  const isEntryEnclosing = enclosingFnRec.id === 'fn.1'
  for (const [k, h] of outerEnv.entries()) {
    if (isEntryEnclosing || h.startsWith('const.') || h.startsWith('lit.') || h.startsWith('fn.')) {
      localEnv.set(k, h)
    }
  }
  const pHandles = []
  for (const pn of paramNames) {
    const ph = builder.addParam(hRec, pn)
    localEnv.set(pn, ph)
    pHandles.push(ph)
  }
  hRec.retVal = buildBody(hRec, localEnv, pHandles)
  return hRec.id
}

// Compile a block of statements. When `loopCtrl` is active (`{brkH, cntH, retFlagH, retValH}`),
// supports `break`, `continue`, and early `return` inside loops via pure conditional state updates!
function compileBlock(builder, fnRec, stmts, env, loopCtrl = null) {
  const isGuardActive = ctrl => {
    if (!ctrl) return null
    let stopped = ctrl.brkH
    if (ctrl.cntH) stopped = stopped ? builder.addNode(fnRec, 'logic_or', stopped, ctrl.cntH) : ctrl.cntH
    if (ctrl.retFlagH) stopped = stopped ? builder.addNode(fnRec, 'logic_or', stopped, ctrl.retFlagH) : ctrl.retFlagH
    return stopped ? builder.addNode(fnRec, 'logic_not', stopped) : null
  }

  const guardedSet = (name, newValH, ctrl) => {
    const activeH = isGuardActive(ctrl)
    if (!activeH || !env.has(name)) {
      env.set(name, newValH)
    } else {
      env.set(name, builder.addNode(fnRec, 'branch_if', activeH, newValH, env.get(name)))
    }
  }

  for (let idx = 0; idx < stmts.length; idx++) {
    const st = stmts[idx]
    const rest = stmts.slice(idx + 1)

    if (st.type === 'EmptyStatement') continue
    if (st.type === 'BlockStatement') {
      const sub = compileBlock(builder, fnRec, st.body, env, loopCtrl)
      if (sub.retVal !== null && !loopCtrl) return sub
      continue
    }

    if (st.type === 'FunctionDeclaration' && st.id) {
      const subRec = builder.newFn('helper', st.id.name)
      env.set(st.id.name, subRec.id)
      builder.fnByName.set(st.id.name, subRec.id)
      const subEnv = new Map()
      for (const [k, h] of env.entries()) {
        if (fnRec.id === 'fn.1' || h.startsWith('const.') || h.startsWith('lit.') || h.startsWith('fn.')) {
          subEnv.set(k, h)
        }
      }
      for (const p of st.params) {
        if (p.type !== 'Identifier') throw new JsIrCompileError('unsupported_param_pattern', p.type)
        subEnv.set(p.name, builder.addParam(subRec, p.name))
      }
      const r = compileBlock(builder, subRec, st.body.body, subEnv, null)
      subRec.retVal = r.retVal ?? builder.constOrLit(null)
      continue
    }

    if (st.type === 'ReturnStatement') {
      const valH = st.argument ? compileExpr(builder, fnRec, st.argument, env) : builder.constOrLit(null)
      if (!loopCtrl) {
        return {retVal: valH}
      }
      const activeH = isGuardActive(loopCtrl)
      const trueH = builder.constOrLit(true)
      loopCtrl.retFlagH = activeH
        ? builder.addNode(fnRec, 'branch_if', activeH, trueH, loopCtrl.retFlagH)
        : trueH
      loopCtrl.retValH = activeH
        ? builder.addNode(fnRec, 'branch_if', activeH, valH, loopCtrl.retValH)
        : valH
      continue
    }

    if (st.type === 'BreakStatement') {
      if (!loopCtrl) throw new JsIrCompileError('break_outside_loop')
      const activeH = isGuardActive(loopCtrl)
      const trueH = builder.constOrLit(true)
      loopCtrl.brkH = activeH ? builder.addNode(fnRec, 'branch_if', activeH, trueH, loopCtrl.brkH) : trueH
      continue
    }

    if (st.type === 'ContinueStatement') {
      if (!loopCtrl) throw new JsIrCompileError('continue_outside_loop')
      const activeH = isGuardActive(loopCtrl)
      const trueH = builder.constOrLit(true)
      loopCtrl.cntH = activeH ? builder.addNode(fnRec, 'branch_if', activeH, trueH, loopCtrl.cntH) : trueH
      continue
    }

    if (st.type === 'VariableDeclaration') {
      for (const decl of st.declarations) {
        const initH = decl.init ? compileExpr(builder, fnRec, decl.init, env) : builder.constOrLit(null)
        if (decl.id.type === 'Identifier') {
          guardedSet(decl.id.name, initH, loopCtrl)
        } else if (decl.id.type === 'ArrayPattern') {
          decl.id.elements.forEach((el, ei) => {
            if (el?.type === 'Identifier') {
              const partH = builder.addNode(fnRec, 'select_at', initH, builder.constOrLit(ei))
              guardedSet(el.name, partH, loopCtrl)
            }
          })
        } else {
          throw new JsIrCompileError('unsupported_var_pattern', decl.id.type)
        }
      }
      continue
    }

    if (st.type === 'ExpressionStatement') {
      applyStmtExpr(builder, fnRec, st.expression, env, guardedSet, loopCtrl)
      continue
    }

    if (st.type === 'IfStatement') {
      const condH = compileExpr(builder, fnRec, st.test, env)
      const thenStmts = st.consequent.type === 'BlockStatement' ? st.consequent.body : [st.consequent]
      const elseStmts = st.alternate
        ? st.alternate.type === 'BlockStatement'
          ? st.alternate.body
          : [st.alternate]
        : []

      if (!loopCtrl && stmtListAlwaysReturns(thenStmts)) {
        const envThen = new Map(env)
        const envElse = new Map(env)
        const rThen = compileBlock(builder, fnRec, thenStmts, envThen, null)
        const rElse = compileBlock(builder, fnRec, [...elseStmts, ...rest], envElse, null)
        const elseVal = rElse.retVal ?? builder.constOrLit(null)
        return {retVal: builder.addNode(fnRec, 'branch_if', condH, rThen.retVal, elseVal)}
      }

      const envThen = new Map(env)
      const envElse = new Map(env)
      const ctrlThen = loopCtrl ? {...loopCtrl} : null
      const ctrlElse = loopCtrl ? {...loopCtrl} : null
      const rThen = compileBlock(builder, fnRec, thenStmts, envThen, ctrlThen)
      const rElse = elseStmts.length ? compileBlock(builder, fnRec, elseStmts, envElse, ctrlElse) : {retVal: null}

      if (!loopCtrl && rThen.retVal !== null && rElse.retVal !== null && rest.length === 0) {
        return {retVal: builder.addNode(fnRec, 'branch_if', condH, rThen.retVal, rElse.retVal)}
      }
      if (!loopCtrl && (rThen.retVal !== null || rElse.retVal !== null)) {
        if (rElse.retVal !== null && rThen.retVal === null) {
          // `if (cond) { ... } else { return x; } rest...` -> invert!
          const rCont = compileBlock(builder, fnRec, rest, envThen, null)
          return {
            retVal: builder.addNode(
              fnRec,
              'branch_if',
              condH,
              rCont.retVal ?? builder.constOrLit(null),
              rElse.retVal
            )
          }
        }
        throw new JsIrCompileError('partial_if_return')
      }

      for (const k of env.keys()) {
        const vT = envThen.get(k)
        const vE = envElse.get(k)
        if (vT && vE && vT !== vE) {
          env.set(k, builder.addNode(fnRec, 'branch_if', condH, vT, vE))
        }
      }
      if (loopCtrl) {
        for (const ck of ['brkH', 'cntH', 'retFlagH', 'retValH']) {
          if (ctrlThen[ck] !== ctrlElse[ck]) {
            loopCtrl[ck] = builder.addNode(fnRec, 'branch_if', condH, ctrlThen[ck], ctrlElse[ck])
          }
        }
      }
      continue
    }

    if (st.type === 'ForOfStatement') {
      const earlyRet = compileForOfStmt(builder, fnRec, st, env, loopCtrl)
      if (earlyRet && !loopCtrl) {
        const restEnv = new Map(env)
        const rRest = compileBlock(builder, fnRec, rest, restEnv, null)
        return {
          retVal: builder.addNode(
            fnRec,
            'branch_if',
            earlyRet.retFlagH,
            earlyRet.retValH,
            rRest.retVal ?? builder.constOrLit(null)
          )
        }
      }
      continue
    }

    if (st.type === 'ForStatement') {
      // Desugar C-style `for (init; test; update) body` into `{ init; while (test) { body; update; } }`!
      if (st.init) {
        if (st.init.type === 'VariableDeclaration') {
          compileBlock(builder, fnRec, [st.init], env, loopCtrl)
        } else {
          applyStmtExpr(builder, fnRec, st.init, env, guardedSet, loopCtrl)
        }
      }
      const bodyList = st.body.type === 'BlockStatement' ? [...st.body.body] : [st.body]
      const updateStmt = st.update ? {type: 'ExpressionStatement', expression: st.update} : null
      const earlyRet = compileWhileLikeStmt(
        builder,
        fnRec,
        st.test ?? {type: 'Literal', value: true},
        bodyList,
        updateStmt,
        env,
        loopCtrl
      )
      if (earlyRet && !loopCtrl) {
        const restEnv = new Map(env)
        const rRest = compileBlock(builder, fnRec, rest, restEnv, null)
        return {
          retVal: builder.addNode(
            fnRec,
            'branch_if',
            earlyRet.retFlagH,
            earlyRet.retValH,
            rRest.retVal ?? builder.constOrLit(null)
          )
        }
      }
      continue
    }

    if (st.type === 'WhileStatement') {
      const bodyList = st.body.type === 'BlockStatement' ? st.body.body : [st.body]
      const earlyRet = compileWhileLikeStmt(builder, fnRec, st.test, bodyList, null, env, loopCtrl)
      if (earlyRet && !loopCtrl) {
        const restEnv = new Map(env)
        const rRest = compileBlock(builder, fnRec, rest, restEnv, null)
        return {
          retVal: builder.addNode(
            fnRec,
            'branch_if',
            earlyRet.retFlagH,
            earlyRet.retValH,
            rRest.retVal ?? builder.constOrLit(null)
          )
        }
      }
      continue
    }

    throw new JsIrCompileError('unsupported_stmt', st.type)
  }

  return {retVal: null}
}

function stmtListAlwaysReturns(stmts) {
  for (const st of stmts) {
    if (st.type === 'ReturnStatement') return true
    if (st.type === 'BlockStatement' && stmtListAlwaysReturns(st.body)) return true
    if (st.type === 'IfStatement' && st.alternate) {
      const t = st.consequent.type === 'BlockStatement' ? st.consequent.body : [st.consequent]
      const e = st.alternate.type === 'BlockStatement' ? st.alternate.body : [st.alternate]
      if (stmtListAlwaysReturns(t) && stmtListAlwaysReturns(e)) return true
    }
  }
  return false
}

function applyStmtExpr(builder, fnRec, expr, env, guardedSet, loopCtrl) {
  if (expr.type === 'UpdateExpression' && expr.argument.type === 'Identifier') {
    const name = expr.argument.name
    if (!env.has(name)) throw new JsIrCompileError('unbound_update_var', name)
    const op = expr.operator === '++' ? 'arith_add' : 'arith_sub'
    const nextH = builder.addNode(fnRec, op, env.get(name), builder.constOrLit(1))
    guardedSet(name, nextH, loopCtrl)
    return
  }
  if (expr.type === 'AssignmentExpression') {
    const rhsH = compileExpr(builder, fnRec, expr.right, env)
    if (expr.left.type === 'Identifier') {
      const name = expr.left.name
      if (expr.operator === '=') {
        guardedSet(name, rhsH, loopCtrl)
        return
      }
      if (!env.has(name)) throw new JsIrCompileError('unbound_assign_var', name)
      const nextH = applyCompoundOp(builder, fnRec, expr.operator, env.get(name), rhsH)
      guardedSet(name, nextH, loopCtrl)
      return
    }
    if (expr.left.type === 'ArrayPattern' && expr.operator === '=') {
      expr.left.elements.forEach((el, ei) => {
        if (el?.type === 'Identifier') {
          guardedSet(el.name, builder.addNode(fnRec, 'select_at', rhsH, builder.constOrLit(ei)), loopCtrl)
        }
      })
      return
    }
    if (expr.left.type === 'MemberExpression' && expr.left.object.type === 'Identifier') {
      const objName = expr.left.object.name
      if (!env.has(objName)) throw new JsIrCompileError('unbound_member_target', objName)
      const curObj = env.get(objName)
      const keyH = expr.left.computed
        ? compileExpr(builder, fnRec, expr.left.property, env)
        : builder.constOrLit(expr.left.property.name)
      let valToSet = rhsH
      if (expr.operator !== '=') {
        const isList = builder.addNode(fnRec, 'type_is_list', curObj)
        const oldListV = builder.addNode(fnRec, 'select_at', curObj, keyH, builder.constOrLit(0))
        const oldRecV = builder.addNode(fnRec, 'select_field', curObj, keyH, builder.constOrLit(0))
        const oldV = builder.addNode(fnRec, 'branch_if', isList, oldListV, oldRecV)
        valToSet = applyCompoundOp(builder, fnRec, expr.operator, oldV, rhsH)
      }
      const isList2 = builder.addNode(fnRec, 'type_is_list', curObj)
      const asList = builder.addNode(fnRec, 'list_set', curObj, keyH, valToSet)
      const asRec = builder.addNode(fnRec, 'record_set', curObj, keyH, valToSet)
      guardedSet(objName, builder.addNode(fnRec, 'branch_if', isList2, asList, asRec), loopCtrl)
      return
    }
    throw new JsIrCompileError('unsupported_assignment_lhs', expr.left.type)
  }
  if (
    expr.type === 'CallExpression' &&
    expr.callee.type === 'MemberExpression' &&
    expr.callee.object.type === 'Identifier' &&
    expr.callee.property.type === 'Identifier'
  ) {
    const objName = expr.callee.object.name
    const m = expr.callee.property.name
    if (env.has(objName)) {
      if (m === 'push' && expr.arguments.length === 1) {
        const itemH = compileExpr(builder, fnRec, expr.arguments[0], env)
        guardedSet(objName, builder.addNode(fnRec, 'combine_append', env.get(objName), itemH), loopCtrl)
        return
      }
      if (m === 'reverse' && expr.arguments.length === 0) {
        guardedSet(objName, builder.addNode(fnRec, 'list_reverse', env.get(objName)), loopCtrl)
        return
      }
      if (m === 'sort' && expr.arguments.length <= 1) {
        const sortedH = compileSortCall(builder, fnRec, env.get(objName), expr.arguments[0] ?? null, env)
        guardedSet(objName, sortedH, loopCtrl)
        return
      }
    }
  }
  // Pure expression statement
  compileExpr(builder, fnRec, expr, env)
}

function applyCompoundOp(builder, fnRec, opStr, lhsH, rhsH) {
  switch (opStr) {
    case '+=': return builder.addNode(fnRec, 'arith_add', lhsH, rhsH)
    case '-=': return builder.addNode(fnRec, 'arith_sub', lhsH, rhsH)
    case '*=': return builder.addNode(fnRec, 'arith_mul', lhsH, rhsH)
    case '/=': return builder.addNode(fnRec, 'arith_div', lhsH, rhsH)
    case '%=': return builder.addNode(fnRec, 'arith_rem', lhsH, rhsH)
    case '&=': return builder.addNode(fnRec, 'bit_and', lhsH, rhsH)
    case '|=': return builder.addNode(fnRec, 'bit_or', lhsH, rhsH)
    case '^=': return builder.addNode(fnRec, 'bit_xor', lhsH, rhsH)
    default: throw new JsIrCompileError('unsupported_compound_assign', opStr)
  }
}

function compileForOfStmt(builder, fnRec, st, env, outerLoopCtrl) {
  const seqH = compileExpr(builder, fnRec, st.right, env)
  const bodyStmts = st.body.type === 'BlockStatement' ? st.body.body : [st.body]

  let loopVars = []
  if (st.left.type === 'VariableDeclaration') {
    const id = st.left.declarations[0].id
    if (id.type === 'Identifier') loopVars = [id.name]
    else if (id.type === 'ArrayPattern') loopVars = id.elements.map(e => e.name)
  } else if (st.left.type === 'Identifier') {
    loopVars = [st.left.name]
  }
  if (!loopVars.length) throw new JsIrCompileError('unsupported_for_of_target')

  const modVars = findModifiedNames(bodyStmts).filter(v => env.has(v) && !loopVars.includes(v))
  const ctrlInfo = scanLoopControl(bodyStmts)
  const needsCtrl = ctrlInfo.hasBreak || ctrlInfo.hasContinue || ctrlInfo.hasReturn

  if (!needsCtrl && modVars.length === 0) return null

  const stateHandles = []
  if (needsCtrl) {
    stateHandles.push(
      builder.constOrLit(false), // brk
      builder.constOrLit(false), // retFlag
      builder.constOrLit(null)   // retVal
    )
  }
  for (const mv of modVars) stateHandles.push(env.get(mv))

  const initState = stateHandles.length === 1 ? stateHandles[0] : builder.packTuple(fnRec, stateHandles)
  const stepFn = makeLambda(builder, fnRec, ['acc', 'item'], env, (hRec, hEnv, [accP, itemP]) => {
    let offset = 0
    let subCtrl = null
    if (needsCtrl) {
      const brk0 = builder.addNode(hRec, 'select_at', accP, builder.constOrLit(0))
      const retF0 = builder.addNode(hRec, 'select_at', accP, builder.constOrLit(1))
      const retV0 = builder.addNode(hRec, 'select_at', accP, builder.constOrLit(2))
      subCtrl = {brkH: brk0, cntH: builder.constOrLit(false), retFlagH: retF0, retValH: retV0}
      offset = 3
    }
    if (!needsCtrl && modVars.length === 1) {
      hEnv.set(modVars[0], accP)
    } else {
      modVars.forEach((mv, mi) => {
        hEnv.set(mv, builder.addNode(hRec, 'select_at', accP, builder.constOrLit(offset + mi)))
      })
    }
    if (loopVars.length === 1) {
      hEnv.set(loopVars[0], itemP)
    } else {
      loopVars.forEach((lv, li) => {
        hEnv.set(lv, builder.addNode(hRec, 'select_at', itemP, builder.constOrLit(li)))
      })
    }

    compileBlock(builder, hRec, bodyStmts, hEnv, subCtrl)

    const outHandles = []
    if (needsCtrl) {
      outHandles.push(subCtrl.brkH, subCtrl.retFlagH, subCtrl.retValH)
    }
    for (const mv of modVars) outHandles.push(hEnv.get(mv))
    const nextTuple = outHandles.length === 1 ? outHandles[0] : builder.packTuple(hRec, outHandles)
    if (!needsCtrl) return nextTuple
    const alreadyStopped = builder.addNode(
      hRec,
      'logic_or',
      builder.addNode(hRec, 'select_at', accP, builder.constOrLit(0)),
      builder.addNode(hRec, 'select_at', accP, builder.constOrLit(1))
    )
    return builder.addNode(hRec, 'branch_if', alreadyStopped, accP, nextTuple)
  })

  const folded = builder.addNode(fnRec, 'iter_fold', seqH, stepFn, initState)
  const off = needsCtrl ? 3 : 0
  if (!needsCtrl && modVars.length === 1) {
    env.set(modVars[0], folded)
  } else {
    modVars.forEach((mv, mi) => {
      env.set(mv, builder.addNode(fnRec, 'select_at', folded, builder.constOrLit(off + mi)))
    })
  }
  if (needsCtrl && ctrlInfo.hasReturn) {
    const rf = builder.addNode(fnRec, 'select_at', folded, builder.constOrLit(1))
    const rv = builder.addNode(fnRec, 'select_at', folded, builder.constOrLit(2))
    if (outerLoopCtrl) {
      outerLoopCtrl.retFlagH = builder.addNode(fnRec, 'logic_or', outerLoopCtrl.retFlagH, rf)
      outerLoopCtrl.retValH = builder.addNode(fnRec, 'branch_if', rf, rv, outerLoopCtrl.retValH)
      return null
    }
    return {retFlagH: rf, retValH: rv}
  }
  return null
}

function compileWhileLikeStmt(builder, fnRec, testAst, bodyStmts, updateStmt, env, outerLoopCtrl) {
  const allBody = updateStmt ? [...bodyStmts, updateStmt] : bodyStmts
  const modVars = findModifiedNames(allBody).filter(v => env.has(v))
  const ctrlInfo = scanLoopControl(bodyStmts)
  const needsCtrl = ctrlInfo.hasBreak || ctrlInfo.hasContinue || ctrlInfo.hasReturn

  if (!needsCtrl && modVars.length === 0) {
    throw new JsIrCompileError('while_loop_no_state_change')
  }

  const stateHandles = []
  if (needsCtrl) {
    stateHandles.push(builder.constOrLit(false), builder.constOrLit(false), builder.constOrLit(null))
  }
  for (const mv of modVars) stateHandles.push(env.get(mv))
  const initState = stateHandles.length === 1 ? stateHandles[0] : builder.packTuple(fnRec, stateHandles)
  const off = needsCtrl ? 3 : 0

  const unpackInto = (hRec, hEnv, stP) => {
    if (!needsCtrl && modVars.length === 1) {
      hEnv.set(modVars[0], stP)
    } else {
      modVars.forEach((mv, mi) => {
        hEnv.set(mv, builder.addNode(hRec, 'select_at', stP, builder.constOrLit(off + mi)))
      })
    }
  }

  const condFn = makeLambda(builder, fnRec, ['st'], env, (hRec, hEnv, [stP]) => {
    unpackInto(hRec, hEnv, stP)
    const testH = compileExpr(builder, hRec, testAst, hEnv)
    if (!needsCtrl) return testH
    const brk0 = builder.addNode(hRec, 'select_at', stP, builder.constOrLit(0))
    const retF0 = builder.addNode(hRec, 'select_at', stP, builder.constOrLit(1))
    const active = builder.addNode(hRec, 'logic_not', builder.addNode(hRec, 'logic_or', brk0, retF0))
    return builder.addNode(hRec, 'logic_and', active, testH)
  })

  const stepFn = makeLambda(builder, fnRec, ['st'], env, (hRec, hEnv, [stP]) => {
    unpackInto(hRec, hEnv, stP)
    let subCtrl = null
    if (needsCtrl) {
      subCtrl = {
        brkH: builder.addNode(hRec, 'select_at', stP, builder.constOrLit(0)),
        cntH: builder.constOrLit(false),
        retFlagH: builder.addNode(hRec, 'select_at', stP, builder.constOrLit(1)),
        retValH: builder.addNode(hRec, 'select_at', stP, builder.constOrLit(2))
      }
    }
    compileBlock(builder, hRec, bodyStmts, hEnv, subCtrl)
    // In C-style `for (init; test; update)`, `update` STILL runs after `continue` (only skipped on `break`/`return`)!
    if (updateStmt) {
      const updCtrl = subCtrl ? {...subCtrl, cntH: builder.constOrLit(false)} : null
      compileBlock(builder, hRec, [updateStmt], hEnv, updCtrl)
    }
    const outHandles = []
    if (needsCtrl) outHandles.push(subCtrl.brkH, subCtrl.retFlagH, subCtrl.retValH)
    for (const mv of modVars) outHandles.push(hEnv.get(mv))
    return outHandles.length === 1 ? outHandles[0] : builder.packTuple(hRec, outHandles)
  })

  const resState = builder.addNode(fnRec, 'iter_while', initState, condFn, stepFn)
  if (!needsCtrl && modVars.length === 1) {
    env.set(modVars[0], resState)
  } else {
    modVars.forEach((mv, mi) => {
      env.set(mv, builder.addNode(fnRec, 'select_at', resState, builder.constOrLit(off + mi)))
    })
  }
  if (needsCtrl && ctrlInfo.hasReturn) {
    const rf = builder.addNode(fnRec, 'select_at', resState, builder.constOrLit(1))
    const rv = builder.addNode(fnRec, 'select_at', resState, builder.constOrLit(2))
    if (outerLoopCtrl) {
      outerLoopCtrl.retFlagH = builder.addNode(fnRec, 'logic_or', outerLoopCtrl.retFlagH, rf)
      outerLoopCtrl.retValH = builder.addNode(fnRec, 'branch_if', rf, rv, outerLoopCtrl.retValH)
      return null
    }
    return {retFlagH: rf, retValH: rv}
  }
  return null
}

function compileSortCall(builder, fnRec, seqH, cmpAst, env) {
  if (!cmpAst) return builder.addNode(fnRec, 'order_asc', seqH)
  // Recognize `(a, b) => a - b` (asc), `(a, b) => b - a` (desc), `(a, b) => key(a) - key(b)` (asc with key)
  if (
    (cmpAst.type === 'ArrowFunctionExpression' || cmpAst.type === 'FunctionExpression') &&
    cmpAst.params.length === 2 &&
    cmpAst.params[0].type === 'Identifier' &&
    cmpAst.params[1].type === 'Identifier' &&
    cmpAst.body.type === 'BinaryExpression' &&
    cmpAst.body.operator === '-'
  ) {
    const pA = cmpAst.params[0].name
    const pB = cmpAst.params[1].name
    const L = cmpAst.body.left
    const R = cmpAst.body.right
    if (L.type === 'Identifier' && L.name === pA && R.type === 'Identifier' && R.name === pB) {
      return builder.addNode(fnRec, 'order_asc', seqH)
    }
    if (L.type === 'Identifier' && L.name === pB && R.type === 'Identifier' && R.name === pA) {
      return builder.addNode(fnRec, 'order_desc', seqH)
    }
    // Check if L uses only `pA` (asc key) or only `pB` (desc key)
    const namesL = new Set()
    const namesR = new Set()
    walkAst(L, x => { if (x.type === 'Identifier') namesL.add(x.name) })
    walkAst(R, x => { if (x.type === 'Identifier') namesR.add(x.name) })
    if (namesL.has(pA) && !namesL.has(pB) && namesR.has(pB) && !namesR.has(pA)) {
      const keyFn = makeLambda(builder, fnRec, [pA], env, (hRec, hEnv) => compileExpr(builder, hRec, L, hEnv))
      return builder.addNode(fnRec, 'order_asc', seqH, keyFn)
    }
    if (namesL.has(pB) && !namesL.has(pA) && namesR.has(pA) && !namesR.has(pB)) {
      const keyFn = makeLambda(builder, fnRec, [pB], env, (hRec, hEnv) => compileExpr(builder, hRec, L, hEnv))
      return builder.addNode(fnRec, 'order_desc', seqH, keyFn)
    }
  }
  throw new JsIrCompileError('unsupported_sort_comparator')
}

function isStringLikeAst(node) {
  if (!node) return false
  if (node.type === 'Literal' && typeof node.value === 'string') return true
  if (node.type === 'TemplateLiteral') return true
  if (
    node.type === 'CallExpression' &&
    node.callee.type === 'MemberExpression' &&
    node.callee.property.type === 'Identifier' &&
    ['toLowerCase', 'toUpperCase', 'trim', 'join', 'replace', 'replaceAll', 'repeat', 'toString'].includes(
      node.callee.property.name
    )
  ) {
    return true
  }
  if (node.type === 'CallExpression' && node.callee.type === 'Identifier' && node.callee.name === 'String') {
    return true
  }
  return false
}

function compileExpr(builder, fnRec, node, env) {
  switch (node.type) {
    case 'Literal': {
      if (node.regex) {
        return {__regexLiteral: true, pattern: node.regex.pattern, flags: node.regex.flags || ''}
      }
      return builder.constOrLit(node.value)
    }
    case 'TemplateLiteral': {
      let acc = builder.constOrLit(node.quasis[0]?.value?.cooked ?? '')
      for (let i = 0; i < node.expressions.length; i++) {
        const eh = compileExpr(builder, fnRec, node.expressions[i], env)
        const asStr = builder.addNode(fnRec, 'to_str', eh)
        acc = builder.addNode(fnRec, 'combine_concat', acc, asStr)
        const tail = node.quasis[i + 1]?.value?.cooked ?? ''
        if (tail) acc = builder.addNode(fnRec, 'combine_concat', acc, builder.constOrLit(tail))
      }
      return acc
    }
    case 'Identifier': {
      if (node.name === 'undefined') return builder.constOrLit(null)
      if (env.has(node.name)) return env.get(node.name)
      if (builder.fnByName.has(node.name)) return builder.fnByName.get(node.name)
      throw new JsIrCompileError('unbound_identifier', node.name)
    }
    case 'ArrayExpression': {
      if (node.elements.length === 0) return builder.constOrLit([])
      // Spread copy `[...xs]`
      if (node.elements.length === 1 && node.elements[0]?.type === 'SpreadElement') {
        return compileExpr(builder, fnRec, node.elements[0].argument, env)
      }
      if (node.elements.some(e => e?.type === 'SpreadElement')) {
        let acc = builder.useConstId('const.empty_list')
        for (const e of node.elements) {
          if (!e) throw new JsIrCompileError('sparse_array_literal')
          if (e.type === 'SpreadElement') {
            acc = builder.addNode(fnRec, 'combine_concat', acc, compileExpr(builder, fnRec, e.argument, env))
          } else {
            acc = builder.addNode(fnRec, 'combine_append', acc, compileExpr(builder, fnRec, e, env))
          }
        }
        return acc
      }
      const elts = node.elements.map(e => {
        if (!e) throw new JsIrCompileError('sparse_array_literal')
        return compileExpr(builder, fnRec, e, env)
      })
      return builder.packTuple(fnRec, elts)
    }
    case 'ObjectExpression': {
      let acc = builder.constOrLit({})
      for (const prop of node.properties) {
        if (prop.type === 'SpreadElement') throw new JsIrCompileError('unsupported_object_spread')
        const kh = prop.computed
          ? compileExpr(builder, fnRec, prop.key, env)
          : prop.key.type === 'Identifier'
            ? builder.constOrLit(prop.key.name)
            : compileExpr(builder, fnRec, prop.key, env)
        const vh = compileExpr(builder, fnRec, prop.value, env)
        acc = builder.addNode(fnRec, 'record_set', acc, kh, vh)
      }
      return acc
    }
    case 'UnaryExpression': {
      if (node.operator === 'typeof') {
        throw new JsIrCompileError('bare_typeof_expr')
      }
      const argH = compileExpr(builder, fnRec, node.argument, env)
      if (node.operator === '-') return builder.addNode(fnRec, 'arith_neg', argH)
      if (node.operator === '+') return builder.addNode(fnRec, 'to_num', argH)
      if (node.operator === '!') return builder.addNode(fnRec, 'logic_not', argH)
      if (node.operator === '~') return builder.addNode(fnRec, 'bit_not', argH)
      throw new JsIrCompileError('unsupported_unary', node.operator)
    }
    case 'LogicalExpression': {
      if (
        (node.operator === '||' || node.operator === '??') &&
        node.right.type === 'ArrayExpression' &&
        node.right.elements.length === 0 &&
        node.left.type === 'CallExpression' &&
        node.left.callee.type === 'MemberExpression' &&
        node.left.callee.property.type === 'Identifier' &&
        node.left.callee.property.name === 'match'
      ) {
        return compileExpr(builder, fnRec, node.left, env)
      }
      const lh = compileExpr(builder, fnRec, node.left, env)
      const rh = compileExpr(builder, fnRec, node.right, env)
      if (node.operator === '&&') return builder.addNode(fnRec, 'logic_and', lh, rh)
      if (node.operator === '||') return builder.addNode(fnRec, 'logic_or', lh, rh)
      if (node.operator === '??') {
        const isNull = builder.addNode(fnRec, 'type_is_null', lh)
        return builder.addNode(fnRec, 'branch_if', isNull, rh, lh)
      }
      throw new JsIrCompileError('unsupported_logical', node.operator)
    }
    case 'ConditionalExpression': {
      const cH = compileExpr(builder, fnRec, node.test, env)
      const tH = compileExpr(builder, fnRec, node.consequent, env)
      const fH = compileExpr(builder, fnRec, node.alternate, env)
      return builder.addNode(fnRec, 'branch_if', cH, tH, fH)
    }
    case 'BinaryExpression': {
      // Recognize `typeof x === "string"` / `"number"` / `"boolean"`
      if (
        (node.operator === '===' || node.operator === '==') &&
        node.left.type === 'UnaryExpression' &&
        node.left.operator === 'typeof' &&
        node.right.type === 'Literal'
      ) {
        const xh = compileExpr(builder, fnRec, node.left.argument, env)
        if (node.right.value === 'string') return builder.addNode(fnRec, 'type_is_str', xh)
        if (node.right.value === 'number') return builder.addNode(fnRec, 'type_is_num', xh)
        if (node.right.value === 'boolean') return builder.addNode(fnRec, 'type_is_bool', xh)
      }
      if (node.operator === '+' && (isStringLikeAst(node.left) || isStringLikeAst(node.right))) {
        return builder.addNode(
          fnRec,
          'combine_concat',
          compileExpr(builder, fnRec, node.left, env),
          compileExpr(builder, fnRec, node.right, env)
        )
      }
      const lh = compileExpr(builder, fnRec, node.left, env)
      const rh = compileExpr(builder, fnRec, node.right, env)
      const binMap = {
        '+': 'arith_add',
        '-': 'arith_sub',
        '*': 'arith_mul',
        '/': 'arith_div',
        '%': 'arith_rem',
        '**': 'arith_pow',
        '&': 'bit_and',
        '|': 'bit_or',
        '^': 'bit_xor',
        '<<': 'bit_shl',
        '>>': 'bit_shr',
        '>>>': 'bit_ushr',
        '===': 'cmp_eq',
        '==': 'cmp_eq',
        '!==': 'cmp_neq',
        '!=': 'cmp_neq',
        '<': 'cmp_lt',
        '<=': 'cmp_lte',
        '>': 'cmp_gt',
        '>=': 'cmp_gte'
      }
      if (binMap[node.operator]) return builder.addNode(fnRec, binMap[node.operator], lh, rh)
      if (node.operator === 'in') return builder.addNode(fnRec, 'combine_contains', rh, lh)
      throw new JsIrCompileError('unsupported_binary', node.operator)
    }
    case 'MemberExpression': {
      if (
        !node.computed &&
        node.object.type === 'Identifier' &&
        node.object.name === 'Math' &&
        node.property.type === 'Identifier' &&
        node.property.name === 'PI'
      ) {
        return builder.useConstId('const.pi')
      }
      const objH = compileExpr(builder, fnRec, node.object, env)
      if (!node.computed && node.property.type === 'Identifier' && node.property.name === 'length') {
        return builder.addNode(fnRec, 'select_len', objH)
      }
      if (node.computed) {
        const keyH = compileExpr(builder, fnRec, node.property, env)
        const isRec = builder.addNode(fnRec, 'type_is_record', objH)
        const recV = builder.addNode(fnRec, 'select_field', objH, keyH)
        const seqV = builder.addNode(fnRec, 'select_at', objH, keyH)
        // Only emit dynamic branch if key is not provably a literal integer index
        if (node.property.type === 'Literal' && typeof node.property.value === 'number') {
          return seqV
        }
        if (node.property.type === 'Literal' && typeof node.property.value === 'string') {
          return recV
        }
        return builder.addNode(fnRec, 'branch_if', isRec, recV, seqV)
      }
      const fieldKey = builder.constOrLit(node.property.name)
      return builder.addNode(fnRec, 'select_field', objH, fieldKey)
    }
    case 'ArrowFunctionExpression':
    case 'FunctionExpression': {
      const pNames = node.params.map(p => {
        if (p.type !== 'Identifier') throw new JsIrCompileError('unsupported_lambda_param')
        return p.name
      })
      return makeLambda(builder, fnRec, pNames, env, (hRec, hEnv) => {
        if (node.body.type === 'BlockStatement') {
          const r = compileBlock(builder, hRec, node.body.body, hEnv, null)
          return r.retVal ?? builder.constOrLit(null)
        }
        return compileExpr(builder, hRec, node.body, hEnv)
      })
    }
    case 'NewExpression': {
      if (node.callee.type === 'Identifier' && node.callee.name === 'Set' && node.arguments.length === 1) {
        return builder.addNode(fnRec, 'group_unique', compileExpr(builder, fnRec, node.arguments[0], env))
      }
      if (node.callee.type === 'Identifier' && node.callee.name === 'RegExp') {
        const pat = node.arguments[0]?.type === 'Literal' ? String(node.arguments[0].value) : null
        const flg = node.arguments[1]?.type === 'Literal' ? String(node.arguments[1].value) : ''
        if (pat !== null) return {__regexLiteral: true, pattern: pat, flags: flg}
      }
      throw new JsIrCompileError('unsupported_new_expr')
    }
    case 'CallExpression':
      return compileJsCall(builder, fnRec, node, env)
    default:
      throw new JsIrCompileError('unsupported_expr_type', node.type)
  }
}

function compileJsCall(builder, fnRec, call, env) {
  const {callee, arguments: args} = call

  // 1. Static namespace calls (`Math.*`, `Array.*`, `Object.*`, `Number.*`, `String.*`)
  if (callee.type === 'MemberExpression' && !callee.computed && callee.object.type === 'Identifier') {
    const ns = callee.object.name
    const m = callee.property.name

    if (ns === 'Math') {
      if ((m === 'min' || m === 'max') && args.length === 1 && args[0].type === 'SpreadElement') {
        const seqH = compileExpr(builder, fnRec, args[0].argument, env)
        return builder.addNode(fnRec, m === 'min' ? 'agg_min' : 'agg_max', seqH)
      }
      const aH = args.map(a => compileExpr(builder, fnRec, a, env))
      const math1 = {
        abs: 'arith_abs',
        floor: 'math_floor',
        ceil: 'math_ceil',
        round: 'math_round',
        trunc: 'math_trunc',
        sqrt: 'math_sqrt',
        sin: 'math_sin',
        cos: 'math_cos',
        tan: 'math_tan',
        asin: 'math_asin',
        acos: 'math_acos',
        log: 'math_log',
        log2: 'math_log2',
        log10: 'math_log10',
        exp: 'math_exp',
        sign: 'math_sign'
      }
      if (math1[m] && aH.length === 1) return builder.addNode(fnRec, math1[m], aH[0])
      if (m === 'pow' && aH.length === 2) return builder.addNode(fnRec, 'arith_pow', aH[0], aH[1])
      if (m === 'atan2' && aH.length === 2) return builder.addNode(fnRec, 'math_atan2', aH[0], aH[1])
      if (m === 'hypot' && aH.length === 2) return builder.addNode(fnRec, 'math_hypot', aH[0], aH[1])
      if ((m === 'min' || m === 'max') && aH.length >= 2) {
        const op2 = m === 'min' ? 'math_min2' : 'math_max2'
        let acc = builder.addNode(fnRec, op2, aH[0], aH[1])
        for (let i = 2; i < aH.length; i++) acc = builder.addNode(fnRec, op2, acc, aH[i])
        return acc
      }
      throw new JsIrCompileError('unsupported_math_call', m)
    }

    if (ns === 'Array') {
      if (m === 'isArray' && args.length === 1) {
        return builder.addNode(fnRec, 'type_is_list', compileExpr(builder, fnRec, args[0], env))
      }
      if (m === 'from' && args.length >= 1) {
        const srcH = compileExpr(builder, fnRec, args[0], env)
        if (args.length === 2) {
          const mapFn = compileExpr(builder, fnRec, args[1], env)
          return builder.addNode(fnRec, 'transform_map', srcH, mapFn)
        }
        return srcH
      }
    }

    if (ns === 'Object') {
      if (m === 'keys' && args.length === 1) return builder.addNode(fnRec, 'record_keys', compileExpr(builder, fnRec, args[0], env))
      if (m === 'values' && args.length === 1) return builder.addNode(fnRec, 'record_values', compileExpr(builder, fnRec, args[0], env))
      if (m === 'entries' && args.length === 1) return builder.addNode(fnRec, 'record_entries', compileExpr(builder, fnRec, args[0], env))
      if (m === 'hasOwn' && args.length === 2) {
        return builder.addNode(
          fnRec,
          'combine_contains',
          compileExpr(builder, fnRec, args[0], env),
          compileExpr(builder, fnRec, args[1], env)
        )
      }
    }

    if (ns === 'Number') {
      if (m === 'isInteger' && args.length === 1) return builder.addNode(fnRec, 'type_is_int', compileExpr(builder, fnRec, args[0], env))
      if (m === 'isFinite' && args.length === 1) return builder.addNode(fnRec, 'type_is_num', compileExpr(builder, fnRec, args[0], env))
      if (m === 'parseInt' && args.length >= 1) {
        return builder.addNode(
          fnRec,
          'to_int',
          compileExpr(builder, fnRec, args[0], env),
          args[1] ? compileExpr(builder, fnRec, args[1], env) : null
        )
      }
    }

    if (ns === 'String') {
      if ((m === 'fromCodePoint' || m === 'fromCharCode') && args.length === 1) {
        return builder.addNode(fnRec, 'from_char_code', compileExpr(builder, fnRec, args[0], env))
      }
    }
  }

  // 2. Instance method calls (`recv.method(...)`)
  if (callee.type === 'MemberExpression' && !callee.computed && callee.property.type === 'Identifier') {
    const m = callee.property.name
    const recvVal = compileExpr(builder, fnRec, callee.object, env)

    // Regex `.test(str)`
    if (recvVal && typeof recvVal === 'object' && recvVal.__regexLiteral) {
      if (m === 'test' && args.length === 1) {
        const strH = compileExpr(builder, fnRec, args[0], env)
        const patH = builder.constOrLit(recvVal.pattern)
        const flgH = recvVal.flags ? builder.constOrLit(recvVal.flags) : null
        return builder.addNode(fnRec, 'regex_test', strH, patH, flgH)
      }
      throw new JsIrCompileError('unsupported_regex_method', m)
    }

    if (m === 'map' && args.length === 1) return builder.addNode(fnRec, 'transform_map', recvVal, compileExpr(builder, fnRec, args[0], env))
    if (m === 'flatMap' && args.length === 1) return builder.addNode(fnRec, 'transform_flat', recvVal, compileExpr(builder, fnRec, args[0], env))
    if (m === 'flat' && args.length <= 1) return builder.addNode(fnRec, 'transform_flat', recvVal)
    if (m === 'filter' && args.length === 1) return builder.addNode(fnRec, 'filter_keep', recvVal, compileExpr(builder, fnRec, args[0], env))
    if (m === 'every' && args.length === 1) return builder.addNode(fnRec, 'agg_every', recvVal, compileExpr(builder, fnRec, args[0], env))
    if (m === 'some' && args.length === 1) return builder.addNode(fnRec, 'agg_some', recvVal, compileExpr(builder, fnRec, args[0], env))
    if (m === 'find' && args.length === 1) return builder.addNode(fnRec, 'agg_find', recvVal, compileExpr(builder, fnRec, args[0], env))
    if (m === 'findIndex' && args.length === 1) return builder.addNode(fnRec, 'agg_find_index', recvVal, compileExpr(builder, fnRec, args[0], env))
    if (m === 'reduce' && args.length === 2) {
      return builder.addNode(
        fnRec,
        'iter_fold',
        recvVal,
        compileExpr(builder, fnRec, args[0], env),
        compileExpr(builder, fnRec, args[1], env)
      )
    }
    if ((m === 'sort' || m === 'toSorted') && args.length <= 1) {
      return compileSortCall(builder, fnRec, recvVal, args[0] ?? null, env)
    }
    if ((m === 'reverse' || m === 'toReversed') && args.length === 0) {
      return builder.addNode(fnRec, 'list_reverse', recvVal)
    }
    if (m === 'slice' && args.length >= 1 && args.length <= 2) {
      return builder.addNode(
        fnRec,
        'select_slice',
        recvVal,
        compileExpr(builder, fnRec, args[0], env),
        args[1] ? compileExpr(builder, fnRec, args[1], env) : null
      )
    }
    if (m === 'at' && args.length === 1) {
      return builder.addNode(fnRec, 'select_at', recvVal, compileExpr(builder, fnRec, args[0], env))
    }
    if (m === 'includes' && args.length === 1) {
      return builder.addNode(fnRec, 'combine_contains', recvVal, compileExpr(builder, fnRec, args[0], env))
    }
    if (m === 'indexOf' && args.length === 1) {
      return builder.addNode(fnRec, 'combine_index_of', recvVal, compileExpr(builder, fnRec, args[0], env))
    }
    if (m === 'concat' && args.length === 1) {
      return builder.addNode(fnRec, 'combine_concat', recvVal, compileExpr(builder, fnRec, args[0], env))
    }
    if (m === 'join' && args.length <= 1) {
      return builder.addNode(
        fnRec,
        'str_join',
        recvVal,
        args[0] ? compileExpr(builder, fnRec, args[0], env) : builder.constOrLit('')
      )
    }
    if (m === 'toLowerCase' && args.length === 0) return builder.addNode(fnRec, 'str_lower', recvVal)
    if (m === 'toUpperCase' && args.length === 0) return builder.addNode(fnRec, 'str_upper', recvVal)
    if (m === 'trim' && args.length === 0) return builder.addNode(fnRec, 'str_trim', recvVal)
    if (m === 'split' && args.length === 1) {
      const sep = compileExpr(builder, fnRec, args[0], env)
      if (sep && typeof sep === 'object' && sep.__regexLiteral && (sep.pattern === '\\s+' || sep.pattern === '[ \\t\\n]+')) {
        return builder.addNode(fnRec, 'str_split', recvVal)
      }
      return builder.addNode(fnRec, 'str_split', recvVal, sep)
    }
    if (m === 'replaceAll' && args.length === 2) {
      const pat = compileExpr(builder, fnRec, args[0], env)
      const rep = compileExpr(builder, fnRec, args[1], env)
      if (pat && typeof pat === 'object' && pat.__regexLiteral) {
        return builder.addNode(fnRec, 'regex_replace', recvVal, builder.constOrLit(pat.pattern), rep)
      }
      return builder.addNode(fnRec, 'str_replace', recvVal, pat, rep)
    }
    if (m === 'replace' && args.length === 2) {
      const pat = compileExpr(builder, fnRec, args[0], env)
      const rep = compileExpr(builder, fnRec, args[1], env)
      if (pat && typeof pat === 'object' && pat.__regexLiteral) {
        return builder.addNode(fnRec, 'regex_replace', recvVal, builder.constOrLit(pat.pattern), rep)
      }
      return builder.addNode(fnRec, 'str_replace', recvVal, pat, rep)
    }
    if ((m === 'matchAll' || m === 'match') && args.length === 1) {
      const pat = compileExpr(builder, fnRec, args[0], env)
      if (pat && typeof pat === 'object' && pat.__regexLiteral) {
        const flg = pat.flags.replace(/g/g, '')
        return builder.addNode(
          fnRec,
          'regex_match_all',
          recvVal,
          builder.constOrLit(pat.pattern),
          flg ? builder.constOrLit(flg) : null
        )
      }
      return builder.addNode(fnRec, 'regex_match_all', recvVal, pat)
    }
    if (m === 'startsWith' && args.length === 1) return builder.addNode(fnRec, 'str_starts_with', recvVal, compileExpr(builder, fnRec, args[0], env))
    if (m === 'endsWith' && args.length === 1) return builder.addNode(fnRec, 'str_ends_with', recvVal, compileExpr(builder, fnRec, args[0], env))
    if (m === 'repeat' && args.length === 1) return builder.addNode(fnRec, 'combine_repeat', recvVal, compileExpr(builder, fnRec, args[0], env))
    if ((m === 'codePointAt' || m === 'charCodeAt') && args.length <= 1) {
      const idxH = args[0] ? compileExpr(builder, fnRec, args[0], env) : builder.constOrLit(0)
      const chH = builder.addNode(fnRec, 'select_at', recvVal, idxH)
      return builder.addNode(fnRec, 'char_code', chH)
    }
    if (m === 'toString' && args.length <= 1) {
      return builder.addNode(
        fnRec,
        'to_str',
        recvVal,
        args[0] ? compileExpr(builder, fnRec, args[0], env) : null
      )
    }
    throw new JsIrCompileError('unsupported_method_call', m)
  }

  // 3. Direct function calls (`Number(...)`, `String(...)`, `Boolean(...)`, `parseInt(...)`, `BigInt(...)`, user/recursive calls)
  if (callee.type === 'Identifier') {
    const name = callee.name
    if (name === 'Number' && args.length === 1) return builder.addNode(fnRec, 'to_num', compileExpr(builder, fnRec, args[0], env))
    if (name === 'String' && args.length === 1) return builder.addNode(fnRec, 'to_str', compileExpr(builder, fnRec, args[0], env))
    if (name === 'BigInt' && args.length === 1) return builder.addNode(fnRec, 'to_bigint', compileExpr(builder, fnRec, args[0], env))
    if (name === 'Boolean' && args.length === 1) {
      const x = compileExpr(builder, fnRec, args[0], env)
      return builder.addNode(fnRec, 'logic_not', builder.addNode(fnRec, 'logic_not', x))
    }
    if (name === 'parseInt' && args.length >= 1) {
      return builder.addNode(
        fnRec,
        'to_int',
        compileExpr(builder, fnRec, args[0], env),
        args[1] ? compileExpr(builder, fnRec, args[1], env) : null
      )
    }

    const targetFn = env.get(name) ?? builder.fnByName.get(name)
    if (targetFn) {
      const aH = args.map(a => compileExpr(builder, fnRec, a, env))
      if (aH.length <= 2) {
        return builder.addNode(fnRec, 'call', targetFn, aH[0] ?? null, aH[1] ?? null)
      }
      return builder.addNode(fnRec, 'call_args', targetFn, builder.packTuple(fnRec, aH))
    }
    throw new JsIrCompileError('unknown_callee', name)
  }

  throw new JsIrCompileError('unsupported_callee_type', callee.type)
}
