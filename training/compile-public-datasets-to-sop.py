#!/usr/bin/env python3
"""Offline Compiler: Public Datasets (MBPP Train 601..974 & APPS Train Intro) -> Canonical SOPLang `js-ir` Circuits.

Strictly offline build tool (`jsMiniBrain.md §4 & §7`):
  - Reads ONLY official MBPP train split (`task_id` 601..974, CC BY 4.0; sealed test 11..510 NEVER read!)
    using the pre-computed `training/data/mbpp-train-split.json` (`300` train / `74` dev).
  - Reads `external-data/apps-intro/apps-train-intro-fn.jsonl` (`codeparrot/apps` train split, MIT; `test.jsonl`
    NEVER downloaded or read), pre-splitting eligible introductory tasks into `apps-train` and `apps-dev` with
    0 5-word problem-body overlap against `mbpp-dev` and `apps-dev`.
  - Translates Python AST reference solutions into formal closed SOPLang `js-ir` circuits (`src/jsminibrain/schemas/js-ir/schema.sop`),
    recording honest `feature_not_implemented` categories for unsupported host modules/constructs (`re`, `class`,
    in-place matrix mutation, `heapq`/`itertools`, etc.) so the full 374 MBPP train denominator remains 100% visible!
  - Writes compiled candidate `.sop` records & extracted JSON test cases to `runs/jsminibrain-compiled-datasets.json`
    for strict Node verification (`soplang-nlu` `checkCircuit`, 100% replay equivalence, preview-vs-native parity).
"""

from __future__ import annotations
import ast
import hashlib
import json
import math
import re
import signal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOPWORLDS = ROOT.parent.parent if (ROOT.parent.parent / 'external-data').exists() else ROOT.parent
MBPP_PATH = SOPWORLDS / 'external-data/mbpp/mbpp.jsonl'
APPS_PATH = SOPWORLDS / 'external-data/apps-intro/apps-train-intro-fn.jsonl'
SPLIT_JSON_PATH = ROOT / 'training/data/mbpp-train-split.json'
OUT_JSON_PATH = ROOT / 'runs/jsminibrain-compiled-datasets.json'


PRIM_CONSTS = {
    ('int', 0): ('const.0', '0', 'int'),
    ('int', 1): ('const.1', '1', 'int'),
    ('int', 2): ('const.2', '2', 'int'),
    ('int', -1): ('const.neg1', '-1', 'int'),
    ('int', 10): ('const.10', '10', 'int'),
    ('num', 0.5): ('const.half', '0.5', 'num'),
    ('bool', True): ('const.true', 'true', 'bool'),
    ('bool', False): ('const.false', 'false', 'bool'),
    ('null', None): ('const.null', 'null', 'null'),
    ('str', ''): ('const.empty_str', 'empty_str', 'str'),
    ('str', ' '): ('const.space_str', 'space_str', 'str'),
}


class UnsupportedFeature(Exception):
    def __init__(self, category: str, detail: str = ''):
        super().__init__(f'{category}:{detail}' if detail else category)
        self.category = category
        self.detail = detail


def is_json_compatible_value(v, depth: int = 0) -> bool:
    if depth > 8:
        return False
    if v is None or isinstance(v, (bool, str)):
        return True
    if isinstance(v, int):
        return abs(v) <= 9007199254740991  # JS Number.MAX_SAFE_INTEGER for JSON test parity
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, (list, tuple)):
        return len(v) <= 500 and all(is_json_compatible_value(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return (
            len(v) <= 200
            and all(isinstance(k, str) and is_json_compatible_value(val, depth + 1) for k, val in v.items())
        )
    return False


def normalize_py_val(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [normalize_py_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k): normalize_py_val(val) for k, val in v.items()}
    raise ValueError('non_json_type')


class _Timeout(Exception):
    pass


def _alarm_handler(_signum, _frame):
    raise _Timeout()


def extract_mbpp_tests(row: dict) -> tuple[str | None, list[dict]]:
    """Safely evaluate MBPP Python reference + test assertions to extract clean JSON (inputs, output) pairs."""
    code = row['code'].replace('\r\n', '\n')
    setup = (row.get('test_setup_code') or '').replace('\r\n', '\n')
    all_asserts = list(row.get('test_list') or []) + list(row.get('challenge_test_list') or [])

    ns: dict = {}
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        if setup.strip():
            exec(compile(setup, '<setup>', 'exec'), ns)
        exec(compile(code, '<code>', 'exec'), ns)

        entry_name = None
        tests = []
        for idx, t_line in enumerate(all_asserts):
            t_tree = ast.parse(t_line.strip())
            if not t_tree.body or not isinstance(t_tree.body[0], ast.Assert):
                continue
            test_expr = t_tree.body[0].test
            if not isinstance(test_expr, ast.Compare) or len(test_expr.ops) != 1:
                continue
            if not isinstance(test_expr.ops[0], ast.Eq):
                continue
            left = test_expr.left
            # Unwrap `math.isclose(fn(...), expected)` or `set(fn(...)) == ...`? Only exact `fn(...) == rhs`
            if not isinstance(left, ast.Call) or not isinstance(left.func, ast.Name):
                continue
            if left.keywords:
                continue
            fname = left.func.id
            if entry_name is None:
                entry_name = fname
            elif fname != entry_name:
                continue

            arg_vals = [eval(compile(ast.Expression(a), '<arg>', 'eval'), ns) for a in left.args]
            actual_out = ns[fname](*[eval(compile(ast.Expression(a), '<arg2>', 'eval'), ns) for a in left.args])
            exp_out = eval(compile(ast.Expression(test_expr.comparators[0]), '<exp>', 'eval'), ns)
            if actual_out != exp_out and not (
                isinstance(actual_out, float) and isinstance(exp_out, (int, float)) and math.isclose(actual_out, exp_out, rel_tol=1e-6)
            ):
                continue
            if not is_json_compatible_value(arg_vals) or not is_json_compatible_value(actual_out):
                return entry_name, []
            tests.append({
                'id': f'ex.{len(tests) + 1}',
                'origin': 'dataset',
                'inputs': normalize_py_val(arg_vals),
                'output': normalize_py_val(actual_out),
            })
        return entry_name, tests
    except Exception:
        return None, []
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


class SopIrBuilder:
    """Translates a pure Python module AST into a closed SOPLang `js-ir` circuit."""

    def __init__(self, entry_name: str):
        self.entry_name = entry_name
        self.fn_seq = 0
        self.var_seq = 0
        self.lit_seq = 0
        self.node_seq = 0
        self.used_consts: dict[str, tuple[str, str]] = {}
        self.literals: list[tuple[str, str, str, str]] = []  # (id, ptype, encoding, raw)
        self.lit_dedup: dict[tuple[str, str, str], str] = {}
        self.functions: list[dict] = []  # {id, kind, return_type, export_name, params, nodes, ret_val}
        self.fn_by_py_name: dict[str, str] = {}

    def new_fn(self, kind: str, export_name: str, return_type: str = 'any') -> dict:
        self.fn_seq += 1
        fn_id = f'fn.{self.fn_seq}'
        fn_rec = {
            'id': fn_id,
            'kind': kind,
            'return_type': return_type,
            'export_name': export_name,
            'params': [],
            'nodes': [],
            'ret_val': None,
        }
        self.functions.append(fn_rec)
        return fn_rec

    def add_param(self, fn_rec: dict, hint_name: str, ptype: str = 'any') -> str:
        self.var_seq += 1
        vid = f'var.{self.var_seq}'
        idx = len(fn_rec['params']) + 1
        fn_rec['params'].append({'id': vid, 'index': idx, 'ptype': ptype, 'hint_name': hint_name})
        return vid

    def const_or_lit(self, val) -> str:
        if val is None:
            key = ('null', None)
        elif isinstance(val, bool):
            key = ('bool', val)
        elif isinstance(val, int):
            if abs(val) > 1_000_000_000:
                raise UnsupportedFeature('large_constant_overflow', str(val))
            key = ('int', val)
        elif isinstance(val, float):
            if math.isclose(val, math.pi, rel_tol=1e-12):
                self.used_consts['const.pi'] = ('pi', 'num')
                return 'const.pi'
            key = ('num', val)
        elif isinstance(val, str):
            if len(val) > 16:
                raise UnsupportedFeature('long_embedded_string_constant', str(len(val)))
            key = ('str', val)
        elif isinstance(val, (list, tuple)) and len(val) == 0:
            self.used_consts['const.empty_list'] = ('empty_list', 'list')
            return 'const.empty_list'
        elif isinstance(val, dict) and len(val) == 0:
            self.used_consts['const.empty_rec'] = ('empty_rec', 'record')
            return 'const.empty_rec'
        else:
            key = None

        if key in PRIM_CONSTS:
            cid, cname, ptype = PRIM_CONSTS[key]
            self.used_consts[cid] = (cname, ptype)
            return cid

        if isinstance(val, int):
            lkey = ('int', 'json', json.dumps(val))
        elif isinstance(val, float):
            raise UnsupportedFeature('arbitrary_float_constant_ungrounded', str(val))
        elif isinstance(val, str):
            lkey = ('str', 'string', val)
        else:
            raise UnsupportedFeature('complex_constant_literal', type(val).__name__)

        if lkey in self.lit_dedup:
            return self.lit_dedup[lkey]
        self.lit_seq += 1
        lid = f'lit.{self.lit_seq}'
        self.literals.append((lid, lkey[0], lkey[1], lkey[2]))
        self.lit_dedup[lkey] = lid
        return lid

    def add_node(self, fn_rec: dict, op: str, family: str, out_type: str, a=None, b=None, c=None) -> str:
        self.node_seq += 1
        nid = f'node.{self.node_seq}'
        fn_rec['nodes'].append({
            'id': nid,
            'op': op,
            'family': family,
            'out_type': out_type,
            'a': a,
            'b': b,
            'c': c,
        })
        return nid

    def to_sop(self) -> str:
        lines = ['@mod.1 js-ir.module path="src/solution.mjs" revision=1']
        for cid, (cname, ptype) in self.used_consts.items():
            lines.append(f'@{cid} js-ir.const_prim cname={cname} ptype={ptype}')
        for lid, ptype, enc, raw in self.literals:
            lines.append(f'@{lid} js-ir.literal ptype={ptype} encoding={enc} raw={json.dumps(raw)}')
        for fn in self.functions:
            lines.append(
                f'@{fn["id"]} js-ir.fn module=$mod.1 kind={fn["kind"]} return_type={fn["return_type"]} export_name={json.dumps(fn["export_name"])}'
            )
            for p in fn['params']:
                lines.append(
                    f'@{p["id"]} js-ir.param fn=${fn["id"]} index={p["index"]} ptype={p["ptype"]} hint_name={json.dumps(p["hint_name"])}'
                )
            for n in fn['nodes']:
                slots = []
                if n['a']:
                    slots.append(f'a=${n["a"]}')
                if n['b']:
                    slots.append(f'b=${n["b"]}')
                if n['c']:
                    slots.append(f'c=${n["c"]}')
                tail = (' ' + ' '.join(slots)) if slots else ''
                lines.append(
                    f'@{n["id"]} js-ir.node fn=${fn["id"]} op={n["op"]} family={n["family"]} out_type={n["out_type"]}{tail}'
                )
            ret_num = fn['id'].split('.')[1]
            lines.append(f'@ret.{ret_num} js-ir.return fn=${fn["id"]} value=${fn["ret_val"]}')
        return '\n'.join(lines)


def compile_python_to_sop(code: str, entry_name: str) -> str:
    tree = ast.parse(code.replace('\r\n', '\n'))
    fn_defs: list[ast.FunctionDef] = []
    global_consts: dict[str, str] = {}

    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in stmt.names] if isinstance(stmt, ast.Import) else [stmt.module or '']
            for m in mods:
                base = m.split('.')[0]
                if base == 're':
                    raise UnsupportedFeature('python_regex_module', m)
                if base in ('heapq', 'bisect'):
                    raise UnsupportedFeature('python_heapq_or_bisect', m)
                if base in ('itertools', 'functools'):
                    raise UnsupportedFeature('python_itertools_or_functools', m)
                if base == 'collections':
                    raise UnsupportedFeature('python_collections_module', m)
                if base not in ('math', 'sys', 'operator'):
                    raise UnsupportedFeature('python_external_import', m)
        elif isinstance(stmt, ast.ClassDef):
            raise UnsupportedFeature('custom_class_definition', stmt.name)
        elif isinstance(stmt, ast.FunctionDef):
            fn_defs.append(stmt)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if isinstance(stmt.value, ast.Constant):
                global_consts[stmt.targets[0].id] = stmt.value.value
        else:
            raise UnsupportedFeature('top_level_imperative_stmt', type(stmt).__name__)

    entry_ast = next((f for f in fn_defs if f.name == entry_name), None)
    if entry_ast is None:
        raise UnsupportedFeature('missing_entry_function', entry_name)

    ordered_defs = [entry_ast] + [f for f in fn_defs if f.name != entry_name]
    builder = SopIrBuilder(entry_name)

    # Pre-declare all top-level functions so mutual & self recursion work cleanly
    fn_recs_by_name: dict[str, dict] = {}
    for idx, f_ast in enumerate(ordered_defs):
        if f_ast.args.vararg or f_ast.args.kwarg or f_ast.args.defaults:
            raise UnsupportedFeature('default_or_variadic_params', f_ast.name)
        rec = builder.new_fn('entry' if idx == 0 else 'helper', f_ast.name)
        builder.fn_by_py_name[f_ast.name] = rec['id']
        fn_recs_by_name[f_ast.name] = rec

    for f_ast in ordered_defs:
        rec = fn_recs_by_name[f_ast.name]
        env: dict[str, str] = {}
        for k, v in global_consts.items():
            env[k] = builder.const_or_lit(v)
        for arg in f_ast.args.args:
            clean_p = re.sub(r'[^A-Za-z0-9_]', '_', arg.arg) or 'p'
            env[arg.arg] = builder.add_param(rec, clean_p)
        ret_h = compile_stmt_list(builder, rec, f_ast.body, env)
        if ret_h is None:
            ret_h = builder.const_or_lit(None)
        rec['ret_val'] = ret_h

    return builder.to_sop()


def make_lambda_helper(builder: SopIrBuilder, param_names: list[str], captured_env: dict[str, str], build_body_fn) -> str:
    """Create a pure helper `@fn.K` Note: jsMiniBrain helper functions take explicit parameters only (no implicit outer variable capture)."""
    helper_rec = builder.new_fn('helper', f'lambda_{builder.fn_seq + 1}')
    local_env: dict[str, str] = {}
    # Constants (`const.*` and `lit.*` and `fn.*`) are globally addressable in any `@fn.K`!
    for k, h in captured_env.items():
        if h.startswith(('const.', 'lit.', 'fn.')):
            local_env[k] = h
    p_handles = []
    for pn in param_names:
        ph = builder.add_param(helper_rec, pn)
        local_env[pn] = ph
        p_handles.append(ph)
    ret_h = build_body_fn(helper_rec, local_env, p_handles)
    helper_rec['ret_val'] = ret_h
    return helper_rec['id']


def expr_uses_outer_locals(node: ast.AST, bound_names: set[str], outer_env: dict[str, str]) -> list[str]:
    used = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            nm = sub.id
            if nm not in bound_names and nm in outer_env and not outer_env[nm].startswith(('const.', 'lit.', 'fn.')):
                if nm not in used:
                    used.append(nm)
    return used


def compile_stmt_list(builder: SopIrBuilder, fn_rec: dict, stmts: list[ast.stmt], env: dict[str, str]) -> str | None:
    if not stmts:
        return None
    for idx, st in enumerate(stmts):
        rest = stmts[idx + 1:]

        # Skip docstring Expr
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            continue

        if isinstance(st, ast.Pass):
            continue

        if isinstance(st, ast.FunctionDef):
            # Nested non-capturing helper function
            if st.args.vararg or st.args.kwarg or st.args.defaults:
                raise UnsupportedFeature('default_or_variadic_params', st.name)
            p_names = [a.arg for a in st.args.args]
            captured = expr_uses_outer_locals(st, set(p_names) | {st.name}, env)
            if captured:
                raise UnsupportedFeature('closure_captures_outer_local', ','.join(captured))
            sub_rec = builder.new_fn('helper', st.name)
            env[st.name] = sub_rec['id']
            builder.fn_by_py_name[st.name] = sub_rec['id']
            sub_env = {k: h for k, h in env.items() if h.startswith(('const.', 'lit.', 'fn.'))}
            for pn in p_names:
                sub_env[pn] = builder.add_param(sub_rec, pn)
            r_h = compile_stmt_list(builder, sub_rec, st.body, sub_env)
            sub_rec['ret_val'] = r_h or builder.const_or_lit(None)
            continue

        if isinstance(st, ast.Return):
            return compile_expr(builder, fn_rec, st.value, env) if st.value is not None else builder.const_or_lit(None)

        if isinstance(st, ast.Assign):
            if len(st.targets) != 1:
                raise UnsupportedFeature('chained_assignment')
            tgt = st.targets[0]
            val_h = compile_expr(builder, fn_rec, st.value, env)
            if isinstance(tgt, ast.Name):
                env[tgt.id] = val_h
                continue
            if isinstance(tgt, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in tgt.elts):
                for ti, elt in enumerate(tgt.elts):
                    idx_h = builder.const_or_lit(ti)
                    env[elt.id] = builder.add_node(fn_rec, 'select_at', 'select', 'any', val_h, idx_h)
                continue
            raise UnsupportedFeature('in_place_mutation_assign', type(tgt).__name__)

        if isinstance(st, ast.AugAssign):
            if not isinstance(st.target, ast.Name) or st.target.id not in env:
                raise UnsupportedFeature('in_place_augassign_target')
            rhs_h = compile_expr(builder, fn_rec, st.value, env)
            env[st.target.id] = apply_binop(builder, fn_rec, st.op, env[st.target.id], rhs_h)
            continue

        if isinstance(st, ast.If):
            cond_h = compile_expr(builder, fn_rec, st.test, env)
            # Case A: `if cond: ... returns ...` followed by `else` or `rest`!
            env_then = dict(env)
            env_else = dict(env)
            if block_always_returns(st.body):
                then_ret = compile_stmt_list(builder, fn_rec, st.body, env_then)
                else_stmts = list(st.orelse) + list(rest)
                else_ret = compile_stmt_list(builder, fn_rec, else_stmts, env_else)
                if else_ret is None:
                    else_ret = builder.const_or_lit(None)
                return builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, then_ret, else_ret)

            # Case B: `if / else` updates one or more variables in `env`, then continues to `rest`!
            ret_then = compile_stmt_list(builder, fn_rec, st.body, env_then)
            ret_else = compile_stmt_list(builder, fn_rec, st.orelse, env_else) if st.orelse else None
            if ret_then is not None and ret_else is not None and not rest:
                return builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, ret_then, ret_else)
            if ret_then is not None or ret_else is not None:
                raise UnsupportedFeature('partial_branch_return_with_continuation')

            # Merge modified variables via `branch_if`
            all_keys = set(env_then.keys()) & set(env_else.keys())
            for k in sorted(all_keys):
                if env_then[k] != env_else[k]:
                    env[k] = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, env_then[k], env_else[k])
            continue

        if isinstance(st, ast.For):
            compile_for_loop(builder, fn_rec, st, env)
            continue

        if isinstance(st, ast.While):
            compile_while_loop(builder, fn_rec, st, env)
            continue

        # Simple list `.append(...)` / `.sort()` / `.reverse()` Expr statement on a local variable!
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Attribute):
            recv = st.value.func.value
            mname = st.value.func.attr
            if isinstance(recv, ast.Name) and recv.id in env:
                if mname == 'append' and len(st.value.args) == 1 and not st.value.keywords:
                    item_h = compile_expr(builder, fn_rec, st.value.args[0], env)
                    env[recv.id] = builder.add_node(fn_rec, 'combine_append', 'combine', 'list', env[recv.id], item_h)
                    continue
                if mname == 'sort' and not st.value.args:
                    rev = False
                    for kw in st.value.keywords:
                        if kw.arg == 'reverse' and isinstance(kw.value, ast.Constant):
                            rev = bool(kw.value.value)
                        else:
                            raise UnsupportedFeature('complex_list_sort_kw')
                    env[recv.id] = builder.add_node(
                        fn_rec, 'order_desc' if rev else 'order_asc', 'order', 'list', env[recv.id]
                    )
                    continue
                if mname == 'reverse' and not st.value.args and not st.value.keywords:
                    env[recv.id] = builder.add_node(fn_rec, 'list_reverse', 'transform', 'list', env[recv.id])
                    continue

        raise UnsupportedFeature('imperative_stmt', type(st).__name__)

    return None


def block_always_returns(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, ast.Return):
            return True
        if isinstance(st, ast.If) and st.orelse and block_always_returns(st.body) and block_always_returns(st.orelse):
            return True
    return False


def find_modified_vars(stmts: list[ast.stmt]) -> list[str]:
    mods = []
    for sub in ast.walk(ast.Module(body=stmts, type_ignores=[])):
        if isinstance(sub, ast.Assign):
            for t in sub.targets:
                if isinstance(t, ast.Name) and t.id not in mods:
                    mods.append(t.id)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    for e in t.elts:
                        if isinstance(e, ast.Name) and e.id not in mods:
                            mods.append(e.id)
        elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
            if sub.target.id not in mods:
                mods.append(sub.target.id)
        elif isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Call) and isinstance(sub.value.func, ast.Attribute):
            if isinstance(sub.value.func.value, ast.Name) and sub.value.func.attr in ('append', 'sort', 'reverse'):
                nm = sub.value.func.value.id
                if nm not in mods:
                    mods.append(nm)
    return mods


def has_break_continue_or_return(stmts: list[ast.stmt]) -> bool:
    for sub in ast.walk(ast.Module(body=stmts, type_ignores=[])):
        if isinstance(sub, (ast.Break, ast.Continue, ast.Return)):
            return True
    return False


def compile_for_loop(builder: SopIrBuilder, fn_rec: dict, st: ast.For, env: dict[str, str]):
    """Compile pure state-folding `for target in iter:` loops into `op.iter_fold` with packed state tuple when needed!"""
    if st.orelse or has_break_continue_or_return(st.body):
        raise UnsupportedFeature('for_loop_early_exit_or_orelse')

    seq_h = compile_expr(builder, fn_rec, st.iter, env)
    loop_vars: list[str] = []
    if isinstance(st.target, ast.Name):
        loop_vars = [st.target.id]
    elif isinstance(st.target, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in st.target.elts):
        loop_vars = [e.id for e in st.target.elts]
    else:
        raise UnsupportedFeature('complex_for_target')

    mod_vars = [v for v in find_modified_vars(st.body) if v in env and v not in loop_vars]
    if not mod_vars or len(mod_vars) > 3:
        raise UnsupportedFeature('for_loop_state_arity', str(len(mod_vars)))

    # Also pack any read-only outer local variables into the fold state (up to 3 state slots total) so the helper stays closure-free!
    used_outer = expr_uses_outer_locals(
        ast.Module(body=st.body, type_ignores=[]),
        set(loop_vars) | set(mod_vars),
        env,
    )
    state_vars = list(mod_vars) + [u for u in used_outer if u not in mod_vars]
    if len(state_vars) > 3:
        raise UnsupportedFeature('for_loop_captured_locals', str(len(state_vars)))

    if len(state_vars) == 1:
        init_state = env[state_vars[0]]
    else:
        s_handles = [env[v] for v in state_vars]
        init_state = builder.add_node(
            fn_rec,
            'list_make',
            'combine',
            'list',
            s_handles[0],
            s_handles[1] if len(s_handles) > 1 else None,
            s_handles[2] if len(s_handles) > 2 else None,
        )

    def build_step(h_rec, h_env, p_handles):
        acc_p, item_p = p_handles[0], p_handles[1]
        if len(state_vars) == 1:
            h_env[state_vars[0]] = acc_p
        else:
            for idx_s, sv in enumerate(state_vars):
                h_env[sv] = builder.add_node(h_rec, 'select_at', 'select', 'any', acc_p, builder.const_or_lit(idx_s))

        if len(loop_vars) == 1:
            h_env[loop_vars[0]] = item_p
        else:
            for idx_l, lv in enumerate(loop_vars):
                h_env[lv] = builder.add_node(h_rec, 'select_at', 'select', 'any', item_p, builder.const_or_lit(idx_l))

        compile_stmt_list(builder, h_rec, st.body, h_env)
        if len(state_vars) == 1:
            return h_env[state_vars[0]]
        out_s = [h_env[sv] for sv in state_vars]
        return builder.add_node(
            h_rec,
            'list_make',
            'combine',
            'list',
            out_s[0],
            out_s[1] if len(out_s) > 1 else None,
            out_s[2] if len(out_s) > 2 else None,
        )

    step_fn_id = make_lambda_helper(builder, ['acc', 'item'], env, build_step)
    folded = builder.add_node(fn_rec, 'iter_fold', 'iterate', 'any', seq_h, step_fn_id, init_state)
    if len(state_vars) == 1:
        env[state_vars[0]] = folded
    else:
        for idx_s, sv in enumerate(mod_vars):
            env[sv] = builder.add_node(fn_rec, 'select_at', 'select', 'any', folded, builder.const_or_lit(idx_s))


def compile_while_loop(builder: SopIrBuilder, fn_rec: dict, st: ast.While, env: dict[str, str]):
    if st.orelse or has_break_continue_or_return(st.body):
        raise UnsupportedFeature('while_loop_early_exit_or_orelse')
    mod_vars = [v for v in find_modified_vars(st.body) if v in env]
    used_outer = expr_uses_outer_locals(ast.Module(body=[ast.Expr(st.test), *st.body], type_ignores=[]), set(mod_vars), env)
    state_vars = list(mod_vars) + [u for u in used_outer if u not in mod_vars]
    if not state_vars or len(state_vars) > 3:
        raise UnsupportedFeature('while_loop_state_arity', str(len(state_vars)))

    if len(state_vars) == 1:
        init_state = env[state_vars[0]]
    else:
        sh = [env[v] for v in state_vars]
        init_state = builder.add_node(
            fn_rec, 'list_make', 'combine', 'list', sh[0], sh[1] if len(sh) > 1 else None, sh[2] if len(sh) > 2 else None
        )

    def unpack_state(h_rec, h_env, st_p):
        if len(state_vars) == 1:
            h_env[state_vars[0]] = st_p
        else:
            for i_s, sv in enumerate(state_vars):
                h_env[sv] = builder.add_node(h_rec, 'select_at', 'select', 'any', st_p, builder.const_or_lit(i_s))

    def build_cond(h_rec, h_env, p_handles):
        unpack_state(h_rec, h_env, p_handles[0])
        return compile_expr(builder, h_rec, st.test, h_env)

    def build_step(h_rec, h_env, p_handles):
        unpack_state(h_rec, h_env, p_handles[0])
        compile_stmt_list(builder, h_rec, st.body, h_env)
        if len(state_vars) == 1:
            return h_env[state_vars[0]]
        oh = [h_env[sv] for sv in state_vars]
        return builder.add_node(
            h_rec, 'list_make', 'combine', 'list', oh[0], oh[1] if len(oh) > 1 else None, oh[2] if len(oh) > 2 else None
        )

    cond_fn_id = make_lambda_helper(builder, ['st'], env, build_cond)
    step_fn_id = make_lambda_helper(builder, ['st'], env, build_step)
    res_state = builder.add_node(fn_rec, 'iter_while', 'iterate', 'any', init_state, cond_fn_id, step_fn_id)
    if len(state_vars) == 1:
        env[state_vars[0]] = res_state
    else:
        for i_s, sv in enumerate(mod_vars):
            env[sv] = builder.add_node(fn_rec, 'select_at', 'select', 'any', res_state, builder.const_or_lit(i_s))


def apply_binop(builder: SopIrBuilder, fn_rec: dict, op_node: ast.operator, left_h: str, right_h: str) -> str:
    if isinstance(op_node, ast.Add):
        return builder.add_node(fn_rec, 'arith_add', 'compute', 'num', left_h, right_h)
    if isinstance(op_node, ast.Sub):
        return builder.add_node(fn_rec, 'arith_sub', 'compute', 'num', left_h, right_h)
    if isinstance(op_node, ast.Mult):
        return builder.add_node(fn_rec, 'arith_mul', 'compute', 'num', left_h, right_h)
    if isinstance(op_node, ast.Div):
        return builder.add_node(fn_rec, 'arith_div', 'compute', 'num', left_h, right_h)
    if isinstance(op_node, ast.FloorDiv):
        return builder.add_node(fn_rec, 'arith_idiv', 'compute', 'int', left_h, right_h)
    if isinstance(op_node, ast.Mod):
        return builder.add_node(fn_rec, 'arith_mod', 'compute', 'int', left_h, right_h)
    if isinstance(op_node, ast.Pow):
        return builder.add_node(fn_rec, 'arith_pow', 'compute', 'num', left_h, right_h)
    if isinstance(op_node, ast.BitAnd):
        return builder.add_node(fn_rec, 'bit_and', 'compute', 'int', left_h, right_h)
    if isinstance(op_node, ast.BitOr):
        return builder.add_node(fn_rec, 'bit_or', 'compute', 'int', left_h, right_h)
    if isinstance(op_node, ast.BitXor):
        return builder.add_node(fn_rec, 'bit_xor', 'compute', 'int', left_h, right_h)
    if isinstance(op_node, ast.LShift):
        return builder.add_node(fn_rec, 'bit_shl', 'compute', 'int', left_h, right_h)
    if isinstance(op_node, ast.RShift):
        return builder.add_node(fn_rec, 'bit_shr', 'compute', 'int', left_h, right_h)
    raise UnsupportedFeature('unsupported_binop', type(op_node).__name__)


def is_sequence_expr(node: ast.AST) -> bool:
    if isinstance(node, (ast.List, ast.Tuple, ast.ListComp)):
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return True
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('list', 'sorted', 'str'):
        return True
    return False


def compile_expr(builder: SopIrBuilder, fn_rec: dict, node: ast.AST, env: dict[str, str]) -> str:
    if isinstance(node, ast.Constant):
        return builder.const_or_lit(node.value)

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in builder.fn_by_py_name:
            return builder.fn_by_py_name[node.id]
        raise UnsupportedFeature('unbound_identifier', node.id)

    if isinstance(node, (ast.List, ast.Tuple)):
        elts = [compile_expr(builder, fn_rec, e, env) for e in node.elts]
        if len(elts) == 0:
            return builder.const_or_lit([])
        if len(elts) <= 3:
            return builder.add_node(
                fn_rec,
                'list_make',
                'combine',
                'list',
                elts[0],
                elts[1] if len(elts) > 1 else None,
                elts[2] if len(elts) > 2 else None,
            )
        acc = builder.add_node(fn_rec, 'list_make', 'combine', 'list', elts[0], elts[1], elts[2])
        for extra in elts[3:]:
            acc = builder.add_node(fn_rec, 'combine_append', 'combine', 'list', acc, extra)
        return acc

    if isinstance(node, ast.Dict):
        acc = builder.const_or_lit({})
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                raise UnsupportedFeature('dict_unpack_spread')
            kh = compile_expr(builder, fn_rec, k_node, env)
            vh = compile_expr(builder, fn_rec, v_node, env)
            acc = builder.add_node(fn_rec, 'record_set', 'group', 'record', acc, kh, vh)
        return acc

    if isinstance(node, ast.UnaryOp):
        operand_h = compile_expr(builder, fn_rec, node.operand, env)
        if isinstance(node.op, ast.USub):
            return builder.add_node(fn_rec, 'arith_neg', 'compute', 'num', operand_h)
        if isinstance(node.op, ast.UAdd):
            return operand_h
        if isinstance(node.op, ast.Not):
            return builder.add_node(fn_rec, 'logic_not', 'compute', 'bool', operand_h)
        if isinstance(node.op, ast.Invert):
            return builder.add_node(fn_rec, 'bit_not', 'compute', 'int', operand_h)
        raise UnsupportedFeature('unsupported_unaryop', type(node.op).__name__)

    if isinstance(node, ast.BinOp):
        # String/list `+` concatenation vs numeric `+`, and string/list `*` repetition!
        if isinstance(node.op, ast.Add) and (is_sequence_expr(node.left) or is_sequence_expr(node.right)):
            lh = compile_expr(builder, fn_rec, node.left, env)
            rh = compile_expr(builder, fn_rec, node.right, env)
            return builder.add_node(fn_rec, 'combine_concat', 'combine', 'any', lh, rh)
        if isinstance(node.op, ast.Mult) and is_sequence_expr(node.left):
            lh = compile_expr(builder, fn_rec, node.left, env)
            rh = compile_expr(builder, fn_rec, node.right, env)
            return builder.add_node(fn_rec, 'combine_repeat', 'combine', 'any', lh, rh)
        if isinstance(node.op, ast.Mult) and is_sequence_expr(node.right):
            lh = compile_expr(builder, fn_rec, node.right, env)
            rh = compile_expr(builder, fn_rec, node.left, env)
            return builder.add_node(fn_rec, 'combine_repeat', 'combine', 'any', lh, rh)
        lh = compile_expr(builder, fn_rec, node.left, env)
        rh = compile_expr(builder, fn_rec, node.right, env)
        return apply_binop(builder, fn_rec, node.op, lh, rh)

    if isinstance(node, ast.BoolOp):
        vals = [compile_expr(builder, fn_rec, v, env) for v in node.values]
        op_name = 'logic_and' if isinstance(node.op, ast.And) else 'logic_or'
        acc = vals[0]
        for nxt in vals[1:]:
            acc = builder.add_node(fn_rec, op_name, 'compute', 'bool', acc, nxt)
        return acc

    if isinstance(node, ast.Compare):
        parts = []
        cur_left = compile_expr(builder, fn_rec, node.left, env)
        for op_c, comp_ast in zip(node.ops, node.comparators):
            cur_right = compile_expr(builder, fn_rec, comp_ast, env)
            if isinstance(op_c, (ast.Eq, ast.Is)):
                c_h = builder.add_node(fn_rec, 'cmp_eq', 'compute', 'bool', cur_left, cur_right)
            elif isinstance(op_c, (ast.NotEq, ast.IsNot)):
                c_h = builder.add_node(fn_rec, 'cmp_neq', 'compute', 'bool', cur_left, cur_right)
            elif isinstance(op_c, ast.Lt):
                c_h = builder.add_node(fn_rec, 'cmp_lt', 'compute', 'bool', cur_left, cur_right)
            elif isinstance(op_c, ast.LtE):
                c_h = builder.add_node(fn_rec, 'cmp_lte', 'compute', 'bool', cur_left, cur_right)
            elif isinstance(op_c, ast.Gt):
                c_h = builder.add_node(fn_rec, 'cmp_gt', 'compute', 'bool', cur_left, cur_right)
            elif isinstance(op_c, ast.GtE):
                c_h = builder.add_node(fn_rec, 'cmp_gte', 'compute', 'bool', cur_left, cur_right)
            elif isinstance(op_c, ast.In):
                c_h = builder.add_node(fn_rec, 'combine_contains', 'combine', 'bool', cur_right, cur_left)
            elif isinstance(op_c, ast.NotIn):
                in_h = builder.add_node(fn_rec, 'combine_contains', 'combine', 'bool', cur_right, cur_left)
                c_h = builder.add_node(fn_rec, 'logic_not', 'compute', 'bool', in_h)
            else:
                raise UnsupportedFeature('unsupported_cmp', type(op_c).__name__)
            parts.append(c_h)
            cur_left = cur_right
        acc = parts[0]
        for nxt in parts[1:]:
            acc = builder.add_node(fn_rec, 'logic_and', 'compute', 'bool', acc, nxt)
        return acc

    if isinstance(node, ast.IfExp):
        cond_h = compile_expr(builder, fn_rec, node.test, env)
        body_h = compile_expr(builder, fn_rec, node.body, env)
        else_h = compile_expr(builder, fn_rec, node.orelse, env)
        return builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, body_h, else_h)

    if isinstance(node, ast.Subscript):
        seq_h = compile_expr(builder, fn_rec, node.value, env)
        sl = node.slice
        if isinstance(sl, ast.Slice):
            if sl.step is not None:
                if sl.lower is None and sl.upper is None:
                    step_h = compile_expr(builder, fn_rec, sl.step, env)
                    return builder.add_node(fn_rec, 'select_step', 'select', 'any', seq_h, step_h)
                raise UnsupportedFeature('bounded_step_slice')
            low_h = compile_expr(builder, fn_rec, sl.lower, env) if sl.lower is not None else builder.const_or_lit(0)
            up_h = compile_expr(builder, fn_rec, sl.upper, env) if sl.upper is not None else None
            return builder.add_node(fn_rec, 'select_slice', 'select', 'any', seq_h, low_h, up_h)
        idx_h = compile_expr(builder, fn_rec, sl, env)
        return builder.add_node(fn_rec, 'select_at', 'select', 'any', seq_h, idx_h)

    if isinstance(node, ast.Lambda):
        if node.args.vararg or node.args.kwarg or node.args.defaults:
            raise UnsupportedFeature('variadic_lambda')
        p_names = [a.arg for a in node.args.args]
        captured = expr_uses_outer_locals(node.body, set(p_names), env)
        if captured:
            raise UnsupportedFeature('lambda_captures_outer_local', ','.join(captured))
        return make_lambda_helper(
            builder,
            p_names,
            env,
            lambda h_rec, h_env, _ph: compile_expr(builder, h_rec, node.body, h_env),
        )

    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        return compile_comprehension(builder, fn_rec, node, env)

    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == 'math':
            if node.attr == 'pi':
                return builder.const_or_lit(math.pi)
        raise UnsupportedFeature('object_attribute_access', node.attr)

    if isinstance(node, ast.Call):
        return compile_call(builder, fn_rec, node, env)

    raise UnsupportedFeature('unsupported_expr', type(node).__name__)


def compile_comprehension(builder: SopIrBuilder, fn_rec: dict, comp: ast.ListComp | ast.GeneratorExp, env: dict[str, str]) -> str:
    if len(comp.generators) != 1:
        raise UnsupportedFeature('multi_generator_comprehension')
    gen = comp.generators[0]
    seq_h = compile_expr(builder, fn_rec, gen.iter, env)

    if isinstance(gen.target, ast.Name):
        t_names = [gen.target.id]
    elif isinstance(gen.target, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in gen.target.elts):
        t_names = [e.id for e in gen.target.elts]
    else:
        raise UnsupportedFeature('complex_comp_target')

    # Check if comprehension captures any outer local variable: if <= 1 outer local `cap` is captured, zip/broadcast it or fold!
    all_sub = ast.Module(body=[ast.Expr(comp.elt), *[ast.Expr(f) for f in gen.ifs]], type_ignores=[])
    captured = expr_uses_outer_locals(all_sub, set(t_names), env)
    if captured:
        if len(captured) <= 2:
            # Compile via `iter_fold` carrying `(out_list, cap1[, cap2])` so zero closures are needed!
            empty_l = builder.const_or_lit([])
            cap_handles = [env[c] for c in captured]
            init_st = builder.add_node(
                fn_rec,
                'list_make',
                'combine',
                'list',
                empty_l,
                cap_handles[0],
                cap_handles[1] if len(cap_handles) > 1 else None,
            )

            def build_comp_fold(h_rec, h_env, p_handles):
                acc_p, item_p = p_handles[0], p_handles[1]
                cur_out = builder.add_node(h_rec, 'select_at', 'select', 'list', acc_p, builder.const_or_lit(0))
                for ci, cn in enumerate(captured):
                    h_env[cn] = builder.add_node(h_rec, 'select_at', 'select', 'any', acc_p, builder.const_or_lit(ci + 1))
                if len(t_names) == 1:
                    h_env[t_names[0]] = item_p
                else:
                    for li, ln in enumerate(t_names):
                        h_env[ln] = builder.add_node(h_rec, 'select_at', 'select', 'any', item_p, builder.const_or_lit(li))
                elt_h = compile_expr(builder, h_rec, comp.elt, h_env)
                appended = builder.add_node(h_rec, 'combine_append', 'combine', 'list', cur_out, elt_h)
                if gen.ifs:
                    conds = [compile_expr(builder, h_rec, f, h_env) for f in gen.ifs]
                    c_acc = conds[0]
                    for nxt in conds[1:]:
                        c_acc = builder.add_node(h_rec, 'logic_and', 'compute', 'bool', c_acc, nxt)
                    next_out = builder.add_node(h_rec, 'branch_if', 'branch', 'list', c_acc, appended, cur_out)
                else:
                    next_out = appended
                return builder.add_node(
                    h_rec,
                    'list_make',
                    'combine',
                    'list',
                    next_out,
                    h_env[captured[0]],
                    h_env[captured[1]] if len(captured) > 1 else None,
                )

            fold_fn = make_lambda_helper(builder, ['acc', 'item'], env, build_comp_fold)
            folded = builder.add_node(fn_rec, 'iter_fold', 'iterate', 'list', seq_h, fold_fn, init_st)
            return builder.add_node(fn_rec, 'select_at', 'select', 'list', folded, builder.const_or_lit(0))
        raise UnsupportedFeature('comp_captures_many_locals', str(len(captured)))

    cur_seq = seq_h
    if gen.ifs:
        def build_pred(h_rec, h_env, p_handles):
            if len(t_names) == 1:
                h_env[t_names[0]] = p_handles[0]
            else:
                for li, ln in enumerate(t_names):
                    h_env[ln] = builder.add_node(h_rec, 'select_at', 'select', 'any', p_handles[0], builder.const_or_lit(li))
            conds = [compile_expr(builder, h_rec, f, h_env) for f in gen.ifs]
            c_acc = conds[0]
            for nxt in conds[1:]:
                c_acc = builder.add_node(h_rec, 'logic_and', 'compute', 'bool', c_acc, nxt)
            return c_acc

        pred_fn = make_lambda_helper(builder, ['item'], env, build_pred)
        cur_seq = builder.add_node(fn_rec, 'filter_keep', 'filter', 'list', cur_seq, pred_fn)

    # Identity projection `[x for x in seq if ...]` needs no extra map!
    if len(t_names) == 1 and isinstance(comp.elt, ast.Name) and comp.elt.id == t_names[0]:
        return cur_seq

    def build_map(h_rec, h_env, p_handles):
        if len(t_names) == 1:
            h_env[t_names[0]] = p_handles[0]
        else:
            for li, ln in enumerate(t_names):
                h_env[ln] = builder.add_node(h_rec, 'select_at', 'select', 'any', p_handles[0], builder.const_or_lit(li))
        return compile_expr(builder, h_rec, comp.elt, h_env)

    map_fn = make_lambda_helper(builder, ['item'], env, build_map)
    return builder.add_node(fn_rec, 'transform_map', 'transform', 'list', cur_seq, map_fn)


def compile_call(builder: SopIrBuilder, fn_rec: dict, call: ast.Call, env: dict[str, str]) -> str:
    # 1. Method calls `obj.method(...)`
    if isinstance(call.func, ast.Attribute):
        if isinstance(call.func.value, ast.Name) and call.func.value.id == 'math':
            m = call.func.attr
            args_h = [compile_expr(builder, fn_rec, a, env) for a in call.args]
            math_1 = {
                'sqrt': 'math_sqrt', 'floor': 'math_floor', 'ceil': 'math_ceil', 'trunc': 'math_trunc',
                'sin': 'math_sin', 'cos': 'math_cos', 'tan': 'math_tan', 'asin': 'math_asin',
                'acos': 'math_acos', 'log': 'math_log', 'exp': 'math_exp', 'fabs': 'arith_abs',
            }
            if m in math_1 and len(args_h) == 1:
                return builder.add_node(fn_rec, math_1[m], 'compute', 'num', args_h[0])
            if m == 'gcd' and len(args_h) == 2:
                return builder.add_node(fn_rec, 'math_gcd', 'compute', 'int', args_h[0], args_h[1])
            if m == 'lcm' and len(args_h) == 2:
                return builder.add_node(fn_rec, 'math_lcm', 'compute', 'int', args_h[0], args_h[1])
            if m == 'atan2' and len(args_h) == 2:
                return builder.add_node(fn_rec, 'math_atan2', 'compute', 'num', args_h[0], args_h[1])
            if m == 'pow' and len(args_h) == 2:
                return builder.add_node(fn_rec, 'arith_pow', 'compute', 'num', args_h[0], args_h[1])
            raise UnsupportedFeature('math_method', m)

        if call.keywords:
            raise UnsupportedFeature('method_kwargs', call.func.attr)
        recv_h = compile_expr(builder, fn_rec, call.func.value, env)
        args_h = [compile_expr(builder, fn_rec, a, env) for a in call.args]
        m = call.func.attr
        if m == 'lower' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_lower', 'transform', 'str', recv_h)
        if m == 'upper' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_upper', 'transform', 'str', recv_h)
        if m == 'strip' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_trim', 'transform', 'str', recv_h)
        if m == 'split' and len(args_h) <= 1:
            return builder.add_node(fn_rec, 'str_split', 'transform', 'list', recv_h, args_h[0] if args_h else None)
        if m == 'join' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'str_join', 'transform', 'str', args_h[0], recv_h)
        if m == 'replace' and len(args_h) == 2:
            return builder.add_node(fn_rec, 'str_replace', 'transform', 'str', recv_h, args_h[0], args_h[1])
        if m == 'startswith' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'str_starts_with', 'compute', 'bool', recv_h, args_h[0])
        if m == 'endswith' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'str_ends_with', 'compute', 'bool', recv_h, args_h[0])
        if m == 'isdigit' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_is_digit', 'compute', 'bool', recv_h)
        if m == 'isalpha' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_is_alpha', 'compute', 'bool', recv_h)
        if m == 'isupper' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_is_upper', 'compute', 'bool', recv_h)
        if m == 'islower' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_is_lower', 'compute', 'bool', recv_h)
        if m == 'count' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'combine_count_val', 'combine', 'int', recv_h, args_h[0])
        if m in ('find', 'index') and len(args_h) == 1:
            return builder.add_node(fn_rec, 'combine_index_of', 'combine', 'int', recv_h, args_h[0])
        if m == 'get' and 1 <= len(args_h) <= 2:
            return builder.add_node(fn_rec, 'select_field', 'select', 'any', recv_h, args_h[0], args_h[1] if len(args_h) == 2 else None)
        if m == 'keys' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'record_keys', 'group', 'list', recv_h)
        if m == 'values' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'record_values', 'group', 'list', recv_h)
        if m == 'items' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'record_entries', 'group', 'list', recv_h)
        raise UnsupportedFeature('object_method', m)

    # 2. Named function / builtin calls
    if isinstance(call.func, ast.Name):
        fn_name = call.func.id

        # Project function / recursive call
        if fn_name in builder.fn_by_py_name or (fn_name in env and env[fn_name].startswith('fn.')):
            if call.keywords:
                raise UnsupportedFeature('user_fn_kwargs', fn_name)
            target_fn = builder.fn_by_py_name.get(fn_name) or env[fn_name]
            args_h = [compile_expr(builder, fn_rec, a, env) for a in call.args]
            if len(args_h) <= 2:
                return builder.add_node(
                    fn_rec,
                    'call',
                    'compute',
                    'any',
                    target_fn,
                    args_h[0] if len(args_h) >= 1 else None,
                    args_h[1] if len(args_h) >= 2 else None,
                )
            args_list = builder.add_node(
                fn_rec,
                'list_make',
                'combine',
                'list',
                args_h[0],
                args_h[1],
                args_h[2],
            )
            for ex in args_h[3:]:
                args_list = builder.add_node(fn_rec, 'combine_append', 'combine', 'list', args_list, ex)
            return builder.add_node(fn_rec, 'call_args', 'compute', 'any', target_fn, args_list)

        # `sorted(iterable, key=..., reverse=...)`
        if fn_name == 'sorted' and len(call.args) == 1:
            seq_h = compile_expr(builder, fn_rec, call.args[0], env)
            key_h = None
            rev = False
            for kw in call.keywords:
                if kw.arg == 'key':
                    key_h = compile_expr(builder, fn_rec, kw.value, env)
                elif kw.arg == 'reverse' and isinstance(kw.value, ast.Constant):
                    rev = bool(kw.value.value)
                else:
                    raise UnsupportedFeature('sorted_dynamic_kw')
            return builder.add_node(fn_rec, 'order_desc' if rev else 'order_asc', 'order', 'list', seq_h, key_h)

        if call.keywords:
            raise UnsupportedFeature('builtin_kwargs', fn_name)

        args_h = [compile_expr(builder, fn_rec, a, env) for a in call.args]

        if fn_name == 'len' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'select_len', 'select', 'int', args_h[0])
        if fn_name == 'sum' and 1 <= len(args_h) <= 2:
            return builder.add_node(fn_rec, 'agg_sum', 'aggregate', 'num', args_h[0], None, args_h[1] if len(args_h) == 2 else None)
        if fn_name == 'abs' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'arith_abs', 'compute', 'num', args_h[0])
        if fn_name == 'round' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'math_round', 'compute', 'int', args_h[0])
        if fn_name == 'min':
            if len(args_h) == 1:
                return builder.add_node(fn_rec, 'agg_min', 'aggregate', 'any', args_h[0])
            if len(args_h) == 2:
                return builder.add_node(fn_rec, 'math_min2', 'compute', 'num', args_h[0], args_h[1])
        if fn_name == 'max':
            if len(args_h) == 1:
                return builder.add_node(fn_rec, 'agg_max', 'aggregate', 'any', args_h[0])
            if len(args_h) == 2:
                return builder.add_node(fn_rec, 'math_max2', 'compute', 'num', args_h[0], args_h[1])
        if fn_name == 'int' and 1 <= len(args_h) <= 2:
            return builder.add_node(fn_rec, 'to_int', 'transform', 'int', args_h[0], args_h[1] if len(args_h) == 2 else None)
        if fn_name == 'float' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'to_num', 'transform', 'num', args_h[0])
        if fn_name == 'str' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'to_str', 'transform', 'str', args_h[0])
        if fn_name == 'bool' and len(args_h) == 1:
            neg = builder.add_node(fn_rec, 'logic_not', 'compute', 'bool', args_h[0])
            return builder.add_node(fn_rec, 'logic_not', 'compute', 'bool', neg)
        if fn_name in ('list', 'tuple') and len(args_h) == 1:
            if isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                return builder.add_node(fn_rec, 'str_chars', 'transform', 'list', args_h[0])
            return args_h[0]
        if fn_name == 'set' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'group_unique', 'group', 'list', args_h[0])
        if fn_name == 'reversed' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'list_reverse', 'transform', 'list', args_h[0])
        if fn_name == 'range' and 1 <= len(args_h) <= 3:
            return builder.add_node(
                fn_rec,
                'iter_range',
                'iterate',
                'list',
                args_h[0],
                args_h[1] if len(args_h) >= 2 else None,
                args_h[2] if len(args_h) >= 3 else None,
            )
        if fn_name == 'zip' and len(args_h) == 2:
            return builder.add_node(fn_rec, 'combine_zip', 'combine', 'list', args_h[0], args_h[1])
        if fn_name == 'map' and len(args_h) == 2:
            return builder.add_node(fn_rec, 'transform_map', 'transform', 'list', args_h[1], args_h[0])
        if fn_name == 'filter' and len(args_h) == 2:
            return builder.add_node(fn_rec, 'filter_keep', 'filter', 'list', args_h[1], args_h[0])
        if fn_name == 'all' and len(args_h) == 1:
            id_fn = make_lambda_helper(builder, ['x'], env, lambda _hr, _he, ph: ph[0])
            return builder.add_node(fn_rec, 'agg_every', 'aggregate', 'bool', args_h[0], id_fn)
        if fn_name == 'any' and len(args_h) == 1:
            id_fn = make_lambda_helper(builder, ['x'], env, lambda _hr, _he, ph: ph[0])
            return builder.add_node(fn_rec, 'agg_some', 'aggregate', 'bool', args_h[0], id_fn)
        if fn_name == 'ord' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'char_code', 'transform', 'int', args_h[0])
        if fn_name == 'chr' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'from_char_code', 'transform', 'str', args_h[0])
        if fn_name == 'pow' and len(args_h) == 2:
            return builder.add_node(fn_rec, 'arith_pow', 'compute', 'num', args_h[0], args_h[1])

        raise UnsupportedFeature('builtin_or_helper_call', fn_name)

    raise UnsupportedFeature('dynamic_callable')


def strip_prompt_five_grams(text: str) -> set[str]:
    t = re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()
    toks = t.split()
    return {' '.join(toks[i:i + 5]) for i in range(max(0, len(toks) - 4))}


def clean_apps_question(q: str, fn_name: str) -> str:
    """Extract clean first descriptive paragraph of an APPS introductory task (keeping under 360 chars for clean Reading)."""
    lines = [ln.strip() for ln in q.replace('\r\n', '\n').split('\n') if ln.strip()]
    kept = []
    total = 0
    for ln in lines:
        if ln.lower().startswith(('example', 'input:', 'output:', 'note:', 'constraints:', '###')):
            break
        kept.append(ln)
        total += len(ln)
        if total >= 260:
            break
    body = ' '.join(kept).strip()
    if not body:
        body = (lines[0] if lines else f'Implement {fn_name}.')[:260]
    return f'Write a JavaScript function `{fn_name}`: {body}'


def main():
    assert SPLIT_JSON_PATH.exists(), f'Missing split manifest at {SPLIT_JSON_PATH}'
    split_doc = json.loads(SPLIT_JSON_PATH.read_text())
    train_id_set = set(split_doc['trainIds'])
    dev_id_set = set(split_doc['devIds'])

    mbpp_compiled = []
    mbpp_unimplemented_counts: dict[str, int] = {}
    mbpp_unimplemented_tasks = []
    dev_five_grams: set[str] = set()

    # 1. Compile MBPP official train split (601..974 ONLY; 11..510 NEVER read!)
    with MBPP_PATH.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            m = re.search(r'"task_id"\s*:\s*(\d+)', line)
            tid = int(m.group(1)) if m else -1
            if tid < 601 or tid > 974:
                continue
            row = json.loads(line)
            split_name = 'jsminibrain-train' if tid in train_id_set else 'jsminibrain-dev'
            prompt_js = re.sub(r'\bWrite a python function\b', 'Write a JavaScript function', row['text'], flags=re.I).strip()
            if split_name == 'jsminibrain-dev':
                dev_five_grams |= strip_prompt_five_grams(prompt_js)

            entry_name, tests = extract_mbpp_tests(row)
            if not entry_name or not tests:
                cat = 'non_json_or_custom_object_tests'
                mbpp_unimplemented_counts[cat] = mbpp_unimplemented_counts.get(cat, 0) + 1
                mbpp_unimplemented_tasks.append({'task_id': tid, 'split': split_name, 'category': cat})
                continue

            try:
                sop_text = compile_python_to_sop(row['code'], entry_name)
                mbpp_compiled.append({
                    'dataset': 'mbpp',
                    'id': f'mbpp-{tid}',
                    'task_id': tid,
                    'split': split_name,
                    'license': 'CC-BY-4.0',
                    'entry_name': entry_name,
                    'prompt': prompt_js,
                    'sop': sop_text,
                    'tests': tests,
                })
            except UnsupportedFeature as uf:
                mbpp_unimplemented_counts[uf.category] = mbpp_unimplemented_counts.get(uf.category, 0) + 1
                mbpp_unimplemented_tasks.append({
                    'task_id': tid,
                    'split': split_name,
                    'category': uf.category,
                    'detail': uf.detail,
                })
            except Exception as ex:
                cat = 'python_syntax_or_eval_edge'
                mbpp_unimplemented_counts[cat] = mbpp_unimplemented_counts.get(cat, 0) + 1
                mbpp_unimplemented_tasks.append({'task_id': tid, 'split': split_name, 'category': cat, 'detail': str(ex)[:80]})

    # 2. Compile APPS Train Introductory Callable Slice (`external-data/apps-intro/apps-train-intro-fn.jsonl`, MIT)
    apps_compiled = []
    apps_checked = 0
    if APPS_PATH.exists():
        with APPS_PATH.open(encoding='utf-8') as f:
            for line in f:
                if len(apps_compiled) >= 140:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                apps_checked += 1
                fn_name = row.get('fn_name') or ''
                inputs = row.get('inputs') or []
                outputs = row.get('outputs') or []
                if not fn_name or not inputs or len(inputs) != len(outputs):
                    continue
                if not is_json_compatible_value(inputs) or not is_json_compatible_value(outputs):
                    continue
                tests = []
                valid_io = True
                for ti, (inp, outp) in enumerate(zip(inputs[:5], outputs[:5])):
                    if not isinstance(inp, list):
                        valid_io = False
                        break
                    # Unwrap APPS `[expected]` single-element output list wrapper if solution returns scalar
                    tests.append({
                        'id': f'ex.{ti + 1}',
                        'origin': 'dataset',
                        'inputs': normalize_py_val(inp),
                        'output': normalize_py_val(outp[0] if isinstance(outp, list) and len(outp) == 1 else outp),
                        'raw_apps_output': normalize_py_val(outp),
                    })
                if not valid_io or not tests:
                    continue

                prompt_js = clean_apps_question(row.get('question', ''), fn_name)
                p_grams = strip_prompt_five_grams(prompt_js)
                if p_grams & dev_five_grams:
                    continue

                # Assign deterministically BEFORE inspecting solutions: 80% `jsminibrain-train`, 20% `jsminibrain-dev`
                h_val = int(hashlib.sha256(f"apps-v1:{row['id']}".encode()).hexdigest()[:8], 16)
                split_name = 'jsminibrain-dev' if (h_val % 5 == 0) else 'jsminibrain-train'

                compiled_sop = None
                for sol_code in row.get('solutions') or []:
                    if not isinstance(sol_code, str) or len(sol_code) > 1600:
                        continue
                    try:
                        sop_cand = compile_python_to_sop(sol_code, fn_name)
                        # Node count cap (<= 30 nodes) so single-turn VSA episode fits cleanly within limit
                        if sop_cand.count(' js-ir.node ') <= 28:
                            compiled_sop = sop_cand
                            break
                    except Exception:
                        continue

                if compiled_sop is not None:
                    if split_name == 'jsminibrain-dev':
                        dev_five_grams |= p_grams
                    apps_compiled.append({
                        'dataset': 'apps-intro',
                        'id': f"apps-{row['id']}",
                        'apps_id': row['id'],
                        'split': split_name,
                        'license': 'MIT',
                        'entry_name': fn_name,
                        'prompt': prompt_js,
                        'sop': compiled_sop,
                        'tests': tests,
                    })

    # Post-filter APPS train against final `dev_five_grams` so train-vs-dev 5-gram overlap is strictly 0!
    apps_compiled = [
        r for r in apps_compiled
        if r['split'] == 'jsminibrain-dev' or not (strip_prompt_five_grams(r['prompt']) & dev_five_grams)
    ]

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        'mbppTotalTrainTasks': 374,
        'mbppCompiledCandidates': len(mbpp_compiled),
        'mbppFeatureNotImplementedTotal': sum(mbpp_unimplemented_counts.values()),
        'mbppFeatureNotImplementedByCategory': dict(
            sorted(mbpp_unimplemented_counts.items(), key=lambda kv: -kv[1])
        ),
        'appsIntroChecked': apps_checked,
        'appsIntroCompiledCandidates': len(apps_compiled),
    }
    OUT_JSON_PATH.write_text(
        json.dumps(
            {
                'summary': summary,
                'mbppCompiled': mbpp_compiled,
                'mbppFeatureNotImplemented': mbpp_unimplemented_tasks,
                'appsCompiled': apps_compiled,
            },
            indent=2,
            ensure_ascii=False,
        )
        + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
