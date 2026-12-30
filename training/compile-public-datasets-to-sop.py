#!/usr/bin/env python3
"""Offline Compiler v2: Public Datasets (MBPP Train 601..974 & APPS Train Intro 2,263) -> Canonical SOPLang `js-ir` Circuits.

Strictly offline build tool (`jsMiniBrain.md §4 & §7`):
  - Reads ONLY official MBPP train split (`task_id` 601..974, CC BY 4.0; sealed test 11..510 NEVER read!)
    using the pre-computed `training/data/mbpp-train-split.json` (`300` train / `74` dev).
  - Reads `external-data/apps-intro/apps-train-intro-fn.jsonl` (`codeparrot/apps` train split, MIT; `test.jsonl`
    NEVER downloaded or read), keeping the 23 v1 `apps-dev` holdout IDs frozen for apples-to-apples evaluation
    and scanning all 2,263 introductory callable rows for `jsminibrain-train` (`h_val % 5 != 0`) with 0 5-gram overlap.
  - Translates Python AST reference solutions into formal closed SOPLang `js-ir` circuits (`src/jsminibrain/schemas/js-ir/schema.sop`),
    supporting lexical closures, imperative `for`/`while` loops with arbitrary accumulator arity + `break`/`continue`/early `return`,
    local subscript/list/dict functional updates, `re`, `collections.Counter`/`defaultdict`, `heapq.{nlargest,nsmallest}`,
    `functools.reduce`, `operator`, `math`, multi-generator/dict/set comprehensions, bounded step slices, and decimal floats!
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

FROZEN_APPS_DEV_IDS = {
    2571, 2668, 2682, 2697, 2705, 2725, 2755, 2771, 2802, 2805, 2818, 2821,
    2823, 2859, 2873, 2874, 2893, 2899, 2920, 2925, 2945, 2954, 2958,
}

PRIM_CONSTS = {
    ('int', 0): ('const.0', '0', 'int'),
    ('int', 1): ('const.1', '1', 'int'),
    ('int', 2): ('const.2', '2', 'int'),
    ('int', 3): ('const.3', '3', 'int'),
    ('int', -1): ('const.neg1', '-1', 'int'),
    ('int', 10): ('const.10', '10', 'int'),
    ('int', 100): ('const.100', '100', 'int'),
    ('num', 0.5): ('const.half', '0.5', 'num'),
    ('bool', True): ('const.true', 'true', 'bool'),
    ('bool', False): ('const.false', 'false', 'bool'),
    ('null', None): ('const.null', 'null', 'null'),
    ('str', ''): ('const.empty_str', 'empty_str', 'str'),
    ('str', ' '): ('const.space_str', 'space_str', 'str'),
    ('str', ','): ('const.comma_str', 'comma_str', 'str'),
    ('str', '.'): ('const.dot_str', 'dot_str', 'str'),
    ('str', '-'): ('const.dash_str', 'dash_str', 'str'),
    ('str', '_'): ('const.under_str', 'under_str', 'str'),
    ('str', '\n'): ('const.newline_str', 'newline_str', 'str'),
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
        return abs(v) <= 9007199254740991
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
        for t_line in all_asserts:
            t_tree = ast.parse(t_line.strip())
            if not t_tree.body or not isinstance(t_tree.body[0], ast.Assert):
                continue
            test_expr = t_tree.body[0].test

            call_node = None
            exp_node = None
            # Form 1: `assert fn(a, b) == expected` (or `set(fn(...)) == ...`)
            if isinstance(test_expr, ast.Compare) and len(test_expr.ops) == 1 and isinstance(test_expr.ops[0], ast.Eq):
                left = test_expr.left
                if isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and not left.keywords:
                    if left.func.id in ('set', 'list', 'tuple') and len(left.args) == 1 and isinstance(left.args[0], ast.Call):
                        inner = left.args[0]
                        if isinstance(inner.func, ast.Name) and not inner.keywords:
                            call_node = inner
                    else:
                        call_node = left
                    exp_node = test_expr.comparators[0]
            # Form 2: `assert math.isclose(fn(a, b), expected, ...)`
            elif (
                isinstance(test_expr, ast.Call)
                and isinstance(test_expr.func, ast.Attribute)
                and test_expr.func.attr == 'isclose'
                and len(test_expr.args) >= 2
                and isinstance(test_expr.args[0], ast.Call)
                and isinstance(test_expr.args[0].func, ast.Name)
                and not test_expr.args[0].keywords
            ):
                call_node = test_expr.args[0]
                exp_node = test_expr.args[1]

            if call_node is None or exp_node is None:
                continue

            fname = call_node.func.id
            if entry_name is None:
                entry_name = fname
            elif fname != entry_name:
                continue

            arg_vals = [eval(compile(ast.Expression(a), '<arg>', 'eval'), ns) for a in call_node.args]
            actual_out = ns[fname](*[eval(compile(ast.Expression(a), '<arg2>', 'eval'), ns) for a in call_node.args])
            exp_out = eval(compile(ast.Expression(exp_node), '<exp>', 'eval'), ns)

            # Verify test assertion itself holds on reference solution
            if isinstance(exp_out, set) and isinstance(actual_out, (list, tuple)):
                if set(actual_out) != exp_out:
                    continue
            elif actual_out != exp_out and not (
                isinstance(actual_out, (int, float))
                and isinstance(exp_out, (int, float))
                and math.isclose(float(actual_out), float(exp_out), rel_tol=1e-4, abs_tol=1e-4)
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
    """Translates a Python module AST into a formal closed SOPLang `js-ir` circuit."""

    def __init__(self, entry_name: str):
        self.entry_name = entry_name
        self.fn_seq = 0
        self.var_seq = 0
        self.lit_seq = 0
        self.node_seq = 0
        self.used_consts: dict[str, tuple[str, str]] = {}
        self.literals: list[tuple[str, str, str, str]] = []
        self.lit_dedup: dict[tuple[str, str, str], str] = {}
        self.functions: list[dict] = []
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
            if abs(val) > 1_000_000_000_000:
                raise UnsupportedFeature('large_constant_overflow', str(val))
            key = ('int', val)
        elif isinstance(val, float):
            if not math.isfinite(val):
                raise UnsupportedFeature('non_finite_float_constant', str(val))
            if math.isclose(val, math.pi, rel_tol=1e-12):
                self.used_consts['const.pi'] = ('pi', 'num')
                return 'const.pi'
            key = ('num', val)
        elif isinstance(val, str):
            if len(val) > 32:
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
            lkey = ('num', 'json', json.dumps(val))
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

    def pack_tuple(self, fn_rec: dict, handles: list[str]) -> str:
        if len(handles) == 0:
            return self.const_or_lit([])
        if len(handles) <= 3:
            return self.add_node(
                fn_rec,
                'list_make',
                'combine',
                'list',
                handles[0],
                handles[1] if len(handles) > 1 else None,
                handles[2] if len(handles) > 2 else None,
            )
        acc = self.add_node(fn_rec, 'list_make', 'combine', 'list', handles[0], handles[1], handles[2])
        for ex in handles[3:]:
            acc = self.add_node(fn_rec, 'combine_append', 'combine', 'list', acc, ex)
        return acc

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


ALLOWED_STDLIB_IMPORTS = {
    'math', 'sys', 'operator', 're', 'collections', 'heapq', 'functools', 'string',
}


def compile_python_to_sop(code: str, entry_name: str, expected_arity: int | None = None) -> str:
    tree = ast.parse(code.replace('\r\n', '\n'))
    fn_defs: list[ast.FunctionDef] = []
    global_consts: dict[str, object] = {}

    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in stmt.names] if isinstance(stmt, ast.Import) else [stmt.module or '']
            for m in mods:
                base = m.split('.')[0]
                if base in ('itertools',):
                    raise UnsupportedFeature('python_itertools_module', m)
                if base == 'bisect':
                    raise UnsupportedFeature('python_bisect_module', m)
                if base not in ALLOWED_STDLIB_IMPORTS:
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

    fn_recs_by_name: dict[str, dict] = {}
    for idx, f_ast in enumerate(ordered_defs):
        if f_ast.args.vararg or f_ast.args.kwarg:
            raise UnsupportedFeature('variadic_params', f_ast.name)
        if f_ast.args.defaults and idx != 0:
            raise UnsupportedFeature('helper_default_params', f_ast.name)
        rec = builder.new_fn('entry' if idx == 0 else 'helper', f_ast.name)
        builder.fn_by_py_name[f_ast.name] = rec['id']
        fn_recs_by_name[f_ast.name] = rec

    for idx, f_ast in enumerate(ordered_defs):
        rec = fn_recs_by_name[f_ast.name]
        env: dict[str, str] = {}
        for k, v in global_consts.items():
            env[k] = builder.const_or_lit(v)

        all_args = list(f_ast.args.args)
        defaults = list(f_ast.args.defaults)
        if idx == 0 and defaults and expected_arity is not None and expected_arity < len(all_args):
            n_non_def = len(all_args) - len(defaults)
            if expected_arity < n_non_def:
                raise UnsupportedFeature('default_params_under_arity')
            active_args = all_args[:expected_arity]
            bound_defaults = all_args[expected_arity:]
            for arg in active_args:
                clean_p = re.sub(r'[^A-Za-z0-9_]', '_', arg.arg) or 'p'
                env[arg.arg] = builder.add_param(rec, clean_p)
            for b_arg in bound_defaults:
                def_idx = all_args.index(b_arg) - n_non_def
                def_node = defaults[def_idx]
                env[b_arg.arg] = compile_expr(builder, rec, def_node, env)
        else:
            if defaults and (expected_arity is None or expected_arity != len(all_args)):
                raise UnsupportedFeature('default_or_variadic_params', f_ast.name)
            for arg in all_args:
                clean_p = re.sub(r'[^A-Za-z0-9_]', '_', arg.arg) or 'p'
                env[arg.arg] = builder.add_param(rec, clean_p)

        ret_h = compile_stmt_list(builder, rec, f_ast.body, env, loop_ctrl=None)
        if ret_h is None:
            ret_h = builder.const_or_lit(None)
        rec['ret_val'] = ret_h

    return builder.to_sop()


def make_lambda_helper(
    builder: SopIrBuilder,
    enclosing_fn_rec: dict,
    param_names: list[str],
    outer_env: dict[str, str],
    build_body_fn,
) -> str:
    """Create a helper `@fn.K`; when enclosed in entry `fn.1`, outer bindings are directly in lexical closure scope!"""
    helper_rec = builder.new_fn('helper', f'lambda_{builder.fn_seq + 1}')
    local_env: dict[str, str] = {}
    is_entry_enclosing = enclosing_fn_rec['id'] == 'fn.1'
    for k, h in outer_env.items():
        if is_entry_enclosing or h.startswith(('const.', 'lit.', 'fn.')):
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


def scan_loop_control(stmts: list[ast.stmt]) -> tuple[bool, bool, bool]:
    """Return `(has_break, has_continue, has_return)` for the immediate loop body."""
    has_brk = False
    has_cnt = False
    has_ret = False

    def visit_list(slist):
        nonlocal has_brk, has_cnt, has_ret
        for s in slist:
            if isinstance(s, ast.Break):
                has_brk = True
            elif isinstance(s, ast.Continue):
                has_cnt = True
            elif isinstance(s, ast.Return):
                has_ret = True
            elif isinstance(s, ast.If):
                visit_list(s.body)
                visit_list(s.orelse)
            elif isinstance(s, (ast.For, ast.While)):
                for sub in ast.walk(s):
                    if isinstance(sub, ast.Return):
                        has_ret = True

    visit_list(stmts)
    return has_brk, has_cnt, has_ret


def compile_stmt_list(
    builder: SopIrBuilder,
    fn_rec: dict,
    stmts: list[ast.stmt],
    env: dict[str, str],
    loop_ctrl: dict | None = None,
) -> str | None:
    if not stmts:
        return None

    def guard_active(ctrl: dict | None) -> str | None:
        if ctrl is None:
            return None
        stopped = builder.add_node(fn_rec, 'logic_or', 'compute', 'bool', ctrl['brk'], ctrl['cnt'])
        stopped = builder.add_node(fn_rec, 'logic_or', 'compute', 'bool', stopped, ctrl['ret_flag'])
        return builder.add_node(fn_rec, 'logic_not', 'compute', 'bool', stopped)

    def set_var(name: str, val_h: str):
        act = guard_active(loop_ctrl)
        if act is None or name not in env:
            env[name] = val_h
        else:
            env[name] = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', act, val_h, env[name])

    for idx, st in enumerate(stmts):
        rest = stmts[idx + 1:]

        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            continue
        if isinstance(st, ast.Pass):
            continue

        if isinstance(st, ast.FunctionDef):
            if st.args.vararg or st.args.kwarg or st.args.defaults:
                raise UnsupportedFeature('default_or_variadic_params', st.name)
            p_names = [a.arg for a in st.args.args]
            if fn_rec['id'] != 'fn.1':
                captured = expr_uses_outer_locals(st, set(p_names) | {st.name}, env)
                if captured:
                    raise UnsupportedFeature('deep_nested_closure', ','.join(captured))
            sub_rec = builder.new_fn('helper', st.name)
            env[st.name] = sub_rec['id']
            builder.fn_by_py_name[st.name] = sub_rec['id']
            sub_env = {
                k: h for k, h in env.items()
                if fn_rec['id'] == 'fn.1' or h.startswith(('const.', 'lit.', 'fn.'))
            }
            for pn in p_names:
                sub_env[pn] = builder.add_param(sub_rec, pn)
            r_h = compile_stmt_list(builder, sub_rec, st.body, sub_env, loop_ctrl=None)
            sub_rec['ret_val'] = r_h or builder.const_or_lit(None)
            continue

        if isinstance(st, ast.Return):
            val_h = compile_expr(builder, fn_rec, st.value, env) if st.value is not None else builder.const_or_lit(None)
            if loop_ctrl is None:
                return val_h
            act = guard_active(loop_ctrl)
            t_h = builder.const_or_lit(True)
            loop_ctrl['ret_flag'] = builder.add_node(fn_rec, 'branch_if', 'branch', 'bool', act, t_h, loop_ctrl['ret_flag'])
            loop_ctrl['ret_val'] = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', act, val_h, loop_ctrl['ret_val'])
            continue

        if isinstance(st, ast.Break):
            if loop_ctrl is None:
                raise UnsupportedFeature('break_outside_loop')
            act = guard_active(loop_ctrl)
            t_h = builder.const_or_lit(True)
            loop_ctrl['brk'] = builder.add_node(fn_rec, 'branch_if', 'branch', 'bool', act, t_h, loop_ctrl['brk'])
            continue

        if isinstance(st, ast.Continue):
            if loop_ctrl is None:
                raise UnsupportedFeature('continue_outside_loop')
            act = guard_active(loop_ctrl)
            t_h = builder.const_or_lit(True)
            loop_ctrl['cnt'] = builder.add_node(fn_rec, 'branch_if', 'branch', 'bool', act, t_h, loop_ctrl['cnt'])
            continue

        if isinstance(st, ast.Assign):
            val_h = compile_expr(builder, fn_rec, st.value, env)
            for tgt in st.targets:
                assign_target(builder, fn_rec, tgt, val_h, env, set_var)
            continue

        if isinstance(st, ast.AugAssign):
            rhs_h = compile_expr(builder, fn_rec, st.value, env)
            if isinstance(st.target, ast.Name) and st.target.id in env:
                new_h = apply_binop(builder, fn_rec, st.op, env[st.target.id], rhs_h, st.target, st.value)
                set_var(st.target.id, new_h)
                continue
            if isinstance(st.target, ast.Subscript) and isinstance(st.target.value, ast.Name) and st.target.value.id in env:
                obj_name = st.target.value.id
                cur_obj = env[obj_name]
                key_h = compile_expr(builder, fn_rec, st.target.slice, env)
                is_l = builder.add_node(fn_rec, 'type_is_list', 'compute', 'bool', cur_obj)
                old_l = builder.add_node(fn_rec, 'select_at', 'select', 'any', cur_obj, key_h, builder.const_or_lit(0))
                old_r = builder.add_node(fn_rec, 'select_field', 'select', 'any', cur_obj, key_h, builder.const_or_lit(0))
                old_v = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', is_l, old_l, old_r)
                next_v = apply_binop(builder, fn_rec, st.op, old_v, rhs_h)
                is_l2 = builder.add_node(fn_rec, 'type_is_list', 'compute', 'bool', cur_obj)
                set_l = builder.add_node(fn_rec, 'list_set', 'transform', 'list', cur_obj, key_h, next_v)
                set_r = builder.add_node(fn_rec, 'record_set', 'group', 'record', cur_obj, key_h, next_v)
                set_var(obj_name, builder.add_node(fn_rec, 'branch_if', 'branch', 'any', is_l2, set_l, set_r))
                continue
            raise UnsupportedFeature('in_place_augassign_target')

        if isinstance(st, ast.If):
            cond_h = compile_expr(builder, fn_rec, st.test, env)
            env_then = dict(env)
            env_else = dict(env)

            if loop_ctrl is None and block_always_returns(st.body):
                then_ret = compile_stmt_list(builder, fn_rec, st.body, env_then, None)
                else_stmts = list(st.orelse) + list(rest)
                else_ret = compile_stmt_list(builder, fn_rec, else_stmts, env_else, None)
                if else_ret is None:
                    else_ret = builder.const_or_lit(None)
                return builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, then_ret, else_ret)

            if loop_ctrl is None and st.orelse and block_always_returns(st.orelse):
                else_ret = compile_stmt_list(builder, fn_rec, st.orelse, env_else, None)
                then_stmts = list(st.body) + list(rest)
                then_ret = compile_stmt_list(builder, fn_rec, then_stmts, env_then, None)
                if then_ret is None:
                    then_ret = builder.const_or_lit(None)
                return builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, then_ret, else_ret)

            ctrl_then = dict(loop_ctrl) if loop_ctrl is not None else None
            ctrl_else = dict(loop_ctrl) if loop_ctrl is not None else None
            ret_then = compile_stmt_list(builder, fn_rec, st.body, env_then, ctrl_then)
            ret_else = compile_stmt_list(builder, fn_rec, st.orelse, env_else, ctrl_else) if st.orelse else None

            if loop_ctrl is None:
                if ret_then is not None and ret_else is not None and not rest:
                    return builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, ret_then, ret_else)
                if ret_then is not None or ret_else is not None:
                    raise UnsupportedFeature('partial_branch_return_with_continuation')

            all_keys = set(env_then.keys()) | set(env_else.keys())
            for k in sorted(all_keys):
                if k in env_then and k in env_else:
                    if env_then[k] != env_else[k]:
                        env[k] = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, env_then[k], env_else[k])
                elif k in env_then and k not in env:
                    env[k] = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, env_then[k], builder.const_or_lit(None))
                elif k in env_else and k not in env:
                    env[k] = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, builder.const_or_lit(None), env_else[k])

            if loop_ctrl is not None:
                for ck in ('brk', 'cnt', 'ret_flag', 'ret_val'):
                    if ctrl_then[ck] != ctrl_else[ck]:
                        loop_ctrl[ck] = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', cond_h, ctrl_then[ck], ctrl_else[ck])
            continue

        if isinstance(st, ast.For):
            # Compact high-level idiom: `for x in seq: if cond(x): return True/False/x` followed by `return False/True/default`!
            if (
                loop_ctrl is None
                and not st.orelse
                and isinstance(st.target, ast.Name)
                and len(st.body) == 1
                and isinstance(st.body[0], ast.If)
                and not st.body[0].orelse
                and len(st.body[0].body) == 1
                and isinstance(st.body[0].body[0], ast.Return)
                and len(rest) == 1
                and isinstance(rest[0], ast.Return)
            ):
                lv = st.target.id
                ret_in = st.body[0].body[0].value
                ret_after = rest[0].value
                test_in = st.body[0].test
                if (
                    isinstance(ret_in, ast.Constant)
                    and isinstance(ret_after, ast.Constant)
                    and isinstance(ret_in.value, bool)
                    and isinstance(ret_after.value, bool)
                    and ret_in.value != ret_after.value
                ):
                    seq_h = compile_expr(builder, fn_rec, st.iter, env)
                    if ret_in.value is True:
                        pred_fn = make_lambda_helper(
                            builder, fn_rec, [lv], env,
                            lambda h_rec, h_env, _ph: compile_expr(builder, h_rec, test_in, h_env),
                        )
                        return builder.add_node(fn_rec, 'agg_some', 'aggregate', 'bool', seq_h, pred_fn)
                    else:
                        pred_fn = make_lambda_helper(
                            builder, fn_rec, [lv], env,
                            lambda h_rec, h_env, _ph: builder.add_node(
                                h_rec, 'logic_not', 'compute', 'bool', compile_expr(builder, h_rec, test_in, h_env)
                            ),
                        )
                        return builder.add_node(fn_rec, 'agg_every', 'aggregate', 'bool', seq_h, pred_fn)
                if isinstance(ret_in, ast.Name) and ret_in.id == lv and ret_after is not None:
                    seq_h = compile_expr(builder, fn_rec, st.iter, env)
                    fb_h = compile_expr(builder, fn_rec, ret_after, env)
                    pred_fn = make_lambda_helper(
                        builder, fn_rec, [lv], env,
                        lambda h_rec, h_env, _ph: compile_expr(builder, h_rec, test_in, h_env),
                    )
                    return builder.add_node(fn_rec, 'agg_find', 'aggregate', 'any', seq_h, pred_fn, fb_h)

            early_ret = compile_for_loop(builder, fn_rec, st, env, loop_ctrl)
            if early_ret is not None and loop_ctrl is None:
                rest_env = dict(env)
                rest_ret = compile_stmt_list(builder, fn_rec, rest, rest_env, None)
                if rest_ret is None:
                    rest_ret = builder.const_or_lit(None)
                return builder.add_node(fn_rec, 'branch_if', 'branch', 'any', early_ret[0], early_ret[1], rest_ret)
            continue

        if isinstance(st, ast.While):
            early_ret = compile_while_loop(builder, fn_rec, st, env, loop_ctrl)
            if early_ret is not None and loop_ctrl is None:
                rest_env = dict(env)
                rest_ret = compile_stmt_list(builder, fn_rec, rest, rest_env, None)
                if rest_ret is None:
                    rest_ret = builder.const_or_lit(None)
                return builder.add_node(fn_rec, 'branch_if', 'branch', 'any', early_ret[0], early_ret[1], rest_ret)
            continue

        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Attribute):
            recv = st.value.func.value
            mname = st.value.func.attr
            if isinstance(recv, ast.Name) and recv.id in env:
                if mname == 'append' and len(st.value.args) == 1 and not st.value.keywords:
                    item_h = compile_expr(builder, fn_rec, st.value.args[0], env)
                    set_var(recv.id, builder.add_node(fn_rec, 'combine_append', 'combine', 'list', env[recv.id], item_h))
                    continue
                if mname == 'extend' and len(st.value.args) == 1 and not st.value.keywords:
                    other_h = compile_expr(builder, fn_rec, st.value.args[0], env)
                    set_var(recv.id, builder.add_node(fn_rec, 'combine_concat', 'combine', 'list', env[recv.id], other_h))
                    continue
                if mname == 'pop' and len(st.value.args) == 0 and not st.value.keywords:
                    set_var(
                        recv.id,
                        builder.add_node(
                            fn_rec,
                            'select_slice',
                            'select',
                            'list',
                            env[recv.id],
                            builder.const_or_lit(0),
                            builder.const_or_lit(-1),
                        ),
                    )
                    continue
                if mname == 'sort' and not st.value.args:
                    rev = False
                    key_h = None
                    for kw in st.value.keywords:
                        if kw.arg == 'reverse' and isinstance(kw.value, ast.Constant):
                            rev = bool(kw.value.value)
                        elif kw.arg == 'key':
                            key_h = compile_expr(builder, fn_rec, kw.value, env)
                        else:
                            raise UnsupportedFeature('complex_list_sort_kw')
                    set_var(
                        recv.id,
                        builder.add_node(fn_rec, 'order_desc' if rev else 'order_asc', 'order', 'list', env[recv.id], key_h),
                    )
                    continue
                if mname == 'reverse' and not st.value.args and not st.value.keywords:
                    set_var(recv.id, builder.add_node(fn_rec, 'list_reverse', 'transform', 'list', env[recv.id]))
                    continue

        raise UnsupportedFeature('imperative_stmt', type(st).__name__)

    return None


def assign_target(builder: SopIrBuilder, fn_rec: dict, tgt: ast.AST, val_h: str, env: dict[str, str], set_var):
    if isinstance(tgt, ast.Name):
        set_var(tgt.id, val_h)
        return
    if isinstance(tgt, (ast.Tuple, ast.List)):
        for ti, elt in enumerate(tgt.elts):
            part_h = builder.add_node(fn_rec, 'select_at', 'select', 'any', val_h, builder.const_or_lit(ti))
            assign_target(builder, fn_rec, elt, part_h, env, set_var)
        return
    if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in env:
        obj_name = tgt.value.id
        cur_obj = env[obj_name]
        key_h = compile_expr(builder, fn_rec, tgt.slice, env)
        is_l = builder.add_node(fn_rec, 'type_is_list', 'compute', 'bool', cur_obj)
        set_l = builder.add_node(fn_rec, 'list_set', 'transform', 'list', cur_obj, key_h, val_h)
        set_r = builder.add_node(fn_rec, 'record_set', 'group', 'record', cur_obj, key_h, val_h)
        set_var(obj_name, builder.add_node(fn_rec, 'branch_if', 'branch', 'any', is_l, set_l, set_r))
        return
    raise UnsupportedFeature('in_place_mutation_assign', type(tgt).__name__)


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
                for n in ast.walk(t):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id not in mods:
                        mods.append(n.id)
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id not in mods:
                    mods.append(t.value.id)
        elif isinstance(sub, ast.AugAssign):
            if isinstance(sub.target, ast.Name) and sub.target.id not in mods:
                mods.append(sub.target.id)
            elif isinstance(sub.target, ast.Subscript) and isinstance(sub.target.value, ast.Name) and sub.target.value.id not in mods:
                mods.append(sub.target.value.id)
        elif isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Call) and isinstance(sub.value.func, ast.Attribute):
            if isinstance(sub.value.func.value, ast.Name) and sub.value.func.attr in ('append', 'extend', 'pop', 'sort', 'reverse'):
                nm = sub.value.func.value.id
                if nm not in mods:
                    mods.append(nm)
    return mods


def compile_for_loop(builder: SopIrBuilder, fn_rec: dict, st: ast.For, env: dict[str, str], outer_ctrl: dict | None):
    seq_h = compile_expr(builder, fn_rec, st.iter, env)
    loop_vars: list[str] = []
    if isinstance(st.target, ast.Name):
        loop_vars = [st.target.id]
    elif isinstance(st.target, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in st.target.elts):
        loop_vars = [e.id for e in st.target.elts]
    else:
        raise UnsupportedFeature('complex_for_target')

    all_mod_candidates = find_modified_vars(st.body)
    for v in all_mod_candidates:
        if v not in env and v not in loop_vars:
            env[v] = builder.const_or_lit(None)

    mod_vars = [v for v in all_mod_candidates if v in env and v not in loop_vars]
    has_brk, has_cnt, has_ret = scan_loop_control(st.body)
    needs_ctrl = has_brk or has_cnt or has_ret or bool(st.orelse)

    if not needs_ctrl and not mod_vars:
        return None
    if len(mod_vars) > 7:
        raise UnsupportedFeature('for_loop_state_arity', str(len(mod_vars)))

    # When nested inside a helper (`fn_rec['id'] != 'fn.1'`), pack any read-only outer locals too
    extra_captured = []
    if fn_rec['id'] != 'fn.1':
        extra_captured = [
            u for u in expr_uses_outer_locals(ast.Module(body=st.body, type_ignores=[]), set(loop_vars) | set(mod_vars), env)
            if u not in mod_vars
        ]
    state_vars = list(mod_vars) + extra_captured

    init_handles = []
    if needs_ctrl:
        init_handles.extend([builder.const_or_lit(False), builder.const_or_lit(False), builder.const_or_lit(None)])
    init_handles.extend(env[sv] for sv in state_vars)
    init_state = init_handles[0] if len(init_handles) == 1 else builder.pack_tuple(fn_rec, init_handles)
    off = 3 if needs_ctrl else 0

    def build_step(h_rec, h_env, p_handles):
        acc_p, item_p = p_handles[0], p_handles[1]
        sub_ctrl = None
        if needs_ctrl:
            sub_ctrl = {
                'brk': builder.add_node(h_rec, 'select_at', 'select', 'bool', acc_p, builder.const_or_lit(0)),
                'cnt': builder.const_or_lit(False),
                'ret_flag': builder.add_node(h_rec, 'select_at', 'select', 'bool', acc_p, builder.const_or_lit(1)),
                'ret_val': builder.add_node(h_rec, 'select_at', 'select', 'any', acc_p, builder.const_or_lit(2)),
            }
        if not needs_ctrl and len(state_vars) == 1:
            h_env[state_vars[0]] = acc_p
        else:
            for idx_s, sv in enumerate(state_vars):
                h_env[sv] = builder.add_node(h_rec, 'select_at', 'select', 'any', acc_p, builder.const_or_lit(off + idx_s))

        if len(loop_vars) == 1:
            h_env[loop_vars[0]] = item_p
        else:
            for idx_l, lv in enumerate(loop_vars):
                h_env[lv] = builder.add_node(h_rec, 'select_at', 'select', 'any', item_p, builder.const_or_lit(idx_l))

        compile_stmt_list(builder, h_rec, st.body, h_env, sub_ctrl)
        out_handles = []
        if needs_ctrl:
            out_handles.extend([sub_ctrl['brk'], sub_ctrl['ret_flag'], sub_ctrl['ret_val']])
        out_handles.extend(h_env[sv] for sv in state_vars)
        next_st = out_handles[0] if len(out_handles) == 1 else builder.pack_tuple(h_rec, out_handles)
        if not needs_ctrl:
            return next_st
        prev_stopped = builder.add_node(
            h_rec,
            'logic_or',
            'compute',
            'bool',
            builder.add_node(h_rec, 'select_at', 'select', 'bool', acc_p, builder.const_or_lit(0)),
            builder.add_node(h_rec, 'select_at', 'select', 'bool', acc_p, builder.const_or_lit(1)),
        )
        return builder.add_node(h_rec, 'branch_if', 'branch', 'any', prev_stopped, acc_p, next_st)

    step_fn_id = make_lambda_helper(builder, fn_rec, ['acc', 'item'], env, build_step)
    folded = builder.add_node(fn_rec, 'iter_fold', 'iterate', 'any', seq_h, step_fn_id, init_state)
    if not needs_ctrl and len(state_vars) == 1:
        env[state_vars[0]] = folded
    else:
        for idx_s, sv in enumerate(mod_vars):
            env[sv] = builder.add_node(fn_rec, 'select_at', 'select', 'any', folded, builder.const_or_lit(off + idx_s))

    if st.orelse:
        brk_after = builder.add_node(fn_rec, 'select_at', 'select', 'bool', folded, builder.const_or_lit(0))
        ret_after = builder.add_node(fn_rec, 'select_at', 'select', 'bool', folded, builder.const_or_lit(1))
        no_brk = builder.add_node(
            fn_rec, 'logic_not', 'compute', 'bool', builder.add_node(fn_rec, 'logic_or', 'compute', 'bool', brk_after, ret_after)
        )
        else_env = dict(env)
        else_ret = compile_stmt_list(builder, fn_rec, st.orelse, else_env, outer_ctrl)
        for k in set(env.keys()) & set(else_env.keys()):
            if env[k] != else_env[k]:
                env[k] = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', no_brk, else_env[k], env[k])
        if else_ret is not None and outer_ctrl is None:
            rf = builder.add_node(fn_rec, 'logic_or', 'compute', 'bool', ret_after, no_brk)
            rv = builder.add_node(
                fn_rec,
                'branch_if',
                'branch',
                'any',
                ret_after,
                builder.add_node(fn_rec, 'select_at', 'select', 'any', folded, builder.const_or_lit(2)),
                else_ret,
            )
            return (rf, rv)

    if needs_ctrl and has_ret:
        rf = builder.add_node(fn_rec, 'select_at', 'select', 'bool', folded, builder.const_or_lit(1))
        rv = builder.add_node(fn_rec, 'select_at', 'select', 'any', folded, builder.const_or_lit(2))
        if outer_ctrl is not None:
            outer_ctrl['ret_flag'] = builder.add_node(fn_rec, 'logic_or', 'compute', 'bool', outer_ctrl['ret_flag'], rf)
            outer_ctrl['ret_val'] = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', rf, rv, outer_ctrl['ret_val'])
            return None
        return (rf, rv)
    return None


def compile_while_loop(builder: SopIrBuilder, fn_rec: dict, st: ast.While, env: dict[str, str], outer_ctrl: dict | None):
    if st.orelse:
        raise UnsupportedFeature('while_loop_orelse')
    all_mod_candidates = find_modified_vars(st.body)
    for v in all_mod_candidates:
        if v not in env:
            env[v] = builder.const_or_lit(None)
    mod_vars = [v for v in all_mod_candidates if v in env]
    has_brk, has_cnt, has_ret = scan_loop_control(st.body)
    needs_ctrl = has_brk or has_cnt or has_ret

    extra_captured = []
    if fn_rec['id'] != 'fn.1':
        extra_captured = [
            u for u in expr_uses_outer_locals(ast.Module(body=[ast.Expr(st.test), *st.body], type_ignores=[]), set(mod_vars), env)
            if u not in mod_vars
        ]
    state_vars = list(mod_vars) + extra_captured
    if (not needs_ctrl and not state_vars) or len(state_vars) > 7:
        raise UnsupportedFeature('while_loop_state_arity', str(len(state_vars)))

    init_handles = []
    if needs_ctrl:
        init_handles.extend([builder.const_or_lit(False), builder.const_or_lit(False), builder.const_or_lit(None)])
    init_handles.extend(env[sv] for sv in state_vars)
    init_state = init_handles[0] if len(init_handles) == 1 else builder.pack_tuple(fn_rec, init_handles)
    off = 3 if needs_ctrl else 0

    def unpack_state(h_rec, h_env, st_p):
        if not needs_ctrl and len(state_vars) == 1:
            h_env[state_vars[0]] = st_p
        else:
            for i_s, sv in enumerate(state_vars):
                h_env[sv] = builder.add_node(h_rec, 'select_at', 'select', 'any', st_p, builder.const_or_lit(off + i_s))

    def build_cond(h_rec, h_env, p_handles):
        st_p = p_handles[0]
        unpack_state(h_rec, h_env, st_p)
        test_h = compile_expr(builder, h_rec, st.test, h_env)
        if not needs_ctrl:
            return test_h
        brk0 = builder.add_node(h_rec, 'select_at', 'select', 'bool', st_p, builder.const_or_lit(0))
        ret0 = builder.add_node(h_rec, 'select_at', 'select', 'bool', st_p, builder.const_or_lit(1))
        act = builder.add_node(
            h_rec, 'logic_not', 'compute', 'bool', builder.add_node(h_rec, 'logic_or', 'compute', 'bool', brk0, ret0)
        )
        return builder.add_node(h_rec, 'logic_and', 'compute', 'bool', act, test_h)

    def build_step(h_rec, h_env, p_handles):
        st_p = p_handles[0]
        unpack_state(h_rec, h_env, st_p)
        sub_ctrl = None
        if needs_ctrl:
            sub_ctrl = {
                'brk': builder.add_node(h_rec, 'select_at', 'select', 'bool', st_p, builder.const_or_lit(0)),
                'cnt': builder.const_or_lit(False),
                'ret_flag': builder.add_node(h_rec, 'select_at', 'select', 'bool', st_p, builder.const_or_lit(1)),
                'ret_val': builder.add_node(h_rec, 'select_at', 'select', 'any', st_p, builder.const_or_lit(2)),
            }
        compile_stmt_list(builder, h_rec, st.body, h_env, sub_ctrl)
        out_handles = []
        if needs_ctrl:
            out_handles.extend([sub_ctrl['brk'], sub_ctrl['ret_flag'], sub_ctrl['ret_val']])
        out_handles.extend(h_env[sv] for sv in state_vars)
        return out_handles[0] if len(out_handles) == 1 else builder.pack_tuple(h_rec, out_handles)

    cond_fn_id = make_lambda_helper(builder, fn_rec, ['st'], env, build_cond)
    step_fn_id = make_lambda_helper(builder, fn_rec, ['st'], env, build_step)
    res_state = builder.add_node(fn_rec, 'iter_while', 'iterate', 'any', init_state, cond_fn_id, step_fn_id)
    if not needs_ctrl and len(state_vars) == 1:
        env[state_vars[0]] = res_state
    else:
        for i_s, sv in enumerate(mod_vars):
            env[sv] = builder.add_node(fn_rec, 'select_at', 'select', 'any', res_state, builder.const_or_lit(off + i_s))

    if needs_ctrl and has_ret:
        rf = builder.add_node(fn_rec, 'select_at', 'select', 'bool', res_state, builder.const_or_lit(1))
        rv = builder.add_node(fn_rec, 'select_at', 'select', 'any', res_state, builder.const_or_lit(2))
        if outer_ctrl is not None:
            outer_ctrl['ret_flag'] = builder.add_node(fn_rec, 'logic_or', 'compute', 'bool', outer_ctrl['ret_flag'], rf)
            outer_ctrl['ret_val'] = builder.add_node(fn_rec, 'branch_if', 'branch', 'any', rf, rv, outer_ctrl['ret_val'])
            return None
        return (rf, rv)
    return None


def is_set_expr(node: ast.AST) -> bool:
    if isinstance(node, (ast.Set, ast.SetComp)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'set':
        return True
    return False


def apply_binop(
    builder: SopIrBuilder,
    fn_rec: dict,
    op_node: ast.operator,
    left_h: str,
    right_h: str,
    left_ast: ast.AST | None = None,
    right_ast: ast.AST | None = None,
) -> str:
    if left_ast is not None and right_ast is not None and (is_set_expr(left_ast) or is_set_expr(right_ast)):
        if isinstance(op_node, ast.BitAnd):
            return builder.add_node(fn_rec, 'combine_intersect', 'combine', 'list', left_h, right_h)
        if isinstance(op_node, ast.BitOr):
            return builder.add_node(fn_rec, 'combine_union', 'combine', 'list', left_h, right_h)
        if isinstance(op_node, ast.Sub):
            return builder.add_node(fn_rec, 'combine_diff', 'combine', 'list', left_h, right_h)

    if isinstance(op_node, ast.Add):
        if left_ast is not None and right_ast is not None and (is_sequence_expr(left_ast) or is_sequence_expr(right_ast)):
            return builder.add_node(fn_rec, 'combine_concat', 'combine', 'any', left_h, right_h)
        # Dynamic guard when `+` might be string/list concatenation vs numeric addition!
        is_s_l = builder.add_node(fn_rec, 'type_is_str', 'compute', 'bool', left_h)
        is_a_l = builder.add_node(fn_rec, 'type_is_list', 'compute', 'bool', left_h)
        is_seq = builder.add_node(fn_rec, 'logic_or', 'compute', 'bool', is_s_l, is_a_l)
        if left_ast is not None and right_ast is not None and is_provably_numeric_ast(left_ast) and is_provably_numeric_ast(right_ast):
            return builder.add_node(fn_rec, 'arith_add', 'compute', 'num', left_h, right_h)
        as_cat = builder.add_node(fn_rec, 'combine_concat', 'combine', 'any', left_h, right_h)
        as_add = builder.add_node(fn_rec, 'arith_add', 'compute', 'num', left_h, right_h)
        return builder.add_node(fn_rec, 'branch_if', 'branch', 'any', is_seq, as_cat, as_add)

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


def is_provably_numeric_ast(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Sub, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('len', 'sum', 'int', 'float', 'abs', 'ord', 'round'):
        return True
    return False


def is_sequence_expr(node: ast.AST) -> bool:
    if isinstance(node, (ast.List, ast.Tuple, ast.ListComp)):
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return True
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('list', 'sorted', 'str', 'chr'):
        return True
    return False


def compile_expr(builder: SopIrBuilder, fn_rec: dict, node: ast.AST, env: dict[str, str]) -> str:
    if isinstance(node, ast.Constant):
        return builder.const_or_lit(node.value)

    if isinstance(node, ast.JoinedStr):
        acc = builder.const_or_lit('')
        for val in node.values:
            if isinstance(val, ast.Constant):
                vh = builder.const_or_lit(str(val.value))
            elif isinstance(val, ast.FormattedValue):
                vh = builder.add_node(fn_rec, 'to_str', 'transform', 'str', compile_expr(builder, fn_rec, val.value, env))
            else:
                vh = builder.add_node(fn_rec, 'to_str', 'transform', 'str', compile_expr(builder, fn_rec, val, env))
            acc = builder.add_node(fn_rec, 'combine_concat', 'combine', 'str', acc, vh)
        return acc

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in builder.fn_by_py_name:
            return builder.fn_by_py_name[node.id]
        raise UnsupportedFeature('unbound_identifier', node.id)

    if isinstance(node, (ast.List, ast.Tuple)):
        elts = [compile_expr(builder, fn_rec, e, env) for e in node.elts]
        return builder.pack_tuple(fn_rec, elts)

    if isinstance(node, ast.Set):
        elts = [compile_expr(builder, fn_rec, e, env) for e in node.elts]
        return builder.add_node(fn_rec, 'group_unique', 'group', 'list', builder.pack_tuple(fn_rec, elts))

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
        return apply_binop(builder, fn_rec, node.op, lh, rh, node.left, node.right)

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
                step_h = compile_expr(builder, fn_rec, sl.step, env)
                if sl.lower is None and sl.upper is None:
                    return builder.add_node(fn_rec, 'select_step', 'select', 'any', seq_h, step_h)
                if isinstance(sl.step, ast.Constant) and isinstance(sl.step.value, int) and sl.step.value > 0:
                    low_h = compile_expr(builder, fn_rec, sl.lower, env) if sl.lower is not None else builder.const_or_lit(0)
                    up_h = compile_expr(builder, fn_rec, sl.upper, env) if sl.upper is not None else None
                    sliced = builder.add_node(fn_rec, 'select_slice', 'select', 'any', seq_h, low_h, up_h)
                    return builder.add_node(fn_rec, 'select_step', 'select', 'any', sliced, step_h)
                raise UnsupportedFeature('negative_bounded_step_slice')
            low_h = compile_expr(builder, fn_rec, sl.lower, env) if sl.lower is not None else builder.const_or_lit(0)
            up_h = compile_expr(builder, fn_rec, sl.upper, env) if sl.upper is not None else None
            return builder.add_node(fn_rec, 'select_slice', 'select', 'any', seq_h, low_h, up_h)
        idx_h = compile_expr(builder, fn_rec, sl, env)
        if isinstance(sl, ast.Constant) and isinstance(sl.value, int):
            return builder.add_node(fn_rec, 'select_at', 'select', 'any', seq_h, idx_h)
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
            return builder.add_node(fn_rec, 'select_field', 'select', 'any', seq_h, idx_h)
        is_r = builder.add_node(fn_rec, 'type_is_record', 'compute', 'bool', seq_h)
        as_f = builder.add_node(fn_rec, 'select_field', 'select', 'any', seq_h, idx_h, builder.const_or_lit(0))
        as_i = builder.add_node(fn_rec, 'select_at', 'select', 'any', seq_h, idx_h)
        return builder.add_node(fn_rec, 'branch_if', 'branch', 'any', is_r, as_f, as_i)

    if isinstance(node, ast.Lambda):
        if node.args.vararg or node.args.kwarg or node.args.defaults:
            raise UnsupportedFeature('variadic_lambda')
        p_names = [a.arg for a in node.args.args]
        if fn_rec['id'] != 'fn.1':
            captured = expr_uses_outer_locals(node.body, set(p_names), env)
            if captured:
                raise UnsupportedFeature('deep_lambda_closure', ','.join(captured))
        return make_lambda_helper(
            builder,
            fn_rec,
            p_names,
            env,
            lambda h_rec, h_env, _ph: compile_expr(builder, h_rec, node.body, h_env),
        )

    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        return compile_comprehension(builder, fn_rec, node.elt, list(node.generators), env)

    if isinstance(node, ast.SetComp):
        lst = compile_comprehension(builder, fn_rec, node.elt, list(node.generators), env)
        return builder.add_node(fn_rec, 'group_unique', 'group', 'list', lst)

    if isinstance(node, ast.DictComp):
        if len(node.generators) != 1:
            raise UnsupportedFeature('multi_gen_dict_comp')
        gen = node.generators[0]
        seq_h = compile_expr(builder, fn_rec, gen.iter, env)
        t_names = [gen.target.id] if isinstance(gen.target, ast.Name) else [
            e.id for e in gen.target.elts
        ] if isinstance(gen.target, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in gen.target.elts) else None
        if not t_names:
            raise UnsupportedFeature('complex_dict_comp_target')

        def build_dict_fold(h_rec, h_env, p_handles):
            acc_p, item_p = p_handles[0], p_handles[1]
            if len(t_names) == 1:
                h_env[t_names[0]] = item_p
            else:
                for li, ln in enumerate(t_names):
                    h_env[ln] = builder.add_node(h_rec, 'select_at', 'select', 'any', item_p, builder.const_or_lit(li))
            kh = compile_expr(builder, h_rec, node.key, h_env)
            vh = compile_expr(builder, h_rec, node.value, h_env)
            updated = builder.add_node(h_rec, 'record_set', 'group', 'record', acc_p, kh, vh)
            if gen.ifs:
                conds = [compile_expr(builder, h_rec, f, h_env) for f in gen.ifs]
                c_acc = conds[0]
                for nxt in conds[1:]:
                    c_acc = builder.add_node(h_rec, 'logic_and', 'compute', 'bool', c_acc, nxt)
                return builder.add_node(h_rec, 'branch_if', 'branch', 'record', c_acc, updated, acc_p)
            return updated

        fold_fn = make_lambda_helper(builder, fn_rec, ['acc', 'item'], env, build_dict_fold)
        return builder.add_node(fn_rec, 'iter_fold', 'iterate', 'record', seq_h, fold_fn, builder.const_or_lit({}))

    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name):
            if node.value.id == 'math':
                if node.attr == 'pi':
                    return builder.const_or_lit(math.pi)
                if node.attr == 'e':
                    return builder.const_or_lit(math.e)
            if node.value.id == 'sys' and node.attr == 'maxsize':
                return builder.const_or_lit(1_000_000_000_000)
            if node.value.id == 'string':
                if node.attr == 'ascii_lowercase':
                    return builder.const_or_lit('abcdefghijklmnopqrstuvwxyz')
                if node.attr == 'ascii_uppercase':
                    return builder.const_or_lit('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
                if node.attr == 'digits':
                    return builder.const_or_lit('0123456789')
        raise UnsupportedFeature('object_attribute_access', node.attr)

    if isinstance(node, ast.Call):
        return compile_call(builder, fn_rec, node, env)

    raise UnsupportedFeature('unsupported_expr', type(node).__name__)


def compile_comprehension(builder: SopIrBuilder, fn_rec: dict, elt: ast.AST, generators: list[ast.comprehension], env: dict[str, str]) -> str:
    gen = generators[0]
    seq_h = compile_expr(builder, fn_rec, gen.iter, env)

    if isinstance(gen.target, ast.Name):
        t_names = [gen.target.id]
    elif isinstance(gen.target, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in gen.target.elts):
        t_names = [e.id for e in gen.target.elts]
    else:
        raise UnsupportedFeature('complex_comp_target')

    # Multi-generator `[elt for x in s1 for y in s2]` when enclosed in `fn.1`!
    if len(generators) > 1:
        if fn_rec['id'] != 'fn.1':
            raise UnsupportedFeature('nested_multi_generator_comprehension')
        cur_seq = seq_h
        if gen.ifs:
            def build_outer_pred(h_rec, h_env, p_handles):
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

            pred_fn = make_lambda_helper(builder, fn_rec, ['item'], env, build_outer_pred)
            cur_seq = builder.add_node(fn_rec, 'filter_keep', 'filter', 'list', cur_seq, pred_fn)

        def build_flat(h_rec, h_env, p_handles):
            if len(t_names) == 1:
                h_env[t_names[0]] = p_handles[0]
            else:
                for li, ln in enumerate(t_names):
                    h_env[ln] = builder.add_node(h_rec, 'select_at', 'select', 'any', p_handles[0], builder.const_or_lit(li))
            return compile_comprehension(builder, h_rec, elt, generators[1:], h_env)

        flat_fn = make_lambda_helper(builder, fn_rec, ['outer_item'], env, build_flat)
        return builder.add_node(fn_rec, 'transform_flat', 'transform', 'list', cur_seq, flat_fn)

    # Single generator inside a helper that itself needs outer variables from that helper
    if fn_rec['id'] != 'fn.1':
        all_sub = ast.Module(body=[ast.Expr(elt), *[ast.Expr(f) for f in gen.ifs]], type_ignores=[])
        captured = expr_uses_outer_locals(all_sub, set(t_names), env)
        if captured:
            empty_l = builder.const_or_lit([])
            init_st = builder.pack_tuple(fn_rec, [empty_l, *(env[c] for c in captured)])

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
                elt_h = compile_expr(builder, h_rec, elt, h_env)
                appended = builder.add_node(h_rec, 'combine_append', 'combine', 'list', cur_out, elt_h)
                if gen.ifs:
                    conds = [compile_expr(builder, h_rec, f, h_env) for f in gen.ifs]
                    c_acc = conds[0]
                    for nxt in conds[1:]:
                        c_acc = builder.add_node(h_rec, 'logic_and', 'compute', 'bool', c_acc, nxt)
                    next_out = builder.add_node(h_rec, 'branch_if', 'branch', 'list', c_acc, appended, cur_out)
                else:
                    next_out = appended
                return builder.pack_tuple(h_rec, [next_out, *(h_env[c] for c in captured)])

            fold_fn = make_lambda_helper(builder, fn_rec, ['acc', 'item'], env, build_comp_fold)
            folded = builder.add_node(fn_rec, 'iter_fold', 'iterate', 'list', seq_h, fold_fn, init_st)
            return builder.add_node(fn_rec, 'select_at', 'select', 'list', folded, builder.const_or_lit(0))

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

        pred_fn = make_lambda_helper(builder, fn_rec, ['item'], env, build_pred)
        cur_seq = builder.add_node(fn_rec, 'filter_keep', 'filter', 'list', cur_seq, pred_fn)

    if len(t_names) == 1 and isinstance(elt, ast.Name) and elt.id == t_names[0]:
        return cur_seq

    def build_map(h_rec, h_env, p_handles):
        if len(t_names) == 1:
            h_env[t_names[0]] = p_handles[0]
        else:
            for li, ln in enumerate(t_names):
                h_env[ln] = builder.add_node(h_rec, 'select_at', 'select', 'any', p_handles[0], builder.const_or_lit(li))
        return compile_expr(builder, h_rec, elt, h_env)

    map_fn = make_lambda_helper(builder, fn_rec, ['item'], env, build_map)
    return builder.add_node(fn_rec, 'transform_map', 'transform', 'list', cur_seq, map_fn)


def compile_call(builder: SopIrBuilder, fn_rec: dict, call: ast.Call, env: dict[str, str]) -> str:
    # 1. Module & method calls `obj.method(...)`
    if isinstance(call.func, ast.Attribute):
        # Module calls (`math.*`, `re.*`, `heapq.*`, `collections.*`, `functools.*`, `operator.*`)
        if isinstance(call.func.value, ast.Name):
            mod = call.func.value.id
            m = call.func.attr

            if mod == 'math':
                args_h = [compile_expr(builder, fn_rec, a, env) for a in call.args]
                math_1 = {
                    'sqrt': 'math_sqrt', 'floor': 'math_floor', 'ceil': 'math_ceil', 'trunc': 'math_trunc',
                    'sin': 'math_sin', 'cos': 'math_cos', 'tan': 'math_tan', 'asin': 'math_asin',
                    'acos': 'math_acos', 'log': 'math_log', 'log2': 'math_log2', 'log10': 'math_log10',
                    'exp': 'math_exp', 'fabs': 'arith_abs',
                }
                if m in math_1 and len(args_h) == 1:
                    return builder.add_node(fn_rec, math_1[m], 'compute', 'num', args_h[0])
                if m == 'isqrt' and len(args_h) == 1:
                    return builder.add_node(fn_rec, 'math_floor', 'compute', 'int', builder.add_node(fn_rec, 'math_sqrt', 'compute', 'num', args_h[0]))
                if m == 'radians' and len(args_h) == 1:
                    p = builder.add_node(fn_rec, 'arith_mul', 'compute', 'num', args_h[0], builder.const_or_lit(math.pi))
                    return builder.add_node(fn_rec, 'arith_div', 'compute', 'num', p, builder.const_or_lit(180))
                if m == 'degrees' and len(args_h) == 1:
                    p = builder.add_node(fn_rec, 'arith_mul', 'compute', 'num', args_h[0], builder.const_or_lit(180))
                    return builder.add_node(fn_rec, 'arith_div', 'compute', 'num', p, builder.const_or_lit(math.pi))
                if m == 'factorial' and len(args_h) == 1:
                    rng = builder.add_node(
                        fn_rec, 'iter_range', 'iterate', 'list', builder.const_or_lit(1),
                        builder.add_node(fn_rec, 'arith_add', 'compute', 'int', args_h[0], builder.const_or_lit(1)),
                    )
                    return builder.add_node(fn_rec, 'agg_product', 'aggregate', 'num', rng)
                if m == 'gcd' and len(args_h) == 2:
                    return builder.add_node(fn_rec, 'math_gcd', 'compute', 'int', args_h[0], args_h[1])
                if m == 'lcm' and len(args_h) == 2:
                    return builder.add_node(fn_rec, 'math_lcm', 'compute', 'int', args_h[0], args_h[1])
                if m == 'atan2' and len(args_h) == 2:
                    return builder.add_node(fn_rec, 'math_atan2', 'compute', 'num', args_h[0], args_h[1])
                if m == 'hypot' and len(args_h) == 2:
                    return builder.add_node(fn_rec, 'math_hypot', 'compute', 'num', args_h[0], args_h[1])
                if m == 'pow' and len(args_h) == 2:
                    return builder.add_node(fn_rec, 'arith_pow', 'compute', 'num', args_h[0], args_h[1])
                raise UnsupportedFeature('math_method', m)

            if mod == 're':
                if m == 'findall' and len(call.args) >= 2:
                    pat_h = compile_expr(builder, fn_rec, call.args[0], env)
                    str_h = compile_expr(builder, fn_rec, call.args[1], env)
                    return builder.add_node(fn_rec, 'regex_match_all', 'select', 'list', str_h, pat_h)
                if m == 'sub' and len(call.args) >= 3:
                    pat_h = compile_expr(builder, fn_rec, call.args[0], env)
                    rep_h = compile_expr(builder, fn_rec, call.args[1], env)
                    str_h = compile_expr(builder, fn_rec, call.args[2], env)
                    return builder.add_node(fn_rec, 'regex_replace', 'transform', 'str', str_h, pat_h, rep_h)
                if m == 'search' and len(call.args) >= 2:
                    pat_h = compile_expr(builder, fn_rec, call.args[0], env)
                    str_h = compile_expr(builder, fn_rec, call.args[1], env)
                    return builder.add_node(fn_rec, 'regex_test', 'compute', 'bool', str_h, pat_h)
                if m == 'match' and len(call.args) >= 2 and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                    raw_p = call.args[0].value
                    anchored = raw_p if raw_p.startswith('^') else f'^(?:{raw_p})'
                    pat_h = builder.const_or_lit(anchored)
                    str_h = compile_expr(builder, fn_rec, call.args[1], env)
                    return builder.add_node(fn_rec, 'regex_test', 'compute', 'bool', str_h, pat_h)
                raise UnsupportedFeature('python_regex_method', m)

            if mod == 'heapq' and m in ('nlargest', 'nsmallest') and len(call.args) == 2:
                k_h = compile_expr(builder, fn_rec, call.args[0], env)
                seq_h = compile_expr(builder, fn_rec, call.args[1], env)
                key_h = None
                for kw in call.keywords:
                    if kw.arg == 'key':
                        key_h = compile_expr(builder, fn_rec, kw.value, env)
                    else:
                        raise UnsupportedFeature('heapq_kw', kw.arg)
                ord_op = 'order_desc' if m == 'nlargest' else 'order_asc'
                ordered = builder.add_node(fn_rec, ord_op, 'order', 'list', seq_h, key_h)
                return builder.add_node(fn_rec, 'select_slice', 'select', 'list', ordered, builder.const_or_lit(0), k_h)

            if mod == 'collections':
                if m == 'Counter' and len(call.args) == 1:
                    return builder.add_node(fn_rec, 'group_freq', 'group', 'record', compile_expr(builder, fn_rec, call.args[0], env))
                if m == 'defaultdict':
                    return builder.const_or_lit({})
                raise UnsupportedFeature('python_collections_method', m)

            if mod == 'functools' and m == 'reduce' and 2 <= len(call.args) <= 3:
                fn_h = compile_expr(builder, fn_rec, call.args[0], env)
                seq_h = compile_expr(builder, fn_rec, call.args[1], env)
                if len(call.args) == 3:
                    init_h = compile_expr(builder, fn_rec, call.args[2], env)
                    return builder.add_node(fn_rec, 'iter_fold', 'iterate', 'any', seq_h, fn_h, init_h)
                first_h = builder.add_node(fn_rec, 'select_first', 'select', 'any', seq_h)
                rest_h = builder.add_node(fn_rec, 'select_slice', 'select', 'list', seq_h, builder.const_or_lit(1))
                return builder.add_node(fn_rec, 'iter_fold', 'iterate', 'any', rest_h, fn_h, first_h)

            if mod == 'operator':
                args_h = [compile_expr(builder, fn_rec, a, env) for a in call.args]
                op_map = {
                    'add': 'arith_add', 'sub': 'arith_sub', 'mul': 'arith_mul',
                    'truediv': 'arith_div', 'floordiv': 'arith_idiv', 'mod': 'arith_mod',
                    'xor': 'bit_xor', 'and_': 'bit_and', 'or_': 'bit_or', 'eq': 'cmp_eq',
                }
                if m in op_map and len(args_h) == 2:
                    return builder.add_node(fn_rec, op_map[m], 'compute', 'any', args_h[0], args_h[1])
                if m == 'itemgetter' and len(args_h) == 1:
                    idx_h = args_h[0]
                    return make_lambda_helper(
                        builder, fn_rec, ['item'], env,
                        lambda h_rec, _he, ph: builder.add_node(h_rec, 'select_at', 'select', 'any', ph[0], idx_h),
                    )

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
        if m in ('isdigit', 'isnumeric') and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_is_digit', 'compute', 'bool', recv_h)
        if m == 'isalpha' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_is_alpha', 'compute', 'bool', recv_h)
        if m == 'isalnum' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_is_alnum', 'compute', 'bool', recv_h)
        if m == 'isspace' and len(args_h) == 0:
            return builder.add_node(fn_rec, 'str_is_space', 'compute', 'bool', recv_h)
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
        if m == 'most_common' and len(args_h) <= 1:
            entries = builder.add_node(fn_rec, 'record_entries', 'group', 'list', recv_h)
            key_fn = make_lambda_helper(
                builder, fn_rec, ['e'], env,
                lambda h_rec, _he, ph: builder.add_node(h_rec, 'select_at', 'select', 'int', ph[0], builder.const_or_lit(1)),
            )
            ordered = builder.add_node(fn_rec, 'order_desc', 'order', 'list', entries, key_fn)
            if len(args_h) == 1:
                return builder.add_node(fn_rec, 'select_slice', 'select', 'list', ordered, builder.const_or_lit(0), args_h[0])
            return ordered
        if m == 'intersection' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'combine_intersect', 'combine', 'list', recv_h, args_h[0])
        if m == 'union' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'combine_union', 'combine', 'list', recv_h, args_h[0])
        if m == 'difference' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'combine_diff', 'combine', 'list', recv_h, args_h[0])
        raise UnsupportedFeature('object_method', m)

    # 2. Named function / builtin calls
    if isinstance(call.func, ast.Name):
        fn_name = call.func.id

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
            args_list = builder.pack_tuple(fn_rec, args_h)
            return builder.add_node(fn_rec, 'call_args', 'compute', 'any', target_fn, args_list)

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

        if fn_name in ('min', 'max'):
            key_h = None
            for kw in call.keywords:
                if kw.arg == 'key':
                    key_h = compile_expr(builder, fn_rec, kw.value, env)
                else:
                    raise UnsupportedFeature('minmax_kw', kw.arg)
            args_h = [compile_expr(builder, fn_rec, a, env) for a in call.args]
            if len(args_h) == 1:
                return builder.add_node(fn_rec, 'agg_min' if fn_name == 'min' else 'agg_max', 'aggregate', 'any', args_h[0], key_h)
            if len(args_h) >= 2 and key_h is None:
                op2 = 'math_min2' if fn_name == 'min' else 'math_max2'
                acc = builder.add_node(fn_rec, op2, 'compute', 'num', args_h[0], args_h[1])
                for ex in args_h[2:]:
                    acc = builder.add_node(fn_rec, op2, 'compute', 'num', acc, ex)
                return acc

        if fn_name in ('nlargest', 'nsmallest') and len(call.args) == 2:
            k_h = compile_expr(builder, fn_rec, call.args[0], env)
            seq_h = compile_expr(builder, fn_rec, call.args[1], env)
            key_h = None
            for kw in call.keywords:
                if kw.arg == 'key':
                    key_h = compile_expr(builder, fn_rec, kw.value, env)
                else:
                    raise UnsupportedFeature('heapq_kw', kw.arg)
            ordered = builder.add_node(fn_rec, 'order_desc' if fn_name == 'nlargest' else 'order_asc', 'order', 'list', seq_h, key_h)
            return builder.add_node(fn_rec, 'select_slice', 'select', 'list', ordered, builder.const_or_lit(0), k_h)

        if call.keywords:
            raise UnsupportedFeature('builtin_kwargs', fn_name)

        args_h = [compile_expr(builder, fn_rec, a, env) for a in call.args]

        if fn_name == 'Counter' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'group_freq', 'group', 'record', args_h[0])
        if fn_name in ('defaultdict', 'dict') and len(args_h) <= 1 and (not args_h or isinstance(call.args[0], ast.Name)):
            if not args_h or call.args[0].id in ('int', 'list', 'str', 'float'):
                return builder.const_or_lit({})
        if fn_name == 'reduce' and 2 <= len(args_h) <= 3:
            if len(args_h) == 3:
                return builder.add_node(fn_rec, 'iter_fold', 'iterate', 'any', args_h[1], args_h[0], args_h[2])
            first_h = builder.add_node(fn_rec, 'select_first', 'select', 'any', args_h[1])
            rest_h = builder.add_node(fn_rec, 'select_slice', 'select', 'list', args_h[1], builder.const_or_lit(1))
            return builder.add_node(fn_rec, 'iter_fold', 'iterate', 'any', rest_h, args_h[0], first_h)
        if fn_name == 'enumerate' and 1 <= len(args_h) <= 2:
            seq_h = args_h[0]
            start_h = args_h[1] if len(args_h) == 2 else builder.const_or_lit(0)
            len_h = builder.add_node(fn_rec, 'select_len', 'select', 'int', seq_h)
            end_h = builder.add_node(fn_rec, 'arith_add', 'compute', 'int', start_h, len_h)
            idxs = builder.add_node(fn_rec, 'iter_range', 'iterate', 'list', start_h, end_h)
            return builder.add_node(fn_rec, 'combine_zip', 'combine', 'list', idxs, seq_h)

        if fn_name == 'len' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'select_len', 'select', 'int', args_h[0])
        if fn_name == 'sum' and 1 <= len(args_h) <= 2:
            return builder.add_node(fn_rec, 'agg_sum', 'aggregate', 'num', args_h[0], None, args_h[1] if len(args_h) == 2 else None)
        if fn_name == 'abs' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'arith_abs', 'compute', 'num', args_h[0])
        if fn_name == 'round' and 1 <= len(args_h) <= 2:
            if len(args_h) == 1:
                return builder.add_node(fn_rec, 'math_round', 'compute', 'int', args_h[0])
            scale = builder.add_node(fn_rec, 'arith_pow', 'compute', 'num', builder.const_or_lit(10), args_h[1])
            scaled = builder.add_node(fn_rec, 'arith_mul', 'compute', 'num', args_h[0], scale)
            rnd = builder.add_node(fn_rec, 'math_round', 'compute', 'int', scaled)
            return builder.add_node(fn_rec, 'arith_div', 'compute', 'num', rnd, scale)
        if fn_name == 'int' and 1 <= len(args_h) <= 2:
            return builder.add_node(fn_rec, 'to_int', 'transform', 'int', args_h[0], args_h[1] if len(args_h) == 2 else None)
        if fn_name == 'float' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'to_num', 'transform', 'num', args_h[0])
        if fn_name == 'str' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'to_str', 'transform', 'str', args_h[0])
        if fn_name == 'bin' and len(args_h) == 1:
            b_str = builder.add_node(fn_rec, 'to_str', 'transform', 'str', args_h[0], builder.const_or_lit(2))
            return builder.add_node(fn_rec, 'combine_concat', 'combine', 'str', builder.const_or_lit('0b'), b_str)
        if fn_name == 'bool' and len(args_h) == 1:
            neg = builder.add_node(fn_rec, 'logic_not', 'compute', 'bool', args_h[0])
            return builder.add_node(fn_rec, 'logic_not', 'compute', 'bool', neg)
        if fn_name in ('list', 'tuple') and len(args_h) <= 1:
            if not args_h:
                return builder.const_or_lit([])
            is_s = builder.add_node(fn_rec, 'type_is_str', 'compute', 'bool', args_h[0])
            as_ch = builder.add_node(fn_rec, 'str_chars', 'transform', 'list', args_h[0])
            return builder.add_node(fn_rec, 'branch_if', 'branch', 'list', is_s, as_ch, args_h[0])
        if fn_name == 'set' and len(args_h) <= 1:
            if not args_h:
                return builder.const_or_lit([])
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
            id_fn = make_lambda_helper(builder, fn_rec, ['x'], env, lambda _hr, _he, ph: ph[0])
            return builder.add_node(fn_rec, 'agg_every', 'aggregate', 'bool', args_h[0], id_fn)
        if fn_name == 'any' and len(args_h) == 1:
            id_fn = make_lambda_helper(builder, fn_rec, ['x'], env, lambda _hr, _he, ph: ph[0])
            return builder.add_node(fn_rec, 'agg_some', 'aggregate', 'bool', args_h[0], id_fn)
        if fn_name == 'ord' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'char_code', 'transform', 'int', args_h[0])
        if fn_name == 'chr' and len(args_h) == 1:
            return builder.add_node(fn_rec, 'from_char_code', 'transform', 'str', args_h[0])
        if fn_name == 'pow' and 2 <= len(args_h) <= 3:
            pw = builder.add_node(fn_rec, 'arith_pow', 'compute', 'num', args_h[0], args_h[1])
            if len(args_h) == 3:
                return builder.add_node(fn_rec, 'arith_mod', 'compute', 'int', pw, args_h[2])
            return pw
        if fn_name == 'divmod' and len(args_h) == 2:
            q = builder.add_node(fn_rec, 'arith_idiv', 'compute', 'int', args_h[0], args_h[1])
            r = builder.add_node(fn_rec, 'arith_mod', 'compute', 'int', args_h[0], args_h[1])
            return builder.add_node(fn_rec, 'list_make', 'combine', 'list', q, r)
        if fn_name == 'isinstance' and len(args_h) == 2 and isinstance(call.args[1], ast.Name):
            tn = call.args[1].id
            tmap = {'int': 'type_is_int', 'float': 'type_is_num', 'str': 'type_is_str', 'bool': 'type_is_bool', 'list': 'type_is_list', 'tuple': 'type_is_list', 'dict': 'type_is_record'}
            if tn in tmap:
                return builder.add_node(fn_rec, tmap[tn], 'compute', 'bool', args_h[0])

        raise UnsupportedFeature('builtin_or_helper_call', fn_name)

    raise UnsupportedFeature('dynamic_callable')


def strip_prompt_five_grams(text: str) -> set[str]:
    t = re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()
    toks = t.split()
    return {' '.join(toks[i:i + 5]) for i in range(max(0, len(toks) - 4))}


def clean_apps_question(q: str, fn_name: str) -> str:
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

    mbpp_compiled = []
    mbpp_unimplemented_counts: dict[str, int] = {}
    mbpp_unimplemented_tasks = []
    dev_five_grams: set[str] = set()

    # 1. Compile MBPP official train split (601..974 ONLY; sealed 11..510 NEVER read!)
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

            exp_arity = len(tests[0]['inputs']) if tests else None
            try:
                sop_text = compile_python_to_sop(row['code'], entry_name, expected_arity=exp_arity)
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

    # 2. Compile APPS Train Introductory Callable Slice (`external-data/apps-intro/apps-train-intro-fn.jsonl`, MIT — all 2,263 rows!)
    apps_compiled = []
    apps_checked = 0
    if APPS_PATH.exists():
        with APPS_PATH.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                apps_checked += 1
                apps_id = int(row['id'])
                fn_name = row.get('fn_name') or ''
                inputs = row.get('inputs') or []
                outputs = row.get('outputs') or []
                if not fn_name or not inputs or len(inputs) != len(outputs):
                    continue
                if not is_json_compatible_value(inputs[:5]) or not is_json_compatible_value(outputs[:5]):
                    continue
                tests = []
                valid_io = True
                for ti, (inp, outp) in enumerate(zip(inputs[:5], outputs[:5])):
                    if not isinstance(inp, list):
                        valid_io = False
                        break
                    tests.append({
                        'id': f'ex.{ti + 1}',
                        'origin': 'dataset',
                        'inputs': normalize_py_val(inp),
                        'output': normalize_py_val(outp[0] if isinstance(outp, list) and len(outp) == 1 else outp),
                        'raw_apps_output': normalize_py_val(outp),
                    })
                if not valid_io or not tests:
                    continue

                h_val = int(hashlib.sha256(f"apps-v1:{row['id']}".encode()).hexdigest()[:8], 16)
                if apps_id in FROZEN_APPS_DEV_IDS:
                    split_name = 'jsminibrain-dev'
                elif h_val % 5 == 0:
                    # Keep non-frozen dev-bucket rows strictly out of training!
                    continue
                else:
                    split_name = 'jsminibrain-train'

                prompt_js = clean_apps_question(row.get('question', ''), fn_name)
                p_grams = strip_prompt_five_grams(prompt_js)
                if split_name == 'jsminibrain-train' and (p_grams & dev_five_grams):
                    continue

                exp_arity = len(tests[0]['inputs']) if tests else None
                compiled_sop = None
                for sol_code in (row.get('solutions') or [])[:12]:
                    if not isinstance(sol_code, str) or len(sol_code) > 1600:
                        continue
                    try:
                        sop_cand = compile_python_to_sop(sol_code, fn_name, expected_arity=exp_arity)
                        if sop_cand.count(' js-ir.node ') <= 36:
                            if compiled_sop is None or sop_cand.count(' js-ir.node ') < compiled_sop.count(' js-ir.node '):
                                compiled_sop = sop_cand
                                if sop_cand.count(' js-ir.node ') <= 12:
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
