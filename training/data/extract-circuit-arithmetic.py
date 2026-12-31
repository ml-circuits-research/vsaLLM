#!/usr/bin/env python3
"""Stream verified MAWPS train candidates. Only 'say' is a request.

The expression and result are offline supervision. The caller still needs to
check wording overlap, group related items, assign splits and ground operands.
"""

import argparse
import ast
from collections import Counter
from fractions import Fraction
import hashlib
from io import BytesIO
import json
import math
import operator
import os
from pathlib import Path
import sys


DATASET = "MU-NLPC/Calc-mawps"
SOURCE = "vsallm-public-train-v7/sources.json"
OPERATIONS = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
    ast.Div: ("/", operator.truediv),
}


def workspace_root():
    if os.environ.get("SOPWORLDS_ROOT"):
        return Path(os.environ["SOPWORLDS_ROOT"])
    return next(p for p in Path(__file__).resolve().parents if (p / "sop-llm-dataset").is_dir())


def number(value):
    if value.denominator == 1:
        return value.numerator
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite_number")
    return result


def parse_expression(source):
    """Decode only arithmetic on literals. Preserve operand order and exact decimal values."""
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(ast.get_source_segment(source, node))
            return number(value), value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            if not isinstance(node.operand, ast.Constant):
                raise ValueError("unsupported_unary_operand")
            _, value = visit(node.operand)
            if isinstance(node.op, ast.USub):
                value = -value
            return number(value), value
        if not isinstance(node, ast.BinOp) or type(node.op) not in OPERATIONS:
            raise ValueError("unsupported_expression")
        symbol, fn = OPERATIONS[type(node.op)]
        left, a = visit(node.left)
        right, b = visit(node.right)
        return [symbol, left, right], fn(a, b)

    return visit(ast.parse(source, mode="eval").body)


def candidate(row, index):
    expression, value = parse_expression(row["expression"])
    if not isinstance(expression, list):
        raise ValueError("answer_only")
    gold = Fraction(row["result"].replace("_", ""))
    if value != gold:
        raise ValueError("non_exact_result")
    if not row["question"] or not row["question"].strip():
        raise ValueError("missing_question")
    return {
        "id": f"v7-mawps-{index:05d}",
        "sourceDataset": DATASET,
        "sourceItemId": row["id"] or f"mawps_train_{index}",
        "say": row["question"],
        "expression": expression,
        "result": number(gold),
    }


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Alternative path to the same verified train file")
    args = parser.parse_args()
    batches = workspace_root() / "sop-llm-dataset/datasets/common/simulation/batches"
    sources = json.loads((batches / SOURCE).read_text(encoding="utf-8"))
    entry = sources["localFileHashes"][DATASET + ":train"]
    path = args.source or Path(entry["path"])
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != entry["sha256"]:
        raise SystemExit("MAWPS train SHA-256 differs from " + SOURCE)

    with pq.ParquetFile(BytesIO(payload)) as parquet:
        table = parquet.read(columns=["id", "question", "expression", "result"], use_threads=False)
    rejected = Counter()
    seen = set()
    for index, row in enumerate(table.to_pylist()):
        try:
            item = candidate(row, index)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            rejected[reason] += 1
            continue
        if item["sourceItemId"] in seen:
            raise SystemExit("Duplicate source item ID " + item["sourceItemId"])
        seen.add(item["sourceItemId"])
        print(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    print(json.dumps({
        "sourceDataset": DATASET, "split": "train", "sha256": digest,
        "read": table.num_rows, "accepted": len(seen), "rejected": rejected,
    }), file=sys.stderr)


if __name__ == "__main__":
    main()
