#!/usr/bin/env python3
"""Stream train-only GSM8K candidates using calculator annotations as supervision.

Only 'say' is an input. Previous-result links are inferred by exact numeric
equality, not annotated semantic dependencies. Multiple mentions of an input
stay interchangeable for downstream set-valued binding. Reject collisions
with intermediate results, missing operands, disconnected or inexact traces.
No question rewriting, result injection or train/held assignment here.
"""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("arithmetic", HERE / "extract-circuit-arithmetic.py")
arithmetic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arithmetic)
DATASET = "openai/gsm8k"
SOURCE = "vsallm-public-train-v7/sources.json"


def read_train(manifest, path=None):
    source, = [s for s in manifest["sources"] if s["id"] == DATASET]
    if not manifest["strictTrainOnly"] or source["split"] != "train":
        raise ValueError("Expected a train-only GSM8K source")
    entry = manifest["localFileHashes"][DATASET + ":main/train"]
    data = (path or Path(entry["path"])).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("GSM8K train SHA-256 mismatch")
    import pyarrow.parquet as pq
    with pq.ParquetFile(BytesIO(data)) as parquet:
        rows = parquet.read(columns=["question", "answer"], use_threads=False).to_pylist()
    if not rows or len(rows) != source["rawScanned"]:
        raise ValueError("Unexpected GSM8K train row count")
    return entry["sha256"], rows


def question_numbers(questions):
    """Use one offline soplang-nlu pass over questions only, without loading any model."""
    program = """
      import {readFileSync} from 'node:fs'
      import {wordsOf} from './src/vendor/nlu/reader-input.mjs'
      import {numberOf} from './src/vendor/nlu/words.mjs'
      import {parseNumberToken} from './src/reading/numbers.mjs'
      const inputs = JSON.parse(readFileSync(0, 'utf8'))
      const rows = inputs.map(question => {
        const explicit = [], possible = []
        for (const {text} of wordsOf(question || '')) {
          const value = parseNumberToken(text)
          if (!Number.isFinite(value)) continue
          possible.push(String(value))
          // Keep only explicit number references. A grammatical article
          // is insufficient evidence of a quantity for a new training label.
          const word = numberOf(text)
          if (Number.isFinite(Number(text))) explicit.push(text)
          else if (word?.kind === 'cardinal' && word.value === value) explicit.push(String(value))
        }
        return {explicit, possible}
      })
      process.stdout.write(JSON.stringify(rows))
    """
    return json.loads(subprocess.run(
        ["node", "--input-type=module", "-e", program], cwd=HERE.parent.parent,
        input=json.dumps(questions), text=True, capture_output=True, check=True,
    ).stdout)


def steps(answer):
    """Decode only the formal answer fields <<arithmetic=value>> and #### value."""
    if not answer or answer.count("####") != 1:
        raise ValueError("missing_final")
    work, final = answer.split("####")
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", final.strip()):
        raise ValueError("invalid_final")
    labels = re.findall(r"<<([^<>]*)>>", work)
    if not labels or len(labels) != work.count("<<") or len(labels) != work.count(">>"):
        raise ValueError("missing_or_malformed_trace")
    out = []
    for label in labels:
        expr, _, result = label.partition("=")
        if not re.fullmatch(r"[0-9.+*/() \t-]+", expr) or not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", result.strip()):
            raise ValueError("unsupported_calculator_annotation")
        tree, value = arithmetic.parse_expression(expr.strip())
        if not isinstance(tree, list) or value != Fraction(result):
            raise ValueError("inexact_or_empty_step")
        out.append((tree, value))
    if out[-1][1] != Fraction(final.replace(",", "")):
        raise ValueError("final_mismatch")
    return out


def candidate(row, index, numbers, counts=None):
    if not row["question"] or not row["question"].strip():
        raise ValueError("missing_question")
    trace = steps(row["answer"])
    inputs = Counter(map(Fraction, numbers["explicit"]))
    possible = Counter(map(Fraction, numbers["possible"]))
    prior = defaultdict(list)
    used = set()
    repeated = False

    def bind(node):
        nonlocal repeated
        if isinstance(node, list):
            return [node[0], bind(node[1]), bind(node[2])]
        value = Fraction(str(node))
        refs = prior.get(value)
        if refs:
            if len(refs) != 1 or possible[value]:
                raise ValueError("ambiguous_intermediate")
            previous, subtree = refs[0]
            used.add(previous)
            return subtree
        if not inputs[value] or not possible[value]:
            raise ValueError("missing_operand")
        if possible[value] > 1:
            repeated = True
        return node

    for step, (tree, value) in enumerate(trace):
        expression = bind(tree)
        prior[value].append((step, expression))
    # References are backward-only, so all nonterminal steps being used
    # implies that all contribute to the final expression.
    if len(used) != len(trace) - 1:
        raise ValueError("disconnected_trace")
    if counts is not None:
        counts["multistep"] += len(trace) > 1
        counts["repeatedInputValues"] += repeated
    return {
        "id": f"v7-gsm8k-{index:05d}",
        "sourceDataset": DATASET,
        "sourceItemId": f"gsm8k_train_{index}",
        "say": row["question"],
        "expression": expression,
        "result": arithmetic.number(trace[-1][1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="A relocated copy of the pinned training parquet")
    path = arithmetic.workspace_root() / "sop-llm-dataset/datasets/common/simulation/batches" / SOURCE
    digest, rows = read_train(json.loads(path.read_text(encoding="utf-8")), parser.parse_args().source)
    numbers = question_numbers([row["question"] for row in rows])
    rejected, counts = Counter(), Counter()
    for i, (row, tokens) in enumerate(zip(rows, numbers, strict=True)):
        try:
            item = candidate(row, i, tokens, counts)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            rejected[reason] += 1
            continue
        print(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    print(json.dumps({
        "sourceDataset": DATASET, "split": "train", "sha256": digest, "read": len(rows),
        "accepted": len(rows) - sum(rejected.values()), **counts, "rejected": rejected,
    }), file=sys.stderr)


if __name__ == "__main__":
    main()
