#!/usr/bin/env python3
"""Read pinned upstream training questions. Only turns are model inputs.

Labels are opaque strings, including unknown and non-entailment. No language
is rewritten, and no edge, answer, advice or proof is inferred. These are
candidates for downstream exclusion checks and whole-group splitting only.
"""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys


SOURCE = "vsallm-public-train-v7/sources.json"
NLGRAPH = "Arthur-Heng/NLGraph"
GRAPHQA = "baharef/GraphQA"
STEPGAME = "tasksource/stepgame"
SPARTUN = "tasksource/SpaRTUN"
PROOFWRITER = "tasksource/proofwriter"
TRACIE = "tasksource/tracie"
BABI = "Muennighoff/babi"
DATASETS = (NLGRAPH, GRAPHQA, STEPGAME, SPARTUN, PROOFWRITER, TRACIE, BABI)
# Keep the v7 upstream task boundary, independently of v7 replay outcomes.
BABI_TASKS = (1, 2, 3, 14, 17, 18)


def workspace_root():
    if os.environ.get("SOPWORLDS_ROOT"):
        return Path(os.environ["SOPWORLDS_ROOT"])
    return next(p for p in Path(__file__).resolve().parents if (p / "sop-llm-dataset").is_dir())


def candidate(dataset, task, source_id, setup, query, answer, *, index=None):
    if not all(isinstance(s, str) and s.strip() for s in (source_id, setup, query, answer)):
        raise ValueError("invalid_source_field")
    return {
        "id": "relation-" + source_id + ("" if index is None else f"-{index}"),
        "sourceDataset": dataset, "sourceItemId": source_id, "sourceTask": task,
        "group": hashlib.sha256(setup.encode("utf-8")).hexdigest(),
        "turns": [{"say": setup}, {"say": query}],
        "answer": answer,
    }


def graph_question(row, suffix=None):
    # Only the explicit source field boundary is decoded. Joining both
    # strings restores the full prompt byte-for-byte, including Q:/A: markers.
    prompt = row["question"]
    if suffix is not None:
        if not suffix or not prompt.endswith(suffix):
            raise ValueError("inconsistent_task_description")
        return prompt[:-len(suffix)], suffix
    if prompt.count("\nQ:") != 1:
        raise ValueError("ambiguous_question_boundary")
    pos = prompt.index("\nQ:") + 1
    return prompt[:pos], prompt[pos:]


def from_record(dataset, page, i, row):
    if dataset == NLGRAPH:
        if page != "connectivity_train":
            # Weighted path witnesses need not be unique. No distance column.
            raise ValueError("free_form_path")
        return candidate(dataset, "connectivity", f"nlgraph_connectivity_train_{i}",
                         *graph_question(row), row["answer"])
    if dataset == GRAPHQA:
        task = page.removeprefix("hf_baharef_GraphQA_").partition("_zero_shot_train_")[0]
        if task == "shortest_path" and not row["answer"].removesuffix(".").isdigit():
            # A prose response is not a supplied numeric distance.
            raise ValueError("non_numeric_distance")
        return candidate(dataset, task, f"graphqa_{task}_train_{i}",
                         *graph_question(row, row["task_description"]), row["answer"])
    if dataset == STEPGAME:
        return candidate(dataset, "spatial", f"stepgame_train_{Path(page).stem}_{i}",
                         row["story"], row["question"], row["label"])
    if dataset == SPARTUN:
        labels = row["answer"]
        if not isinstance(labels, list) or len(labels) != 1:
            raise ValueError("not_single_label")
        if labels[0].casefold() not in {v.casefold() for v in row["candidate_answers"]}:
            raise ValueError("unknown_label")
        return candidate(dataset, row["q_type"], f"spartun_train_{Path(page).stem}_{i}",
                         row["story"], row["question"], labels[0])
    if dataset == PROOFWRITER:
        # Source item identifies the world. Multiple questions have distinct
        # upstream row indices but share this exclusion key.
        return candidate(dataset, "proof", row["id"], row["theory"], row["question"],
                         row["answer"], index=i)
    if dataset == TRACIE:
        return candidate(dataset, "temporal", f"tracie_train_{i}",
                         row["premise"], row["hypothesis"], row["answer"])
    if dataset == BABI and row["task"] in BABI_TASKS:
        return candidate(dataset, str(row["task"]), f"babi_task{row['task']}_train_{i}",
                         row["passage"], row["question"], row["answer"])
    raise ValueError("unsupported_source")


def records(dataset, page, data):
    if dataset in (BABI, TRACIE):
        import pyarrow.parquet as pq
        table = pq.ParquetFile(BytesIO(data)).read(use_threads=False)
        for i, row in enumerate(table.to_pylist()):
            if dataset != BABI or row["task"] in BABI_TASKS:
                yield i, row
    elif dataset == NLGRAPH:
        yield from json.loads(data).items()
    else:
        for wrapper in json.loads(data):
            if wrapper["truncated_cells"]:
                raise ValueError("Truncated cell in " + page)
            yield wrapper["row_idx"], wrapper["row"]


def group_prefixes(rows):
    # bAbI releases several questions at successive stages of a story. Group
    # with the shortest observed complete-line prefix, never a text fragment.
    passages = {r["turns"][0]["say"]: r["group"] for r in rows}
    for row in rows:
        prefix = ""
        for line in row["turns"][0]["say"].splitlines(keepends=True):
            prefix += line
            if prefix in passages:
                row["group"] = passages[prefix]
                break


def extract(manifest, dataset, cache_dir=None):
    source, = [s for s in manifest["sources"] if s["id"] == dataset]
    if not manifest["strictTrainOnly"] or source["split"] != "train" or dataset not in DATASETS:
        raise ValueError("Expected a pinned training source")
    rejected = Counter()
    rows = []
    for key, entry in sorted(manifest["localFileHashes"].items()):
        name, _, page = key.partition(":")
        if name != dataset:
            continue
        if not (page == "train" or page.endswith("_train") or "_train_" in page):
            raise ValueError("Unexpected split in " + key)
        path = Path(entry["path"])
        data = (cache_dir / path.name if cache_dir else path).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("SHA-256 mismatch for " + key)
        for index, record in records(dataset, page, data):
            try:
                item = from_record(dataset, page, index, record)
            except ValueError as exc:
                rejected[str(exc)] += 1
                continue
            rows.append(item)
    if len(rows) + sum(rejected.values()) != source["rawScanned"] or not rows:
        raise ValueError("Unexpected train count for " + dataset)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate candidate ID for " + dataset)
    if dataset == BABI:
        group_prefixes(rows)
    # Check all identical inputs together before emitting any conflicting labels.
    answers = {}
    for row in rows:
        key = tuple(t["say"] for t in row["turns"])
        if answers.setdefault(key, row["answer"]) != row["answer"]:
            raise ValueError("Conflicting labels for identical inputs in " + dataset)
    return rows, {
        "sourceDataset": dataset, "split": "train", "license": source["license"],
        "read": source["rawScanned"], "candidates": len(rows), "distinctInputs": len(answers),
        "groups": len({row["group"] for row in rows}), "rejected": rejected,
        "tasks": Counter(row["sourceTask"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, action="append", help="Repeat for a subset")
    parser.add_argument("--cache-dir", type=Path, help="Relocated copies of the same train files")
    args = parser.parse_args()
    path = workspace_root() / "sop-llm-dataset/datasets/common/simulation/batches" / SOURCE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    batches = [extract(manifest, name, args.cache_dir) for name in dict.fromkeys(args.dataset or DATASETS)]
    for rows, summary in batches:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
        print(json.dumps(summary), file=sys.stderr)


if __name__ == "__main__":
    main()
