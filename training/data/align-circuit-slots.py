#!/usr/bin/env python3
"""Offline, partial labels for the correction rows already in dialogue-v1.

The last question in that batch was paired with the statements by a legacy
data generator. Matching its answer to an upstream state field identifies
the intended label, not the meaning of the question. No legacy inference,
system utterance or question wording is consulted for the alignment.
"""

from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


path = Path(__file__).with_name("extract-circuit-recall.py")
spec = importlib.util.spec_from_file_location("recall_source", path)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
PREFIX = {reader.SGD: "sgd_train_", reader.MW: "multiwoz22_train_"}


def parent(dataset, source_id):
    key = json.dumps([dataset, source_id], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(key.encode()).hexdigest()


def load_rows(batches):
    directory = batches / "vsaLLM/vsaLLM/dialogue-v1"
    name = "fit/train.jsonl.gz"
    meta = json.loads((directory / "manifest.json").read_bytes())["files"][name]
    data = (directory / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError("Incorrect dialogue-v1 source digest")
    lines = gzip.decompress(data).splitlines()
    if len(lines) != meta["rows"]:
        raise ValueError("Incorrect dialogue-v1 row count")
    selected = {}
    for line in lines:
        row = json.loads(line)
        dataset = row["sourceDataset"]
        if dataset not in PREFIX:
            continue
        source_id = row["sourceItemId"]
        group = parent(dataset, source_id)
        split = "train" if int(group[:8], 16) % 5 else "held"
        if (not source_id.startswith(PREFIX[dataset]) or row["group"] != group or row["split"] != split
                or row["action"] != "recall" or (dataset, source_id) in selected):
            raise ValueError("Inconsistent source identity, split or action")
        selected[dataset, source_id] = row
    return selected


def paths_for(statements, turns, start=0):
    """All ordered exact matches. Mask the entire final question upstream."""
    if not statements:
        yield ()
        return
    for i in range(start, len(turns)):
        turn = turns[i]
        if turn["speaker"] == "USER" and turn["utterance"] == statements[0]["say"]:
            for suffix in paths_for(statements[1:], turns, i + 1):
                yield (i, *suffix)


def utf16_span(turn, index, span):
    text = turn["utterance"]
    start, end = span["start"], span["exclusiveEnd"]
    if text[start:end] != span["value"]:
        raise ValueError("Invalid source offset")
    return {"turn": index, "start": len(text[:start].encode("utf-16-le")) // 2,
            "exclusiveEnd": len(text[:end].encode("utf-16-le")) // 2, "value": span["value"]}


def project(dataset, turns, indices, target):
    """Track continuous evidence through any omitted source user turns.

    Only selected user spans can contribute labels. A hidden change, copied
    slot or lost annotation cannot support a projected replacement link.
    """
    positions = {i: j for j, i in enumerate(indices)}
    active = {}
    seen = set()
    updates = []
    for i, turn in enumerate(turns[:indices[-1] + 1]):
        if turn["speaker"] != "USER":
            continue
        services = set()
        for frame in turn["frames"]:
            service = frame["service"]
            if service in services:
                raise ValueError("Ambiguous source frames for one service")
            services.add(service)
            prior = active.get(service, {})
            current = {}
            visible = dict(reader.spans(turn, i, frame)) if i in positions else {}
            for slot, values in frame["state"]["slot_values"].items():
                value = reader.single(values)
                if value is None:
                    continue
                key = service, slot
                previous = prior.get(slot)
                if previous and previous["value"].casefold() == value.casefold():
                    current[slot] = previous
                    continue
                if previous is None and key in seen:
                    # An earlier label at this key is no longer continuously
                    # supported. Never invent a correction across the gap.
                    continue
                span = visible.get(slot)
                if not span or span["value"].casefold() != value.casefold():
                    continue
                if dataset == reader.SGD and not reader.explicit_action(turn, key, "INFORM", [span["value"]]):
                    continue
                evidence = utf16_span(turn, positions[i], span)
                update = {"service": service, "slot": slot, **evidence}
                if previous:
                    update["previous"] = previous
                seen.add(key)
                current[slot] = evidence
                updates.append(update)
            active[service] = current
    service, slot = target
    return updates, active.get(service, {}).get(slot)


def align(row, dialogue):
    dataset = row["sourceDataset"]
    if row["sourceItemId"] != PREFIX[dataset] + dialogue["dialogue_id"]:
        raise ValueError("Unexpected upstream parent")
    if len(row["turns"]) < 2 or not row["answer"].strip():
        raise ValueError("Expected statements and one answered question")
    turns = dialogue["turns"]
    paths = list(paths_for(row["turns"][:-1], turns))
    if not paths:
        return None, "missing-statements"
    # Match the supplied answer only to a final frame value. Do not search
    # the utterances for that value or use it to choose a statement span.
    keys = defaultdict(list)
    answer = row["answer"].casefold()
    for indices in paths:
        for frame in turns[indices[-1]]["frames"]:
            for slot, values in frame["state"]["slot_values"].items():
                if any(v.casefold() == answer for v in values):
                    keys[frame["service"], slot].append((indices, len(values)))
    if len(keys) != 1:
        return None, "ambiguous-target" if keys else "missing-target"
    key, = keys
    aligned = None
    provenance = []
    for indices, count in keys[key]:
        updates, support = project(dataset, turns, indices, key)
        candidate = (updates, support, count)
        if aligned is not None and aligned != candidate:
            return None, "ambiguous-statements"
        aligned = candidate
        provenance.append(list(indices))
    updates, support, count = aligned
    service, slot = key
    return {
        **{name: row[name] for name in ("id", "group", "split", "sourceDataset", "sourceItemId",
                                        "action", "answer")},
        "turns": [{"say": t["say"]} for t in row["turns"]],
        "updates": updates, "target": {"service": service, "slot": slot},
        "support": support, "targetValueCount": count, "sourceTurnPaths": provenance,
    }, None


def main():
    batches = reader.workspace_root() / "sop-llm-dataset/datasets/common/simulation/batches"
    manifest = json.loads((batches / reader.SOURCE).read_bytes())
    selected = load_rows(batches)
    counts = defaultdict(Counter)
    accepted = {}
    for dataset, prefix in PREFIX.items():
        # Consume each complete iterator so the pinned train count is checked.
        for dialogue in reader.dialogues(manifest, dataset):
            row = selected.get((dataset, prefix + dialogue["dialogue_id"]))
            if row is None:
                continue
            stats = counts[dataset, row["split"]]
            stats["offered"] += 1
            item, reason = align(row, dialogue)
            if reason:
                stats[reason] += 1
                continue
            stats["aligned"] += 1
            stats["multiValueTargets"] += item["targetValueCount"] > 1
            stats["withSupport"] += item["support"] is not None
            stats["updates"] += len(item["updates"])
            stats["replacements"] += sum("previous" in u for u in item["updates"])
            stats["everyStatementLabeled"] += len({u["turn"] for u in item["updates"]}) == len(item["turns"]) - 1
            accepted[row["group"]] = item
    if sum(s["offered"] for s in counts.values()) != len(selected):
        raise ValueError("Some dialogue-v1 parents were not found in the pinned train sources")
    for row in selected.values():
        item = accepted.get(row["group"])
        if item:
            print(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    for (dataset, split), stats in sorted(counts.items()):
        print(json.dumps({"sourceDataset": dataset, "split": split, **stats}), file=sys.stderr)


if __name__ == "__main__":
    main()
