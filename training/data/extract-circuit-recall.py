#!/usr/bin/env python3
"""Read pinned dialogue train sources, without replay or utterance parsing.

Recall requires a real request, a previously spoken slot span, and a matching
answer in the next system turn. Updates are separate partial supervision of
state changes, including replacements. Only speaker-tagged turns are inputs.
Most slot labels have no annotated span or no real follow-up question. Never
invent one. PersonaChat does not identify which fact a question requests.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tarfile


SOURCE = "vsallm-public-train-v7/sources.json"
SGD = "dstc8-schema-guided-dialogue"
MW = "MultiWOZ_2.2"


def workspace_root():
    if os.environ.get("SOPWORLDS_ROOT"):
        return Path(os.environ["SOPWORLDS_ROOT"])
    return next(p for p in Path(__file__).resolve().parents if (p / "sop-llm-dataset").is_dir())


def dialogues(manifest, dataset, cache_dir=None):
    source, = [s for s in manifest["sources"] if s["id"] == dataset]
    if not manifest["strictTrainOnly"] or source["split"] != "train" or dataset not in (SGD, MW):
        raise ValueError("Expected a pinned dialogue training source")
    seen = set()
    for key, entry in sorted(manifest["localFileHashes"].items()):
        name, _, page = key.partition(":")
        if name != dataset:
            continue
        if page != "train" and not page.startswith("multiwoz22_train_"):
            raise ValueError("Unexpected dialogue split")
        path = Path(entry["path"])
        data = (cache_dir / path.name if cache_dir else path).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("SHA-256 mismatch for " + key)
        if dataset == MW:
            pages = [json.loads(data)]
        else:
            # Stream only the original train member files, never extract them.
            pages = sgd_pages(data)
        for page_rows in pages:
            for record in page_rows:
                did = record["dialogue_id"]
                if not did or did in seen:
                    raise ValueError("Missing or duplicate dialogue ID")
                seen.add(did)
                yield record
    if len(seen) != source["rawScanned"]:
        raise ValueError("Unexpected train count for " + dataset)


def sgd_pages(data):
    with tarfile.open(fileobj=BytesIO(data), mode="r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if (member.isfile() and len(path.parts) == 3 and path.parent.name == "train"
                    and path.name.startswith("dialogues_") and path.suffix == ".json"):
                yield json.load(archive.extractfile(member))


def single(values):
    if isinstance(values, list) and len(values) == 1 and isinstance(values[0], str) and values[0].strip():
        return values[0]
    return None


def spans(turn, index, frame):
    """Use only declared character ranges. Reject ambiguous or copied slots."""
    positions = defaultdict(list)
    for slot in frame["slots"]:
        positions[slot["slot"]].append(slot)
    for name, items in positions.items():
        if len(items) != 1:
            continue
        s = items[0]
        start, end = s.get("start"), s.get("exclusive_end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(turn["utterance"]):
            continue
        text = turn["utterance"][start:end]
        if not text.strip() or s.get("value", text) != text:
            continue
        yield name, {"turn": index, "start": start, "exclusiveEnd": end, "value": text}


def explicit_action(turn, key, act, values):
    actions = [a for f in turn["frames"] if f["service"] == key[0]
               for a in f["actions"] if a["slot"] == key[1]]
    return len(actions) == 1 and actions[0]["act"] == act and actions[0]["values"] == values


def row(dataset, dialogue, task, last):
    prefix = "sgd_train_" if dataset == SGD else "multiwoz22_train_"
    source_id = prefix + dialogue["dialogue_id"]
    return {
        "id": f"{task}-{source_id}-{last}", "sourceDataset": dataset,
        "sourceItemId": source_id, "sourceTask": task,
        "group": hashlib.sha256(source_id.encode("utf-8")).hexdigest(),
        "turns": [{"say": t["utterance"], "speaker": t["speaker"]}
                  for t in dialogue["turns"][:last + 1]],
    }


def state_updates(dataset, dialogue):
    """Link each replacement to the last continuously active user span."""
    active = {}
    updates = []
    for i, turn in enumerate(dialogue["turns"]):
        if turn["speaker"] != "USER":
            continue
        for frame in turn["frames"]:
            service = frame["service"]
            state = frame["state"]["slot_values"]
            visible = dict(spans(turn, i, frame))
            prior = active.get(service, {})
            current = {}
            for slot, values in state.items():
                value = single(values)
                if value is None:
                    continue
                previous = prior.get(slot)
                if previous and previous["value"].casefold() == value.casefold():
                    current[slot] = previous
                    continue
                span = visible.get(slot)
                if not span or span["value"].casefold() != value.casefold():
                    continue
                if dataset == SGD and not explicit_action(turn, (service, slot), "INFORM", [span["value"]]):
                    continue
                update = {"service": service, "slot": slot, **span}
                if previous:
                    update["previous"] = previous
                current[slot] = span
                updates.append(update)
            active[service] = current
    if len(updates) >= 2:
        yield {**row(dataset, dialogue, "updates", updates[-1]["turn"]), "updates": updates}


def recall(dataset, dialogue):
    """The next system answer verifies the label but is never shown."""
    history = {}
    turns = dialogue["turns"]
    for i, turn in enumerate(turns):
        frames = turn["frames"]
        requests = [(f["service"], s) for f in frames
                    for s in f.get("state", {}).get("requested_slots", [])]
        if turn["speaker"] == "USER" and len(requests) == 1 and i + 1 < len(turns):
            key, = requests
            answer_turn = turns[i + 1]
            support = history.get(key)
            echoed = any(f["service"] == key[0] and s["slot"] == key[1]
                         for f in frames for s in f["slots"])
            if support and not echoed and answer_turn["speaker"] == "SYSTEM":
                results = [span for f in answer_turn["frames"] if f["service"] == key[0]
                           for name, span in spans(answer_turn, i + 1, f) if name == key[1]]
                if (len(results) == 1 and results[0]["value"].casefold() == support["value"].casefold()
                        and (dataset != SGD or (
                            explicit_action(turns[support["turn"]], key, "INFORM", [support["value"]])
                            and explicit_action(turn, key, "REQUEST", [])
                            and explicit_action(answer_turn, key, "INFORM", [results[0]["value"]])))):
                    yield {**row(dataset, dialogue, "recall", i), "answer": support["value"],
                           "support": {"service": key[0], "slot": key[1], **support}}
        for f in frames:
            service = f["service"]
            # Last mention controls availability. A new ambiguous value must
            # invalidate a prior one, even when the new value lacks a span.
            for item in [*f["slots"], *f["actions"]]:
                if item.get("values") or "act" not in item:
                    history.pop((service, item["slot"]), None)
            for name, span in spans(turn, i, f):
                history[service, name] = span


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("recall", "updates"), default="recall")
    parser.add_argument("--dataset", choices=(MW, SGD), action="append")
    parser.add_argument("--cache-dir", type=Path, help="Relocated copies of the pinned train files")
    args = parser.parse_args()
    path = workspace_root() / "sop-llm-dataset/datasets/common/simulation/batches" / SOURCE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    extract = recall if args.mode == "recall" else state_updates
    for dataset in dict.fromkeys(args.dataset or (MW, SGD)):
        counts = Counter()
        for dialogue in dialogues(manifest, dataset, args.cache_dir):
            counts["read"] += 1
            candidates = list(extract(dataset, dialogue))
            counts["groups"] += bool(candidates)
            for item in candidates:
                counts["candidates"] += 1
                if "support" in item:
                    counts["support_" + item["turns"][item["support"]["turn"]]["speaker"]] += 1
                counts["updates"] += len(item.get("updates", []))
                counts["replacements"] += sum("previous" in u for u in item.get("updates", []))
                print(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
        print(json.dumps({"sourceDataset": dataset, "mode": args.mode, **counts}), file=sys.stderr)


if __name__ == "__main__":
    main()
