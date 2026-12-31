#!/usr/bin/env python3
"""Stream ProofWriter train candidates, one record per world, from pinned v7 pages.

Only "say" is visible to Reading. Treat all other fields as offline provenance
or supervision. Neither questions nor answers enter this adapter's decisions.
Supports refer to source triples or exact alternative proof steps in the same
world. Rule indices are one-based source IDs, never sentence positions.
Grounding, overlap checks, split assignment and admission are downstream.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys


DATASET = "tasksource/proofwriter"
SOURCE = "vsallm-public-train-v7/sources.json"
WORLD_FIELDS = ("id", "config", "theory", "NFact", "NRule", "maxD", "allProofs")


def workspace_root():
    if os.environ.get("SOPWORLDS_ROOT"):
        return Path(os.environ["SOPWORLDS_ROOT"])
    return next(p for p in Path(__file__).resolve().parents if (p / "sop-llm-dataset").is_dir())


def load_worlds(cache_dir):
    batches = workspace_root() / "sop-llm-dataset/datasets/common/simulation/batches"
    manifest = json.loads((batches / SOURCE).read_text(encoding="utf-8"))
    source, = [s for s in manifest["sources"] if s["id"] == DATASET]
    if not manifest["strictTrainOnly"] or source["split"] != "train":
        raise ValueError("Expected a train-only source")
    worlds = {}
    count = 0
    for key, spec in sorted(manifest["localFileHashes"].items()):
        if not key.startswith(DATASET + ":"):
            continue
        name = key.removeprefix(DATASET + ":")
        if not re.fullmatch(r"hf_tasksource_proofwriter_default_train_\d+_\d+\.json", name):
            raise ValueError("Unexpected ProofWriter page in " + SOURCE)
        path = cache_dir / name if cache_dir else Path(spec["path"])
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError("Train page SHA-256 mismatch for " + name)
        for wrapper in json.loads(data):
            world = {k: wrapper["row"][k] for k in WORLD_FIELDS}
            if worlds.setdefault(world["id"], world) != world:
                raise ValueError("Conflicting annotations for world " + world["id"])
            count += 1
    if not worlds or count != source["rawScanned"]:
        raise ValueError("Unexpected ProofWriter train row count")
    return source, worlds


def parse_proof(text, rule_count):
    """Parse the formal tree grammar tripleN | ((tree ...) -> ruleN)."""
    pos = 0

    def take(token):
        nonlocal pos
        if not text.startswith(token, pos):
            raise ValueError("malformed_proof")
        pos += len(token)

    def tree():
        nonlocal pos
        triple = re.match(r"triple[1-9]\d*", text[pos:])
        if triple:
            pos += triple.end()
            return triple[0]
        take("((")
        premises = [tree()]
        while text.startswith(" ", pos):
            take(" ")
            premises.append(tree())
        take(") -> rule")
        index = re.match(r"[1-9]\d*", text[pos:])
        if not index or int(index[0]) > rule_count:
            raise ValueError("invalid_rule_index")
        pos += index.end()
        take(")")
        return int(index[0]), tuple(premises)

    result = tree()
    if pos != len(text):
        raise ValueError("trailing_proof_data")
    return result


def annotations(world):
    """Decode only allProofs delimiters. Keep conclusion labels opaque."""
    raw = world["allProofs"]
    pos = 0
    depth = -1
    while pos < len(raw):
        entry = re.match(r"(?:@(\d+): )?([^@\[\]]+)\[\(([^\[\]]+)\)\](?: |$)", raw[pos:])
        if not entry:
            raise ValueError("malformed_annotation")
        if entry[1] is not None:
            depth = int(entry[1])
        if depth < 0:
            raise ValueError("missing_depth")
        yield entry[2], depth, [parse_proof(t, world["NRule"]) for t in entry[3].split(" OR ")]
        pos += entry.end()
    if depth != world["maxD"]:
        raise ValueError("depth_mismatch")


def candidate(world, license_id):
    if not world["id"] or not world["theory"].strip():
        raise ValueError("missing_world")
    direct = {}
    steps = {}
    claims = {}
    for claim, depth, proofs in annotations(world):
        if claim in claims:
            raise ValueError("duplicate_conclusion")
        claims[claim] = proofs
        for proof in proofs:
            if isinstance(proof, str):
                if proof in direct or depth != 0:
                    raise ValueError("ambiguous_triple")
                direct[proof] = claim
            else:
                if proof in steps:
                    raise ValueError("ambiguous_proof")
                steps[proof] = f"step{len(steps) + 1}"
    ids = [f"triple{i}" for i in range(1, world["NFact"] + 1)]
    if set(direct) != set(ids):
        raise ValueError("incomplete_triples")

    def reference(proof):
        if isinstance(proof, str) and proof in direct:
            return proof
        if proof in steps:
            return steps[proof]
        raise ValueError("unresolved_premise")

    targets = []
    for claim, proofs in claims.items():
        supports = [
            {"id": steps[p], "ruleIndex": p[0], "premises": [reference(q) for q in p[1]]}
            for p in proofs if not isinstance(p, str)
        ]
        if supports:
            targets.append({"conclusion": claim, "supports": supports})
    return {
        "id": "v7-pw-world-" + world["id"],
        "sourceDataset": DATASET, "sourceItemId": world["id"],
        "sourceSplit": "train", "sourceLicense": license_id, "sourceConfig": world["config"],
        "say": world["theory"], "ruleCount": world["NRule"],
        "directFacts": [{"id": name, "conclusion": direct[name]} for name in ids],
        "targets": targets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, help="Relocated copies of the same pinned train pages")
    source, worlds = load_worlds(parser.parse_args().cache_dir)
    rejected = Counter()
    counts = Counter()
    for world in worlds.values():
        try:
            item = candidate(world, source["license"])
        except ValueError as exc:
            rejected[str(exc)] += 1
            continue
        counts["accepted"] += 1
        counts["directFacts"] += len(item["directFacts"])
        counts["targets"] += len(item["targets"])
        counts["supports"] += sum(len(t["supports"]) for t in item["targets"])
        print(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    print(json.dumps({
        "sourceDataset": DATASET, "split": "train", "read": source["rawScanned"],
        "worlds": len(worlds), **counts, "rejected": rejected,
    }), file=sys.stderr)


if __name__ == "__main__":
    main()
