#!/usr/bin/env python3
"""Stream ToMi training questions and verbatim answers from the pinned v7 source.

Only the two turns are inputs. A group is the SHA-256 of the ordered setup,
excluding record numbers and all question fields. This groups the different
questions about an identical story, even in non-adjacent rows. It does not
establish independence between stories differing in names, distractors or order.
Apply overlap checks and split entire groups downstream, before any augmentation.
"""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile


DATASET = "facebookresearch/ToMi"
SOURCE = "vsallm-public-train-v7/sources.json"
MEMBER = "tomi_balanced_story_types/fb_all_train.txt"


def workspace_root():
    if os.environ.get("SOPWORLDS_ROOT"):
        return Path(os.environ["SOPWORLDS_ROOT"])
    return next(p for p in Path(__file__).resolve().parents if (p / "sop-llm-dataset").is_dir())


def candidates(text):
    setup = []
    index = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        ordinal, separator, content = line.partition(" ")
        if ordinal != str(len(setup) + 1) or not separator or not content.strip():
            raise ValueError(f"Unexpected story numbering or empty text at line {line_number}")
        if "\t" not in content:
            setup.append(content)
            continue
        fields = content.split("\t")
        if not setup or len(fields) != 3 or not fields[0].strip() or not fields[1].strip():
            raise ValueError(f"Invalid question record at line {line_number}")
        question, answer, _ = fields
        story = "\n".join(setup)
        yield {
            "id": f"v7-tomi-{index:05d}",
            "sourceDataset": DATASET,
            "sourceItemId": f"tomi_fb_all_train_{index}",
            "group": hashlib.sha256(story.encode("utf-8")).hexdigest(),
            "turns": [{"say": story}, {"say": question}],
            "answer": answer,
        }
        setup = []
        index += 1
    if setup or not index:
        raise ValueError("Empty or unfinished story collection")


def read_train(manifest, path=None):
    source, = [s for s in manifest["sources"] if s["id"] == DATASET]
    if not manifest["strictTrainOnly"] or source["split"] != "train":
        raise ValueError("Expected a train-only ToMi source")
    entry = manifest["localFileHashes"][DATASET + ":fb_all_train"]
    data = (path or Path(entry["path"])).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("ToMi archive SHA-256 mismatch")
    with ZipFile(BytesIO(data)) as archive:
        if archive.namelist().count(MEMBER) != 1:
            raise ValueError("Expected a single ToMi train member")
        rows = list(candidates(archive.read(MEMBER).decode("utf-8")))
    if len(rows) != source["rawScanned"]:
        raise ValueError("Unexpected ToMi train row count")
    return source, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="A relocated copy of the same verified ZIP")
    path = workspace_root() / "sop-llm-dataset/datasets/common/simulation/batches" / SOURCE
    source, rows = read_train(json.loads(path.read_text(encoding="utf-8")), parser.parse_args().source)
    counts = Counter(row["group"] for row in rows)
    for row in rows:
        print(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    print(json.dumps({
        "sourceDataset": DATASET, "split": source["split"], "license": source["license"],
        "candidates": len(rows), "stories": len(counts), "questionsPerStory": Counter(counts.values()),
    }), file=sys.stderr)


if __name__ == "__main__":
    main()
