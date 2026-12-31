"""Synthetic fixtures only for the ToMi train adapter."""

import hashlib
import importlib.util
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile
import unittest


path = Path(__file__).resolve().parents[1] / "training/data/extract-circuit-memory.py"
spec = importlib.util.spec_from_file_location("memory", path)
memory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory)


class MemoryCandidates(unittest.TestCase):
    def test_group_excludes_questions_and_preserves_order_and_original_text(self):
        first = "1 A_blue is here.\n2 Another line"
        second = "1 Another line\n2 A_blue is here."
        raw = (first + "\n3 Where?\tA_blue\t1\n" + second + "\n3 Why?\tOther\t2\n"
               + first + "\n3 Does A_blue stay?\tYes\t2")
        a, b, c = list(memory.candidates(raw))
        self.assertEqual(a["turns"], [{"say": "A_blue is here.\nAnother line"}, {"say": "Where?"}])
        self.assertEqual(a["answer"], "A_blue")
        self.assertEqual(c["turns"][1]["say"], "Does A_blue stay?")
        self.assertEqual(c["sourceItemId"], "tomi_fb_all_train_2")
        self.assertEqual(a["group"], c["group"])
        self.assertNotEqual(a["group"], b["group"])

    def test_reject_partial_or_malformed_stories(self):
        for raw in ("", "1 Fact.", "1 Missing?\tAnswer\t1", "1 Fact.\n2 Question?\t\t1",
                    "1 Fact.\n3 Question?\tAnswer\t1", "1 Fact.\n2 Question?\tAnswer"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                list(memory.candidates(raw))

    def test_train_source_integrity_and_member_selection(self):
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr(memory.MEMBER, "1 Place.\n2 Where?\tPlace\t1\n")
            archive.writestr("irrelevant.txt", "not a story")
        blob = data.getvalue()
        fake = Mock()
        fake.read_bytes.return_value = blob
        entry = {"sha256": hashlib.sha256(blob).hexdigest()}
        source = {"id": memory.DATASET, "rawScanned": 1, "split": "train"}
        manifest = {"strictTrainOnly": True, "sources": [source],
                    "localFileHashes": {memory.DATASET + ":fb_all_train": entry}}
        _, rows = memory.read_train(manifest, fake)
        self.assertEqual(len(rows), 1)
        source["rawScanned"] = 2
        with self.assertRaisesRegex(ValueError, "row count"):
            memory.read_train(manifest, fake)
        entry["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            memory.read_train(manifest, fake)
        source["split"] = "other"
        with self.assertRaisesRegex(ValueError, "train-only"):
            memory.read_train(manifest, fake)


if __name__ == "__main__":
    unittest.main()
