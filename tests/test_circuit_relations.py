"""Synthetic adapter checks. They require neither a model nor source data."""

import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch


path = Path(__file__).resolve().parents[1] / "training/data/extract-circuit-relations.py"
spec = importlib.util.spec_from_file_location("relations", path)
relations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relations)


class RelationCandidates(unittest.TestCase):
    def test_graph_tasks_share_setup_group_and_reconstruct_full_input(self):
        setup = "set=(A,B)\n"
        items = []
        for task, suffix, label in (
            ("edge_existence", "Q: first?\nA: ", "No."),
            ("reachability", "Q: second?\nA: ", "Yes."),
            ("shortest_path", "Q: third?\nA: ", "3."),
        ):
            page = f"hf_baharef_GraphQA_{task}_zero_shot_train_0_100.json"
            row = {"question": setup + suffix, "task_description": suffix, "answer": label}
            item = relations.from_record(relations.GRAPHQA, page, 7, row)
            self.assertEqual(item["turns"], [{"say": setup}, {"say": suffix}])
            self.assertEqual(item["answer"], label)
            items.append(item)
        self.assertEqual(len({item["id"] for item in items}), 3)
        self.assertEqual(len({item["group"] for item in items}), 1)
        with self.assertRaisesRegex(ValueError, "non_numeric"):
            relations.from_record(relations.GRAPHQA, page, 7, dict(row, answer="No path."))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            relations.from_record(relations.GRAPHQA, page, 7, dict(row, task_description="different"))

    def test_nlgraph_boundary_is_explicit_and_label_is_opaque(self):
        row = {"question": "Description\n(1,2)\nQ: Which?\nA:", "answer": "Raw value"}
        item = relations.from_record(relations.NLGRAPH, "connectivity_train", 4, row)
        self.assertEqual("".join(t["say"] for t in item["turns"]), row["question"])
        self.assertEqual(item["answer"], row["answer"])
        with self.assertRaisesRegex(ValueError, "boundary"):
            relations.graph_question(dict(row, question="No boundary"))
        with self.assertRaisesRegex(ValueError, "boundary"):
            relations.graph_question(dict(row, question="X\nQ: Y\nQ: Z"))
        with self.assertRaisesRegex(ValueError, "free_form"):
            relations.from_record(relations.NLGRAPH, "shortest_path_train", 4, row)

    def test_explicit_spatial_fields_and_single_target(self):
        row = {"story": " World.\n", "question": " Which?", "q_type": "FR",
               "candidate_answers": ["a", "b"], "answer": ["A"]}
        item = relations.from_record(relations.SPARTUN, "sample.json", 12, row)
        self.assertEqual(item["answer"], "A")
        self.assertEqual(item["turns"], [{"say": " World.\n"}, {"say": " Which?"}])
        other = relations.from_record(relations.STEPGAME, "sample.json", 13, dict(row, label="b"))
        self.assertEqual(other["answer"], "b")
        for bad in ([], ["A", "B"], ["outside"]):
            with self.assertRaises(ValueError):
                relations.from_record(relations.SPARTUN, "sample.json", 12, dict(row, answer=bad))

    def test_unknown_and_non_entailment_remain_distinct(self):
        row = {"id": "test", "theory": "P", "question": "Q", "answer": "Unknown",
               "allProofs": "never an input"}
        a = relations.from_record(relations.PROOFWRITER, "p", 3, row)
        b = relations.from_record(relations.PROOFWRITER, "p", 4, dict(row, question="R"))
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(a["group"], b["group"])
        self.assertEqual(a["sourceItemId"], b["sourceItemId"])
        self.assertEqual(a["answer"], "Unknown")
        self.assertNotIn("never an input", json.dumps(a))
        tracie = relations.from_record(relations.TRACIE, "train", 4, {
            "premise": "P", "hypothesis": "Q", "answer": "not-entailment"})
        self.assertEqual(tracie["answer"], "not-entailment")

    def test_babi_groups_successive_observed_prefixes_without_changing_turns(self):
        rows = [relations.from_record(relations.BABI, "train", i, {
            "task": 17, "passage": passage, "question": "Y?", "answer": "yes"})
            for i, passage in enumerate(("A\nB\nC\n", "A\nB\n", "A\nBD\n"))]
        relations.group_prefixes(rows)
        self.assertEqual(rows[0]["group"], rows[1]["group"])
        self.assertNotEqual(rows[0]["group"], rows[2]["group"])
        self.assertEqual(rows[0]["turns"][0]["say"], "A\nB\nC\n")

    def test_reject_wrong_hash_nontrain_and_conflicting_answers(self):
        payload = json.dumps({str(i): {"question": "W\nQ: P?", "answer": label}
                              for i, label in enumerate(("Yes.", "No."))}).encode()
        entry = {"path": "synthetic", "sha256": hashlib.sha256(payload).hexdigest()}
        source = {"id": relations.NLGRAPH, "license": "fixture", "rawScanned": 2, "split": "train"}
        manifest = {"strictTrainOnly": True, "sources": [source],
                    "localFileHashes": {relations.NLGRAPH + ":connectivity_train": entry}}
        with patch.object(Path, "read_bytes", return_value=payload):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                relations.extract(manifest, relations.NLGRAPH)
            entry["sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                relations.extract(manifest, relations.NLGRAPH)
            source["split"] = "validation"
            with self.assertRaisesRegex(ValueError, "pinned training"):
                relations.extract(manifest, relations.NLGRAPH)


if __name__ == "__main__":
    unittest.main()
