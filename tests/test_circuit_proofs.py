"""Synthetic checks for the offline ProofWriter annotation adapter."""

import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).resolve().parents[1] / "training/data/extract-circuit-proofs.py"
spec = importlib.util.spec_from_file_location("proofs", path)
proofs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proofs)


def world(annotation, depth=1):
    return {
        "id": "synthetic", "config": "synthetic", "theory": "Unchanged input.",
        "NFact": 2, "NRule": 2, "maxD": depth, "allProofs": annotation,
    }


DIRECT = "@0: A.[(triple1)] B.[(triple2)]"


class ProofCandidates(unittest.TestCase):
    def test_alternatives_and_exact_intermediate_premises(self):
        source = world(
            DIRECT + " @1: C.[(((triple2 triple1) -> rule1) OR ((triple1) -> rule2))]"
            " @2: D.[(((((triple1) -> rule2) triple2) -> rule1))]", depth=2)
        item = proofs.candidate(source, "fixture")
        first, second = item["targets"]
        self.assertEqual(first["conclusion"], "C.")
        self.assertEqual(first["supports"], [
            {"id": "step1", "ruleIndex": 1, "premises": ["triple2", "triple1"]},
            {"id": "step2", "ruleIndex": 2, "premises": ["triple1"]},
        ])
        self.assertEqual(second["supports"][0]["premises"], ["step2", "triple2"])

    def test_direct_fact_can_also_be_derived(self):
        source = world("@0: A.[(triple1 OR ((triple2) -> rule1))] B.[(triple2)]", depth=0)
        item = proofs.candidate(source, "fixture")
        self.assertEqual(item["directFacts"][0], {"id": "triple1", "conclusion": "A."})
        self.assertEqual(item["targets"][0]["conclusion"], "A.")
        self.assertEqual(item["targets"][0]["supports"][0]["premises"], ["triple2"])

    def test_future_question_cannot_change_a_world(self):
        source = world(DIRECT, depth=0)
        item = proofs.candidate(source, "fixture")
        self.assertEqual(item["say"], source["theory"])
        self.assertEqual(item["targets"], [])
        self.assertEqual(item, proofs.candidate(
            dict(source, question="Future?", answer="False", QDep=5), "fixture"))

    def test_malformed_or_ambiguous_proofs_are_rejected(self):
        for annotation in (
            "@0: A.[(triple1)] B.[(triple1)] @1: C.[(((triple1) -> rule1))]",
            DIRECT + " @1: C.[(((triple3) -> rule1))]",
            DIRECT + " @1: C.[(((triple1) -> rule3))]",
            DIRECT + " @1: C.[(((triple1) -> rule1))] D.[(((triple1) -> rule1))]",
            DIRECT + " @1: C.[(((((triple2) -> rule2)) -> rule1))]",
            DIRECT + " @1: C.[(((triple1) -> rule1)garbage)]",
        ):
            with self.subTest(annotation=annotation):
                with self.assertRaises(ValueError):
                    proofs.candidate(world(annotation), "fixture")


if __name__ == "__main__":
    unittest.main()
