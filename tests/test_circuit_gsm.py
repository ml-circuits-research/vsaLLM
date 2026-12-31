"""Synthetic fixtures for the GSM8K training adapter. No upstream examples."""

from collections import Counter
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock


path = Path(__file__).resolve().parents[1] / "training/data/extract-circuit-gsm.py"
spec = importlib.util.spec_from_file_location("gsm", path)
gsm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gsm)


def example(question, annotation, inputs, counts=None):
    numbers = {"explicit": inputs, "possible": inputs}
    return gsm.candidate({"question": question, "answer": annotation}, 42, numbers, counts)


class GsmCandidates(unittest.TestCase):
    def test_reference_order_repeated_inputs_and_untouched_question(self):
        text = " 12, 12, 4 and 3?\n"
        counts = Counter()
        x = example(text, "Unused prose 999 <<12-4=8>>\n<<8*3=24>>\n#### 24",
                    [12, 12, 4, 3], counts)
        self.assertEqual(x, {"id": "v7-gsm8k-00042", "sourceDataset": "openai/gsm8k",
                             "sourceItemId": "gsm8k_train_42", "say": text,
                             "expression": ["*", ["-", 12, 4], 3], "result": 24})
        self.assertEqual(counts, {"multistep": 1, "repeatedInputValues": 1})

    def test_use_only_question_tokens_and_real_cardinals(self):
        questions = ["A box and two balls, -3.5 or 4?", "An item."]
        first, second = gsm.question_numbers(questions)
        self.assertEqual(first["explicit"], ["2", "-3.5", "4"])
        self.assertFalse(second["explicit"])
        with self.assertRaisesRegex(ValueError, "missing_operand"):
            gsm.candidate({"question": questions[0], "answer": "1 <<1+4=5>> #### 5"}, 1, first)

    def test_exact_rational_values_nested_steps_and_shared_subtrees(self):
        x = example("0.2 and 0.1?", "<<0.2 + 0.1=0.3>> <<0.3*0.3=0.09>> #### 0.09",
                    ["0.2", "0.1"])
        self.assertEqual(x["expression"], ["*", ["+", 0.2, 0.1], ["+", 0.2, 0.1]])
        x = example("490, 10, 2?", "<<(490+10)*2=1000>> #### 1,000", [490, 10, 2])
        self.assertEqual(x["result"], 1000)

    def test_reject_ambiguous_or_incomplete_dependencies(self):
        for trace, inputs, reason in [
            ("<<2+3=5>> <<5*4=20>> #### 20", [2, 3, 4, 5], "ambiguous_intermediate"),
            ("<<2+3=5>> <<7-2=5>> <<5*2=10>> #### 10", [2, 3, 7], "ambiguous_intermediate"),
            ("<<2+3=5>> <<7-2=5>> #### 5", [2, 3, 7], "disconnected_trace"),
            ("<<2+3=5>> <<5*4=20>> #### 20", [2, 3], "missing_operand"),
            ("<<2+3=7>> <<7*4=28>> #### 28", [2, 3, 4], "inexact_or_empty_step"),
            ("<<4-3=1>> #### 2", [4, 3], "final_mismatch"),
            ("<<2+3=5>> <<bad #### 5", [2, 3], "missing_or_malformed_trace"),
            ("<<abs(2)=2>> #### 2", [2], "unsupported_calculator_annotation"),
            ("<<3=3>> #### 3", [3], "inexact_or_empty_step"),
            ("#### 3", [3], "missing_or_malformed_trace"),
        ]:
            with self.subTest(trace=trace), self.assertRaisesRegex(ValueError, reason):
                example("Candidate?", trace, inputs)

    def test_verify_split_and_hash_before_reading_parquet(self):
        fake = Mock()
        fake.read_bytes.return_value = b"untrusted"
        source = {"id": gsm.DATASET, "split": "train"}
        manifest = {"strictTrainOnly": True, "sources": [source],
                    "localFileHashes": {gsm.DATASET + ":main/train": {"sha256": "wrong"}}}
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            gsm.read_train(manifest, fake)
        source["split"] = "test"
        with self.assertRaisesRegex(ValueError, "train-only"):
            gsm.read_train(manifest, fake)


if __name__ == "__main__":
    unittest.main()
