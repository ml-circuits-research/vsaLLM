"""Synthetic checks for source-only dialogue-v1 correction alignment."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).resolve().parents[1] / "training/data/align-circuit-slots.py"
spec = importlib.util.spec_from_file_location("slots", path)
slots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(slots)


def turn(value, *, service="S", slot="key", speaker="USER"):
    frame = {"service": service, "state": {"slot_values": {slot: [value]}},
             "actions": [{"slot": slot, "act": "INFORM", "values": [value]}],
             "slots": [{"slot": slot, "start": 1, "exclusive_end": 1 + len(value)}]}
    return {"speaker": speaker, "utterance": "😀" + value, "frames": [frame]}


def row(*values, answer="B", dataset=slots.reader.SGD):
    return {"id": "test", "group": "same", "split": "held", "sourceDataset": dataset,
            "sourceItemId": slots.PREFIX[dataset] + "source", "action": "recall", "answer": answer,
            "turns": [{"say": "😀" + v} for v in values] + [{"say": "unrelated question"}]}


def dialogue(*turns):
    return {"dialogue_id": "source", "turns": list(turns)}


class CircuitSlots(unittest.TestCase):
    def test_exact_offsets_prior_link_and_unchanged_parent(self):
        source = dialogue(turn("A"), turn("B", speaker="SYSTEM"), turn("B"), turn("C"))
        request = row("A", "B")
        item, reason = slots.align(request, source)
        self.assertIsNone(reason)
        self.assertEqual(item["turns"], request["turns"])
        self.assertEqual(item["split"], "held")
        self.assertEqual(item["group"], "same")
        self.assertEqual(item["sourceTurnPaths"], [[0, 2]])
        self.assertEqual(item["updates"][1]["previous"],
                         {"turn": 0, "start": 2, "exclusiveEnd": 3, "value": "A"})
        self.assertEqual(item["support"], {"turn": 1, "start": 2, "exclusiveEnd": 3, "value": "B"})
        self.assertEqual(item["target"], {"service": "S", "slot": "key"})
        request["turns"][-1]["say"] = "😀C"
        self.assertEqual(slots.align(request, source)[0]["support"], item["support"])

    def test_two_active_fields_with_same_answer_are_ambiguous(self):
        source = dialogue(turn("B"))
        source["turns"][0]["frames"].append(turn("B", service="other")["frames"][0])
        self.assertEqual(slots.align(row("B"), source), (None, "ambiguous-target"))

    def test_target_only_does_not_borrow_spans_from_text_or_system(self):
        for reason in ("unlabeled", "multiple", "not-informed"):
            with self.subTest(reason=reason):
                source = dialogue(turn("B", speaker="SYSTEM"), turn("B"))
                frame = source["turns"][1]["frames"][0]
                if reason == "unlabeled":
                    frame["slots"] = []
                elif reason == "multiple":
                    frame["state"]["slot_values"]["key"].append("C")
                else:
                    frame["actions"][0]["act"] = "REQUEST"
                item, _ = slots.align(row("B"), source)
                self.assertEqual(item["targetValueCount"], 2 if reason == "multiple" else 1)
                self.assertIsNone(item["support"])
                self.assertEqual(item["updates"], [])

    def test_repeat_paths_must_agree_on_annotations_and_target(self):
        source = dialogue(turn("B"), turn("B"))
        item, _ = slots.align(row("B"), source)
        self.assertEqual(item["sourceTurnPaths"], [[0], [1]])
        changed = deepcopy(source)
        changed["turns"][0]["frames"][0]["slots"] = []
        self.assertEqual(slots.align(row("B"), changed), (None, "ambiguous-statements"))
        changed["turns"][0]["frames"][0]["service"] = "other"
        self.assertEqual(slots.align(row("B"), changed), (None, "ambiguous-target"))

    def test_hidden_change_cannot_authorize_a_replacement(self):
        source = dialogue(turn("A"), turn("hidden"), turn("B"))
        item, _ = slots.align(row("A", "B"), source)
        self.assertIsNone(item["support"])
        self.assertEqual([u["value"] for u in item["updates"]], ["A"])

    def test_exact_user_identity_and_order_required(self):
        source = dialogue(turn("B"), turn("A"))
        self.assertEqual(slots.align(row("A", "B"), source), (None, "missing-statements"))
        self.assertEqual(slots.align(row("A"), source), (None, "missing-target"))
        source["dialogue_id"] = "wrong"
        with self.assertRaises(ValueError):
            slots.align(row("B"), source)

    def test_multiwoz_does_not_require_sgd_inform_metadata(self):
        source = dialogue(turn("B"))
        source["turns"][0]["frames"][0]["actions"] = []
        item, _ = slots.align(row("B", dataset=slots.reader.MW), source)
        self.assertEqual(item["support"]["value"], "B")


if __name__ == "__main__":
    unittest.main()
