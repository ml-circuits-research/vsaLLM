"""Synthetic checks for source-backed recall and state changes."""

import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).resolve().parents[1] / "training/data/extract-circuit-recall.py"
spec = importlib.util.spec_from_file_location("recall", path)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def turn(value, speaker="USER", service="service", slot="field"):
    query = value is None
    frame = {
        "service": service,
        "actions": [{"slot": slot, "act": "REQUEST" if query else "INFORM",
                     "values": [] if query else [value]}],
        "slots": [] if query else [{"slot": slot, "start": 1, "exclusive_end": 1 + len(value)}],
        "state": {"slot_values": {} if query else {slot: [value]},
                  "requested_slots": [slot] if query else []},
    }
    return {"speaker": speaker, "utterance": "?" if query else f"({value})", "frames": [frame]}


def dialogue(*turns):
    return {"dialogue_id": "synthetic", "turns": list(turns)}


class RecallCandidates(unittest.TestCase):
    def test_real_request_and_matching_reply_verify_an_earlier_span(self):
        source = dialogue(turn("A", "SYSTEM"), turn(None), turn("a", "SYSTEM"))
        item, = adapter.recall(adapter.SGD, source)
        self.assertEqual(item["answer"], "A")
        self.assertEqual(item["turns"], [
            {"say": "(A)", "speaker": "SYSTEM"}, {"say": "?", "speaker": "USER"}])
        self.assertEqual(item["support"]["turn"], 0)

    def test_no_cross_service_or_forward_answer_and_no_unverified_question(self):
        for source in (
            dialogue(turn(None), turn("A", "SYSTEM")),
            dialogue(turn("A"), turn(None)),
            dialogue(turn("A", service="other"), turn(None), turn("A", "SYSTEM")),
            dialogue(turn("A"), turn(None), turn("B", "SYSTEM")),
        ):
            self.assertEqual(list(adapter.recall(adapter.SGD, source)), [])
        source = dialogue(turn("A"), turn(None), turn("A", "SYSTEM"))
        source["turns"][1]["frames"][0]["actions"][0]["act"] = "INFORM"
        self.assertEqual(list(adapter.recall(adapter.SGD, source)), [])

    def test_updates_link_replacements_and_stop_before_future_turns(self):
        source = dialogue(turn("A"), turn("B", "SYSTEM"), turn("C"), turn("C"), turn(None))
        item, = adapter.state_updates(adapter.SGD, source)
        self.assertEqual([t["say"] for t in item["turns"]], ["(A)", "(B)", "(C)"])
        first, second = item["updates"]
        self.assertEqual(second["previous"]["turn"], first["turn"])
        self.assertEqual(second["previous"]["value"], "A")
        self.assertEqual(second["value"], "C")
        self.assertNotIn("answer", item)

    def test_stale_or_ambiguous_slots_cannot_create_corrections(self):
        middle = turn("B")
        middle["frames"][0]["state"]["slot_values"]["field"] = ["B", "C"]
        item, = adapter.state_updates(adapter.SGD, dialogue(turn("A"), middle, turn("D")))
        self.assertEqual(len(item["updates"]), 2)
        self.assertNotIn("previous", item["updates"][-1])
        distinct, = adapter.state_updates(adapter.SGD, dialogue(turn("A"), turn("B", service="other")))
        self.assertNotIn("previous", distinct["updates"][-1])

    def test_unspoken_copies_and_bad_offsets_are_not_targets(self):
        for bad in ({"slot": "field", "copy_from": "other", "value": "B"},
                    {"slot": "field", "start": 1, "exclusive_end": 8},
                    {"slot": "field", "start": 1, "exclusive_end": 2, "value": "C"}):
            source = dialogue(turn("A"), turn("B"))
            source["turns"][1]["frames"][0]["slots"] = [bad]
            self.assertEqual(list(adapter.state_updates(adapter.MW, source)), [])


if __name__ == "__main__":
    unittest.main()
