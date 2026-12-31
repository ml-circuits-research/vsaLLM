#!/usr/bin/env python3
"""Deterministic Public-Train Verbatim Candidate Extractor for vsallm-public-train-v7.

Reads ONLY permissive open-license public `train` splits cached locally on disk:
  1. AlekseyKorshuk/persona-chat (train, CC-BY-4.0)
  2. MultiWOZ 2.2 (train, Apache-2.0 / MIT)
  3. DSTC8 Schema-Guided Dialogue (train, CC-BY-SA-4.0)
  4. openai/gsm8k (main/train, MIT)
  5. MU-NLPC/Calc-mawps (original-splits/train, MIT)
  6. stanfordnlp/web_questions (train, CC-BY-4.0)
  7. google-research-datasets/nq_open (train, CC-BY-SA-3.0)
  8. tasksource/proofwriter (train, CC-BY-4.0)
  9. asaparov/prontoqa (fresh train seeds 20261235 & 20261236, Apache-2.0)
 10. Arthur-Heng/NLGraph (connectivity/train & shortest_path/train, MIT)
 11. baharef/GraphQA (zero_shot_train, CC-BY-4.0)
 12. tasksource/stepgame (train, MIT)
 13. tasksource/SpaRTUN (train, MIT)
 14. tasksource/tracie (train, Apache-2.0)
 15. Muennighoff/babi (train, BSD, Tasks 1, 2, 3, 14, 17, 18)
 16. facebookresearch/ToMi (fb_all_train.txt, MIT / BSD)

Strictly excludes CLUTRR, Multi-Session Chat (CC-BY-NC), all dev/val/validation/test splits,
and all banned datasets (BATS, Google analogy, SAT analogies, BIG-bench).
Pre-indexes all evaluation turns, item IDs, and consecutive 5-word spans across
nlu-demo/benchmarks/webmeet/cases/** and eval/independent-everyday-val.jsonl, dropping
any upstream item with >= 1 match before candidate output.
"""

import glob
import gzip
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SOPWORLDS = ROOT.parent if (ROOT.parent / "wireVM-webmeet").exists() else ROOT.parent.parent
CACHE_DIR = Path("/tmp/vsallm-dev-cache")
EXT_DIR = SOPWORLDS / "external-data"
BENCH_CASES_DIR = SOPWORLDS / "nlu-demo/benchmarks/webmeet/cases"
INDEP_VAL_PATH = ROOT / "eval/independent-everyday-val.jsonl"
SCIPY_PYTHON = Path("/home/salboaie/semsim-venv/bin/python3")

OUT_DIR = ROOT / "runs/tmp-public-train-v7"
SEED = 20261231

BANNED_RE = re.compile(r"\b(?:bats|google[\s_-]+analog\w*|sat[\s_-]+analog\w*|big[\s_-]*bench|clutrr|multi[\s_-]*session[\s_-]*chat)\b", re.I)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_turn(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def norm_tokens(text: str) -> list[str]:
    s = re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())
    return [t for t in s.split() if t]


def five_grams(text: str) -> list[str]:
    toks = norm_tokens(text)
    return [" ".join(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))]


def read_jsonl_any(path: Path):
    opener = lambda: gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("r", encoding="utf-8")
    with opener() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_eval_leak_index():
    forbidden_ids = set()
    forbidden_turns = set()
    forbidden_5grams = set()

    def index_text(txt: str):
        if not txt or not isinstance(txt, str):
            return
        ct = clean_turn(txt)
        if ct:
            forbidden_turns.add(ct)
        for line in txt.splitlines():
            lct = clean_turn(line)
            if lct:
                forbidden_turns.add(lct)
            for g in five_grams(line):
                forbidden_5grams.add(g)
        for g in five_grams(txt):
            forbidden_5grams.add(g)

    def extract_turn_strings(row: dict):
        for key in ("say", "text", "visitor", "prompt", "input", "message"):
            if isinstance(row.get(key), str):
                yield row[key]
        if isinstance(row.get("messages"), list):
            for m in row["messages"]:
                if isinstance(m, str):
                    yield m
                elif isinstance(m, dict):
                    yield m.get("say") or m.get("text") or m.get("content") or ""
        if isinstance(row.get("turns"), list):
            for t in row["turns"]:
                if isinstance(t, str):
                    yield t
                elif isinstance(t, dict):
                    yield t.get("say") or t.get("text") or t.get("visitor") or ""
                elif isinstance(t, list):
                    yield "".join(seg.get("text", "") if isinstance(seg, dict) else str(seg) for seg in t)

    indexed_files = 0
    for base in [BENCH_CASES_DIR, INDEP_VAL_PATH]:
        if not base.exists():
            continue
        files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file() and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz")))
        for fp in files:
            indexed_files += 1
            try:
                for row in read_jsonl_any(fp):
                    if not isinstance(row, dict):
                        continue
                    for id_key in ("id", "sourceItemId"):
                        if row.get(id_key):
                            forbidden_ids.add(str(row[id_key]))
                    for s in extract_turn_strings(row):
                        index_text(s)
            except Exception:
                pass

    for doc_path in [ROOT / "PROPOSAL.md", SOPWORLDS / "opus-review.md", SOPWORLDS / "astra-review.md"]:
        if doc_path.exists():
            for line in doc_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                for g in five_grams(line):
                    forbidden_5grams.add(g)

    return {
        "files": indexed_files,
        "ids": forbidden_ids,
        "turns": forbidden_turns,
        "five_grams": forbidden_5grams,
    }


def has_eval_leak(turns: list[str], source_item_id: str, leak_idx: dict) -> bool:
    if source_item_id and source_item_id in leak_idx["ids"]:
        return True
    for t in turns:
        ct = clean_turn(t)
        if not ct:
            return True
        if ct in leak_idx["turns"]:
            return True
        for g in five_grams(t):
            if g in leak_idx["five_grams"]:
                return True
    return False


def split_sentences_verbatim(text: str) -> list[str]:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s:
        return []
    # Protect common abbreviations before splitting on sentence-final punctuation
    protected = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc)\.", r"\1<DOT>", s)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", protected)
    out = [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]
    return out if out else [s]


def group_sentences_into_turns(sents: list[str], rng: random.Random, max_setup_turns: int = 4) -> list[str]:
    if len(sents) <= 1:
        return sents
    setup = sents[:-1]
    q = sents[-1]
    if len(setup) <= max_setup_turns:
        if len(setup) >= 3 and rng.random() < 0.35:
            # Group into 2-3 multi-sentence turns (including 3+ premise single-message turns!)
            mid = max(1, len(setup) // 2)
            return [" ".join(setup[:mid]), " ".join(setup[mid:]), q]
        return [*setup, q]
    # Partition setup cleanly into 2..max_setup_turns turns
    n_turns = rng.choice([2, 3, min(4, max_setup_turns)])
    chunk_size = (len(setup) + n_turns - 1) // n_turns
    grouped = [" ".join(setup[i : i + chunk_size]) for i in range(0, len(setup), chunk_size)]
    return [*grouped, q]


def tidy_punct_spacing(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"\bi\b", "I", s)
    s = re.sub(r"\bi'm\b", "I'm", s, flags=re.I)
    s = re.sub(r"\bi've\b", "I've", s, flags=re.I)
    s = re.sub(r"\bi'd\b", "I'd", s, flags=re.I)
    s = re.sub(r"\bi'll\b", "I'll", s, flags=re.I)
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


# Closed-class 2nd -> 1st person deictic pronoun flip on real human questions from PersonaChat / MultiWOZ / SGD
def deictic_2p_to_1p_question(raw_q: str) -> str | None:
    s = re.sub(r"\s+", " ", raw_q).strip()
    if not s.endswith("?"):
        return None
    # Reject compound conversational filler prefixes ("that's awesome . do you...", "nice ! what do you...")
    if re.search(r"[.!]", s[:-1]):
        return None
    low = s.lower()
    # Reject questions that already mix 1st and 2nd person ("do you like my dog ?", "can you help me ?")
    if re.search(r"\b(?:i|me|my|mine|myself|we|us|our|ours)\b", low):
        return None
    if not re.search(r"\b(?:you|your|yours|yourself)\b", low):
        return None

    toks = re.findall(r"[A-Za-z']+|[0-9]+|[?.,;:-]", low)
    out = []
    idx = 0
    while idx < len(toks):
        t = toks[idx]
        nxt = toks[idx + 1] if idx + 1 < len(toks) else ""
        if t == "are" and nxt == "you":
            out.extend(["am", "I"])
            idx += 2
            continue
        if t == "were" and nxt == "you":
            out.extend(["was", "I"])
            idx += 2
            continue
        if t == "you" and nxt == "are":
            out.extend(["I", "am"])
            idx += 2
            continue
        if t == "you" and nxt == "were":
            out.extend(["I", "was"])
            idx += 2
            continue
        if t in ("you're", "youre"):
            out.append("I'm")
        elif t in ("you've", "youve"):
            out.append("I've")
        elif t in ("you'd", "youd"):
            out.append("I'd")
        elif t in ("you'll", "youll"):
            out.append("I'll")
        elif t == "yourself":
            out.append("myself")
        elif t == "yours":
            out.append("mine")
        elif t == "your":
            out.append("my")
        elif t == "you":
            # Object position after preposition ("for you", "with you", "to you", "about you", "at you", "of you")
            prev = out[-1].lower() if out else ""
            if prev in ("for", "with", "to", "about", "at", "of", "from", "on", "by", "around", "near"):
                out.append("me")
            else:
                out.append("I")
        else:
            out.append(t)
        idx += 1

    rebuilt = tidy_punct_spacing(" ".join(out))
    return rebuilt


def ensure_prontoqa_seeds(out_dir: Path) -> list[Path]:
    pqa_dir = out_dir / "prontoqa"
    pqa_dir.mkdir(parents=True, exist_ok=True)
    src_dir = CACHE_DIR / "prontoqa_0a6412b"
    for fn in src_dir.glob("*.py"):
        dst = pqa_dir / fn.name
        if not dst.exists():
            dst.write_bytes(fn.read_bytes())
    bp = src_dir / "bad_patterns.txt"
    if bp.exists() and not (pqa_dir / "bad_patterns.txt").exists():
        (pqa_dir / "bad_patterns.txt").write_bytes(bp.read_bytes())

    expected_235 = [pqa_dir / f"{h}hop_0shot_random_seed20261235.json" for h in (2, 3, 4)]
    expected_236 = [pqa_dir / f"{h}hop_0shot_random_trueontology_nodistractor_seed20261236.json" for h in (2, 3, 4)]

    if not all(p.exists() for p in expected_235):
        subprocess.run(
            [
                str(SCIPY_PYTHON),
                "run_experiment.py",
                "--model-name", "json",
                "--model-size", "dummy",
                "--few-shot-examples", "0",
                "--ordering", "random",
                "--test-ordering", "random",
                "--min-hops", "2",
                "--max-hops", "4",
                "--num-trials", "200",
                "--seed", "20261235",
            ],
            cwd=str(pqa_dir),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    if not all(p.exists() for p in expected_236):
        subprocess.run(
            [
                str(SCIPY_PYTHON),
                "run_experiment.py",
                "--model-name", "json",
                "--model-size", "dummy",
                "--few-shot-examples", "0",
                "--ordering", "random",
                "--test-ordering", "random",
                "--ontology", "true",
                "--distractors", "none",
                "--test-distractors", "none",
                "--min-hops", "2",
                "--max-hops", "4",
                "--num-trials", "200",
                "--seed", "20261236",
            ],
            cwd=str(pqa_dir),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return [*expected_235, *expected_236]


def main():
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    leak_idx = build_eval_leak_index()
    print(
        f"[leak-index] files={leak_idx['files']} ids={len(leak_idx['ids'])} "
        f"turns={len(leak_idx['turns'])} 5grams={len(leak_idx['five_grams'])}",
        file=sys.stderr,
    )

    stats = {}
    def init_stat(src_id: str, license_id: str):
        stats[src_id] = {
            "sourceDataset": src_id,
            "sourceSplit": "train",
            "license": license_id,
            "rawScanned": 0,
            "droppedEvalLeak": 0,
            "droppedFormatOrFilter": 0,
            "emittedCandidates": 0,
        }

    candidates = []
    source_hashes = {}

    def record_hash(label: str, path: Path):
        if path.exists() and path.is_file():
            source_hashes[label] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}

    def iter_hf_rows(doc):
        return doc.get("rows", []) if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])

    def emit(cand: dict):
        src = cand["sourceDataset"]
        assert cand["sourceSplit"] == "train", f"Non-train split on {cand['id']}"
        assert not BANNED_RE.search(src), f"Banned source dataset {src} on {cand['id']}"
        if BANNED_RE.search(json.dumps(cand)):
            stats[src]["droppedFormatOrFilter"] += 1
            return False
        if has_eval_leak(cand["turns"], cand["sourceItemId"], leak_idx):
            stats[src]["droppedEvalLeak"] += 1
            return False
        stats[src]["emittedCandidates"] += 1
        candidates.append(cand)
        return True

    # =========================================================================
    # 1. PersonaChat train (CC-BY-4.0) — setup bundles + real human recall questions
    # =========================================================================
    pc_path = CACHE_DIR / "pq_AlekseyKorshuk_persona-chat_default_train_0.parquet"
    record_hash("AlekseyKorshuk/persona-chat:train", pc_path)
    init_stat("AlekseyKorshuk/persona-chat", "CC-BY-4.0")
    pc_table = pq.read_table(pc_path)

    pc_questions = []
    seen_pc_q = set()
    pc_persona_bundles = []
    pc_public_prefixes = []

    for i in range(pc_table.num_rows):
        stats["AlekseyKorshuk/persona-chat"]["rawScanned"] += 1
        item_id = f"personachat_train_{i}"
        if item_id in leak_idx["ids"]:
            stats["AlekseyKorshuk/persona-chat"]["droppedEvalLeak"] += 1
            continue
        pers = [tidy_punct_spacing(p) for p in (pc_table["personality"][i].as_py() or []) if p and len(p.split()) >= 3]
        utts = pc_table["utterances"][i].as_py() or []
        hist = utts[-1]["history"] if utts else []

        # Harvest real human personal questions from history
        for h in hist:
            for sent in re.split(r"(?<=[.!?])\s+", str(h).strip()):
                s = sent.strip()
                if not s.endswith("?"):
                    continue
                w = s.lower().replace("?", "").split()
                if len(w) < 4 or len(w) > 12:
                    continue
                if w[0] not in ("what", "where", "how", "who", "which", "do", "are", "have", "did"):
                    continue
                if has_eval_leak([s], "", leak_idx):
                    continue
                shifted = deictic_2p_to_1p_question(s)
                if not shifted or has_eval_leak([shifted], "", leak_idx):
                    continue
                q_key = clean_turn(shifted)
                if q_key not in seen_pc_q:
                    seen_pc_q.add(q_key)
                    pc_questions.append({"question": shifted, "rawQuestion": s, "fromRow": i})

        # Keep leak-free verbatim persona statement bundles + declarative 1st-person history turns
        clean_pers = [p for p in pers if not has_eval_leak([p], item_id, leak_idx)]
        clean_remarks = []
        extra_self_facts = []
        for h in hist:
            hs = tidy_punct_spacing(h)
            if "?" not in hs and 4 <= len(hs.split()) <= 16 and not has_eval_leak([hs], item_id, leak_idx):
                if re.search(r"\b(?:I|my|I'm|I've)\b", hs) and not re.search(r"\b(?:you|your)\b", hs, re.I):
                    extra_self_facts.append(hs)
                else:
                    clean_remarks.append(hs)
        combined_self = list(dict.fromkeys([*clean_pers, *extra_self_facts]))
        if len(combined_self) >= 3:
            if i % 4 == 0 and len(pc_public_prefixes) < 3000 and len(clean_pers) >= 3:
                pc_public_prefixes.append({"itemId": item_id, "turns": clean_pers[:3]})
            elif len(pc_persona_bundles) < 6000:
                pc_persona_bundles.append({
                    "itemId": item_id,
                    "personaTurns": combined_self[:6],
                    "remarks": clean_remarks[:2],
                })

    (OUT_DIR / "personachat-questions.json").write_text(json.dumps(pc_questions, ensure_ascii=False, indent=2), encoding="utf-8")
    for idx, b in enumerate(pc_persona_bundles):
        # Candidate turns contain the verbatim persona turns; JS pairs the final question via syntacticChunker + KB!
        if has_eval_leak(b["personaTurns"], b["itemId"], leak_idx):
            stats["AlekseyKorshuk/persona-chat"]["droppedEvalLeak"] += 1
            continue
        stats["AlekseyKorshuk/persona-chat"]["emittedCandidates"] += 1
        candidates.append({
            "id": f"v7-pc-{idx:05d}",
            "group": "persona_chat",
            "kind": "told_facts_persona",
            "sourceDataset": "AlekseyKorshuk/persona-chat",
            "sourceSplit": "train",
            "sourceLicense": "CC-BY-4.0",
            "sourceItemId": b["itemId"],
            "turns": b["personaTurns"],
            "remarks": b["remarks"],
            "needsPersonaQuestionPairing": True,
        })

    # =========================================================================
    # 2. MultiWOZ 2.2 train (Apache-2.0/MIT) & DSTC8 SGD train (CC-BY-SA-4.0)
    # =========================================================================
    # Map upstream MultiWOZ & SGD schema slot names to canonical booking slot category + harvest real human slot questions
    MW_SLOT_KIND = {
        "area": "area",
        "pricerange": "price_range",
        "stars": "stars",
        "food": "cuisine",
        "bookday": "day",
        "day": "day",
        "booktime": "time",
        "leaveat": "leave_at",
        "arriveby": "arrive_by",
        "bookpeople": "party_size",
        "bookstay": "stay",
        "departure": "departure",
        "destination": "destination",
    }
    SGD_SLOT_KIND = {
        "area": "area",
        "city": "location",
        "location": "location",
        "origin": "departure",
        "from_location": "departure",
        "from_city": "departure",
        "departure_city": "departure",
        "destination": "destination",
        "to_location": "destination",
        "to_city": "destination",
        "arrival_city": "destination",
        "price_range": "price_range",
        "star_rating": "stars",
        "cuisine": "cuisine",
        "party_size": "party_size",
        "number_of_seats": "party_size",
        "number_of_adults": "party_size",
        "number_of_tickets": "party_size",
        "time": "time",
        "reservation_time": "time",
        "pickup_time": "leave_at",
        "departure_time": "leave_at",
        "day": "day",
        "stay_length": "stay",
        "number_of_days": "stay",
    }

    # Harvest real human slot questions from MultiWOZ 2.2 train & SGD train (USER 1p questions + human Wizard-of-Oz SYSTEM slot questions shifted 2p->1p)
    booking_questions_by_slot = {v: [] for v in set(MW_SLOT_KIND.values()) | set(SGD_SLOT_KIND.values())}
    seen_bq = set()

    def try_register_booking_question(raw_utt: str, speaker: str, slot_hints: list[str]):
        for sent in re.split(r"(?<=[.!?])\s+", str(raw_utt or "").strip()):
            s = sent.strip()
            if not s.endswith("?"):
                continue
            toks = s.lower().replace("?", "").split()
            if len(toks) < 4 or len(toks) > 13:
                continue
            if toks[0] not in ("what", "when", "where", "which", "how"):
                continue
            if has_eval_leak([s], "", leak_idx):
                continue
            if speaker == "USER":
                if re.search(r"\b(?:you|your)\b", s, re.I):
                    continue
                if not re.search(r"\b(?:i|my|we|our|the|train|hotel|restaurant|taxi|flight|booking|reservation|table)\b", s, re.I):
                    continue
                q_final = tidy_punct_spacing(s)
            else:
                q_final = deictic_2p_to_1p_question(s)
                if not q_final:
                    continue
            if has_eval_leak([q_final], "", leak_idx):
                continue
            qk = clean_turn(q_final)
            if qk in seen_bq:
                continue
            for sk in slot_hints:
                if sk in booking_questions_by_slot and len(booking_questions_by_slot[sk]) < 80:
                    seen_bq.add(qk)
                    booking_questions_by_slot[sk].append(q_final)
                    break

    init_stat("MultiWOZ_2.2", "MIT")
    mw_files = sorted(CACHE_DIR.glob("multiwoz22_train_*.json"))
    for mwf in mw_files:
        record_hash(f"MultiWOZ_2.2:{mwf.name}", mwf)
    mw_dialogues = []
    for mwf in mw_files:
        mw_dialogues.extend(json.loads(mwf.read_text(encoding="utf-8")))

    # Pass 1 on MultiWOZ: harvest real human Wizard-of-Oz slot questions aligned to requested/updated slots
    for d in mw_dialogues:
        turns = d.get("turns", [])
        for ti, t in enumerate(turns):
            spk = t.get("speaker", "")
            # Look at which slot the next USER turn fills or current frame requests
            hinted_slots = []
            check_turn = turns[ti + 1] if spk == "SYSTEM" and ti + 1 < len(turns) else t
            prev_sv = {}
            if ti > 0:
                for pfr in turns[ti - 1].get("frames", []):
                    for k, vals in pfr.get("state", {}).get("slot_values", {}).items():
                        if vals:
                            prev_sv[k] = vals[0]
            for fr in check_turn.get("frames", []):
                for k, vals in fr.get("state", {}).get("slot_values", {}).items():
                    short_k = k.split("-", 1)[-1]
                    if vals and short_k in MW_SLOT_KIND and prev_sv.get(k) != vals[0]:
                        hinted_slots.append(MW_SLOT_KIND[short_k])
            if len(hinted_slots) == 1:
                try_register_booking_question(t.get("utterance", ""), spk, hinted_slots)

    # Pass 2 on MultiWOZ: extract verbatim multi-turn booking & slot-change trajectories
    mw_cands = []
    for d in mw_dialogues:
        stats["MultiWOZ_2.2"]["rawScanned"] += 1
        did = f"multiwoz22_train_{d.get('dialogue_id', '')}"
        if did in leak_idx["ids"]:
            stats["MultiWOZ_2.2"]["droppedEvalLeak"] += 1
            continue
        prev_slots = {}
        utts = []
        slot_changes = []
        for t in d.get("turns", []):
            if t.get("speaker") != "USER":
                continue
            u_text = re.sub(r"\s+", " ", t.get("utterance", "")).strip()
            if not u_text:
                continue
            cur_slots = {}
            for fr in t.get("frames", []):
                for k, vals in fr.get("state", {}).get("slot_values", {}).items():
                    short_k = k.split("-", 1)[-1]
                    if short_k in MW_SLOT_KIND and vals and vals[0].lower() not in ("dontcare", "?", "none", "yes", "no"):
                        cur_slots[k] = (MW_SLOT_KIND[short_k], vals[0])
            turn_deltas = []
            for k, (skind, val) in cur_slots.items():
                if k not in prev_slots:
                    turn_deltas.append((k, skind, None, val))
                elif prev_slots[k][1].lower() != val.lower():
                    # Genuine non-trivial change (ignore pure leading-zero padding like 9:30 -> 09:30)
                    if prev_slots[k][1].lstrip("0") != val.lstrip("0"):
                        turn_deltas.append((k, skind, prev_slots[k][1], val))
                        slot_changes.append((len(utts), k, skind, prev_slots[k][1], val))
            prev_slots = dict(cur_slots)
            if turn_deltas:
                utts.append((u_text, turn_deltas, dict(cur_slots)))

        if len(utts) < 2:
            stats["MultiWOZ_2.2"]["droppedFormatOrFilter"] += 1
            continue

        # Prefer slot-change trajectories!
        if slot_changes:
            chg_idx, chg_k, skind, old_val, new_val = slot_changes[0]
            # Pick initial turn where chg_k was first set + the change turn (+ optional adjacent turn)
            init_idx = next((idx for idx in range(chg_idx) if any(td[0] == chg_k for td in utts[idx][1])), 0)
            chosen_indices = sorted({init_idx, chg_idx})
            if len(chosen_indices) < 3 and chg_idx + 1 < len(utts):
                # Only add next turn if it didn't overwrite chg_k again, or update new_val
                fin_state = utts[chg_idx][2]
            else:
                fin_state = utts[chosen_indices[-1]][2]
            final_val = fin_state[chg_k][1]
            rivals = [old_val] + [v for kk, (_, v) in fin_state.items() if kk != chg_k and v.lower() != final_val.lower()]
            setup_turns = [utts[ii][0] for ii in chosen_indices]
            mw_cands.append((True, did, skind, setup_turns, final_val, rivals))
        else:
            # Multi-turn booking accumulation without change
            chosen_utts = utts[: min(3, len(utts))]
            fin_state = chosen_utts[-1][2]
            for kk, (skind, final_val) in fin_state.items():
                if booking_questions_by_slot.get(skind):
                    rivals = [v for k2, (_, v) in fin_state.items() if k2 != kk and v.lower() != final_val.lower()]
                    if rivals:
                        mw_cands.append((False, did, skind, [x[0] for x in chosen_utts], final_val, rivals))
                        break

    # Sort slot-changes first, then sample deterministically
    mw_cands.sort(key=lambda x: (0 if x[0] else 1, x[1]))
    for idx, (has_chg, did, skind, setup_turns, final_val, rivals) in enumerate(mw_cands[:1800]):
        q_pool = booking_questions_by_slot.get(skind) or []
        if not q_pool:
            stats["MultiWOZ_2.2"]["droppedFormatOrFilter"] += 1
            continue
        q_turn = q_pool[idx % len(q_pool)]
        full_turns = [*setup_turns, q_turn]
        emit({
            "id": f"v7-mw-{idx:05d}",
            "group": "booking_slots",
            "kind": "slot_corrections",
            "sourceDataset": "MultiWOZ_2.2",
            "sourceSplit": "train",
            "sourceLicense": "MIT",
            "sourceItemId": did,
            "hasSlotChange": has_chg,
            "targetSlotKind": skind,
            "turns": full_turns,
            "goldKind": "answer",
            "goldAnswers": [final_val],
            "rivalAnswers": list(dict.fromkeys(r for r in rivals if r and r.lower() not in final_val.lower() and final_val.lower() not in r.lower()))[:6],
        })

    # DSTC8 Schema-Guided Dialogue train (CC-BY-SA-4.0)
    sgd_tar_path = EXT_DIR / "schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/source.tar.gz"
    record_hash("dstc8-schema-guided-dialogue:train", sgd_tar_path)
    init_stat("dstc8-schema-guided-dialogue", "CC-BY-SA-4.0")
    sgd_cands = []
    if sgd_tar_path.exists():
        with tarfile.open(sgd_tar_path, "r:gz") as tf:
            train_members = sorted(
                (m for m in tf.getmembers() if "/train/dialogues_" in m.name and m.name.endswith(".json")),
                key=lambda m: m.name,
            )
            for m in train_members:
                dlgs = json.load(tf.extractfile(m))
                for d in dlgs:
                    turns_all = d.get("turns", [])
                    for ti, t in enumerate(turns_all):
                        spk = t.get("speaker", "")
                        check_t = turns_all[ti + 1] if spk == "SYSTEM" and ti + 1 < len(turns_all) else t
                        prev_sv = {}
                        if ti > 0:
                            for pfr in turns_all[ti - 1].get("frames", []):
                                for k, vals in pfr.get("state", {}).get("slot_values", {}).items():
                                    if vals:
                                        prev_sv[k] = vals[0]
                        hinted = []
                        for fr in check_t.get("frames", []):
                            for k, vals in fr.get("state", {}).get("slot_values", {}).items():
                                if vals and k in SGD_SLOT_KIND and prev_sv.get(k) != vals[0]:
                                    hinted.append(SGD_SLOT_KIND[k])
                        if len(hinted) == 1:
                            try_register_booking_question(t.get("utterance", ""), spk, hinted)

                    stats["dstc8-schema-guided-dialogue"]["rawScanned"] += 1
                    did = f"sgd_train_{d.get('dialogue_id', '')}"
                    if did in leak_idx["ids"]:
                        stats["dstc8-schema-guided-dialogue"]["droppedEvalLeak"] += 1
                        continue
                    prev_slots = {}
                    utts = []
                    slot_changes = []
                    for t in d.get("turns", []):
                        if t.get("speaker") != "USER":
                            continue
                        u_text = re.sub(r"\s+", " ", t.get("utterance", "")).strip()
                        if not u_text:
                            continue
                        cur_slots = {}
                        for fr in t.get("frames", []):
                            svc = fr.get("service", "svc")
                            for k, vals in fr.get("state", {}).get("slot_values", {}).items():
                                if k in SGD_SLOT_KIND and vals and vals[0].lower() not in ("dontcare", "?", "none", "true", "false"):
                                    cur_slots[f"{svc}:{k}"] = (SGD_SLOT_KIND[k], vals[0])
                        turn_deltas = []
                        for k, (skind, val) in cur_slots.items():
                            if k not in prev_slots:
                                turn_deltas.append((k, skind, None, val))
                            elif prev_slots[k][1].lower() != val.lower():
                                turn_deltas.append((k, skind, prev_slots[k][1], val))
                                slot_changes.append((len(utts), k, skind, prev_slots[k][1], val))
                        prev_slots = dict(cur_slots)
                        if turn_deltas:
                            utts.append((u_text, turn_deltas, dict(cur_slots)))
                    if len(utts) < 2:
                        stats["dstc8-schema-guided-dialogue"]["droppedFormatOrFilter"] += 1
                        continue
                    if slot_changes:
                        chg_idx, chg_k, skind, old_val, new_val = slot_changes[0]
                        init_idx = next((ii for ii in range(chg_idx) if any(td[0] == chg_k for td in utts[ii][1])), 0)
                        chosen_indices = sorted({init_idx, chg_idx})
                        fin_state = utts[chosen_indices[-1]][2]
                        final_val = fin_state[chg_k][1]
                        rivals = [old_val] + [v for kk, (_, v) in fin_state.items() if kk != chg_k and v.lower() != final_val.lower()]
                        sgd_cands.append((True, did, skind, [utts[ii][0] for ii in chosen_indices], final_val, rivals))
                    elif len(sgd_cands) < 2400:
                        chosen_utts = utts[: min(3, len(utts))]
                        fin_state = chosen_utts[-1][2]
                        for kk, (skind, final_val) in fin_state.items():
                            rivals = [v for k2, (_, v) in fin_state.items() if k2 != kk and v.lower() != final_val.lower()]
                            if rivals:
                                sgd_cands.append((False, did, skind, [x[0] for x in chosen_utts], final_val, rivals))
                                break

    sgd_cands.sort(key=lambda x: (0 if x[0] else 1, x[1]))
    for idx, (has_chg, did, skind, setup_turns, final_val, rivals) in enumerate(sgd_cands[:2400]):
        q_pool = booking_questions_by_slot.get(skind) or []
        if not q_pool:
            stats["dstc8-schema-guided-dialogue"]["droppedFormatOrFilter"] += 1
            continue
        q_turn = q_pool[(idx + 17) % len(q_pool)]
        emit({
            "id": f"v7-sgd-{idx:05d}",
            "group": "booking_slots",
            "kind": "slot_corrections",
            "sourceDataset": "dstc8-schema-guided-dialogue",
            "sourceSplit": "train",
            "sourceLicense": "CC-BY-SA-4.0",
            "sourceItemId": did,
            "hasSlotChange": has_chg,
            "targetSlotKind": skind,
            "turns": [*setup_turns, q_turn],
            "goldKind": "answer",
            "goldAnswers": [final_val],
            "rivalAnswers": list(dict.fromkeys(r for r in rivals if r and r.lower() not in final_val.lower() and final_val.lower() not in r.lower()))[:6],
        })

    # =========================================================================
    # 3. GSM8K main/train (MIT) & Calc-MAWPS original-splits/train (MIT)
    # =========================================================================
    def fmt_num_str(val_str: str) -> str | None:
        s = str(val_str or "").replace(",", "").replace("$", "").strip()
        if not re.match(r"^[+-]?\d+(?:\.\d+)?$", s):
            return None
        f = float(s)
        if abs(f - round(f)) < 1e-9:
            return str(int(round(f)))
        return f"{f:.6f}".rstrip("0").rstrip(".")

    gsm_path = CACHE_DIR / "pq_openai_gsm8k_main_train_0.parquet"
    record_hash("openai/gsm8k:main/train", gsm_path)
    init_stat("openai/gsm8k", "MIT")
    gsm_table = pq.read_table(gsm_path)
    for i in range(gsm_table.num_rows):
        stats["openai/gsm8k"]["rawScanned"] += 1
        q_raw = gsm_table["question"][i].as_py() or ""
        a_raw = gsm_table["answer"][i].as_py() or ""
        m = re.search(r"####\s*([+-]?[\d,]+(?:\.\d+)?)", a_raw)
        gold_num = fmt_num_str(m.group(1)) if m else None
        if not gold_num:
            stats["openai/gsm8k"]["droppedFormatOrFilter"] += 1
            continue
        sents = split_sentences_verbatim(q_raw)
        if not sents or not sents[-1].endswith("?"):
            stats["openai/gsm8k"]["droppedFormatOrFilter"] += 1
            continue
        turns = group_sentences_into_turns(sents, rng) if len(sents) >= 2 else [re.sub(r"\s+", " ", q_raw).strip()]
        in_nums = [fmt_num_str(x) for x in re.findall(r"(?<![A-Za-z0-9.])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9])", q_raw)]
        rivals = list(dict.fromkeys(n for n in in_nums if n and n != gold_num))
        emit({
            "id": f"v7-gsm8k-{i:05d}",
            "group": "story_arithmetic",
            "kind": "story_arithmetic",
            "sourceDataset": "openai/gsm8k",
            "sourceSplit": "train",
            "sourceLicense": "MIT",
            "sourceItemId": f"gsm8k_train_{i}",
            "turns": turns,
            "goldKind": "answer",
            "goldAnswers": [gold_num],
            "rivalAnswers": rivals,
        })

    mawps_path = CACHE_DIR / "pq_MU-NLPC_Calc-mawps_original-splits_train_0.parquet"
    record_hash("MU-NLPC/Calc-mawps:train", mawps_path)
    init_stat("MU-NLPC/Calc-mawps", "MIT")
    mawps_table = pq.read_table(mawps_path)
    for i in range(mawps_table.num_rows):
        stats["MU-NLPC/Calc-mawps"]["rawScanned"] += 1
        item_id = str(mawps_table["id"][i].as_py() or f"mawps_train_{i}")
        q_raw = mawps_table["question"][i].as_py() or ""
        res_raw = mawps_table["result"][i].as_py()
        gold_num = fmt_num_str(res_raw)
        if not gold_num:
            stats["MU-NLPC/Calc-mawps"]["droppedFormatOrFilter"] += 1
            continue
        sents = split_sentences_verbatim(q_raw)
        # Ensure final sentence is the question (Calc-MAWPS occasionally puts 'If total 76...' after '?')
        if not sents or "?" not in q_raw or not sents[-1].endswith("?"):
            stats["MU-NLPC/Calc-mawps"]["droppedFormatOrFilter"] += 1
            continue
        turns = group_sentences_into_turns(sents, rng) if len(sents) >= 2 else [re.sub(r"\s+", " ", q_raw).strip()]
        in_nums = [fmt_num_str(x) for x in re.findall(r"(?<![A-Za-z0-9.])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9])", q_raw)]
        rivals = list(dict.fromkeys(n for n in in_nums if n and n != gold_num))
        emit({
            "id": f"v7-mawps-{i:05d}",
            "group": "story_arithmetic",
            "kind": "story_arithmetic",
            "sourceDataset": "MU-NLPC/Calc-mawps",
            "sourceSplit": "train",
            "sourceLicense": "MIT",
            "sourceItemId": item_id,
            "turns": turns,
            "goldKind": "answer",
            "goldAnswers": [gold_num],
            "rivalAnswers": rivals,
        })

    # =========================================================================
    # 4. WebQuestions train (CC-BY-4.0) & NQ Open train (CC-BY-SA-3.0)
    # =========================================================================
    wq_path = CACHE_DIR / "pq_stanfordnlp_web_questions_default_train_0.parquet"
    record_hash("stanfordnlp/web_questions:train", wq_path)
    init_stat("stanfordnlp/web_questions", "CC-BY-4.0")
    wq_table = pq.read_table(wq_path)
    pf_cursor = 0
    for i in range(wq_table.num_rows):
        stats["stanfordnlp/web_questions"]["rawScanned"] += 1
        q_raw = str(wq_table["question"][i].as_py() or "").strip()
        ans_list = [str(a).strip() for a in (wq_table["answers"][i].as_py() or []) if str(a).strip()]
        url_raw = str(wq_table["url"][i].as_py() or "").strip()
        fb_slug = url_raw.rsplit("/", 1)[-1].replace("_", " ").strip() if "/en/" in url_raw else ""
        if not q_raw or not ans_list:
            stats["stanfordnlp/web_questions"]["droppedFormatOrFilter"] += 1
            continue
        use_prefix = (i % 2 == 1) and len(pc_public_prefixes) > 0
        if use_prefix:
            pref = pc_public_prefixes[pf_cursor % len(pc_public_prefixes)]
            pf_cursor += 1
            turns = [*pref["turns"], q_raw]
            kind = "public_after_told_facts"
        else:
            turns = [q_raw]
            kind = "public_knowledge"
        emit({
            "id": f"v7-wq-{i:05d}",
            "group": "encyclopedic_kb",
            "kind": kind,
            "sourceDataset": "stanfordnlp/web_questions",
            "sourceSplit": "train",
            "sourceLicense": "CC-BY-4.0",
            "sourceItemId": f"webquestions_train_{i}",
            "subjectHint": fb_slug,
            "turns": turns,
            "goldKind": "answer",
            "goldAnswers": ans_list,
            "rivalAnswers": [],
        })

    init_stat("google-research-datasets/nq_open", "CC-BY-SA-3.0")
    nq_files = sorted(CACHE_DIR.glob("hf_google-research-datasets_nq_open_nq_open_train_*.json"))
    nq_idx = 0
    for nqf in nq_files:
        record_hash(f"google-research-datasets/nq_open:{nqf.name}", nqf)
        doc = json.loads(nqf.read_text(encoding="utf-8"))
        for r_wrap in iter_hf_rows(doc):
            row = r_wrap["row"] if isinstance(r_wrap, dict) and "row" in r_wrap else r_wrap
            row_idx = r_wrap.get("row_idx", nq_idx) if isinstance(r_wrap, dict) else nq_idx
            nq_idx += 1
            stats["google-research-datasets/nq_open"]["rawScanned"] += 1
            q_raw = str(row.get("question", "")).strip()
            if q_raw and not q_raw.endswith("?"):
                q_raw = q_raw + "?"
            ans_list = [str(a).strip() for a in (row.get("answer") or []) if str(a).strip()]
            if not q_raw or not ans_list:
                stats["google-research-datasets/nq_open"]["droppedFormatOrFilter"] += 1
                continue
            use_prefix = (nq_idx % 2 == 1) and len(pc_public_prefixes) > 0
            if use_prefix:
                pref = pc_public_prefixes[pf_cursor % len(pc_public_prefixes)]
                pf_cursor += 1
                turns = [*pref["turns"], q_raw]
                kind = "public_after_told_facts"
            else:
                turns = [q_raw]
                kind = "public_knowledge"
            emit({
                "id": f"v7-nq-{row_idx:05d}",
                "group": "encyclopedic_kb",
                "kind": kind,
                "sourceDataset": "google-research-datasets/nq_open",
                "sourceSplit": "train",
                "sourceLicense": "CC-BY-SA-3.0",
                "sourceItemId": f"nq_open_train_{row_idx}",
                "turns": turns,
                "goldKind": "answer",
                "goldAnswers": ans_list,
                "rivalAnswers": [],
            })

    # =========================================================================
    # 5A. ProofWriter train (CC-BY-4.0) & ProntoQA train seeds 20261235/20261236 (Apache-2.0)
    # =========================================================================
    init_stat("tasksource/proofwriter", "CC-BY-4.0")
    pw_files = sorted(CACHE_DIR.glob("hf_tasksource_proofwriter_default_train_*.json"))
    pw_seen_ids = set()
    for pwf in pw_files:
        record_hash(f"tasksource/proofwriter:{pwf.name}", pwf)
        doc = json.loads(pwf.read_text(encoding="utf-8"))
        for r_wrap in iter_hf_rows(doc):
            row = r_wrap["row"] if isinstance(r_wrap, dict) and "row" in r_wrap else r_wrap
            stats["tasksource/proofwriter"]["rawScanned"] += 1
            pid = str(row.get("id", ""))
            q_raw = str(row.get("question", "")).strip()
            dedup_key = f"{pid}||{q_raw}"
            if not pid or not q_raw or dedup_key in pw_seen_ids:
                stats["tasksource/proofwriter"]["droppedFormatOrFilter"] += 1
                continue
            pw_seen_ids.add(dedup_key)
            theory_sents = split_sentences_verbatim(row.get("theory", ""))
            ans = str(row.get("answer", "")).strip().lower()
            if not theory_sents or ans not in ("true", "false", "unknown"):
                stats["tasksource/proofwriter"]["droppedFormatOrFilter"] += 1
                continue
            q_turn = q_raw if q_raw.endswith("?") else f"True or false: {q_raw}"
            turns = group_sentences_into_turns([*theory_sents, q_turn], rng, max_setup_turns=4)
            if ans == "true":
                gk, ga, ra = "answer", ["yes", "true"], ["no", "false"]
            elif ans == "false":
                gk, ga, ra = "answer", ["no", "false"], ["yes", "true"]
            else:
                gk, ga, ra = "open_world_unknown", ["unknown"], ["yes", "no", "true", "false"]
            emit({
                "id": f"v7-pw-{len(pw_seen_ids):05d}",
                "group": "rules_deduction",
                "kind": "rules_deduction",
                "sourceDataset": "tasksource/proofwriter",
                "sourceSplit": "train",
                "sourceLicense": "CC-BY-4.0",
                "sourceItemId": pid,
                "turns": turns,
                "goldKind": gk,
                "goldAnswers": ga,
                "rivalAnswers": ra,
            })

    init_stat("asaparov/prontoqa", "Apache-2.0")
    pqa_files = ensure_prontoqa_seeds(OUT_DIR)
    pqa_idx = 0
    for pqaf in pqa_files:
        record_hash(f"asaparov/prontoqa:{pqaf.name}", pqaf)
        doc = json.loads(pqaf.read_text(encoding="utf-8"))
        seed_tag = "20261235" if "20261235" in pqaf.name else "20261236"
        hop_tag = pqaf.name.split("hop")[0]
        for ex_key, ex_val in doc.items():
            stats["asaparov/prontoqa"]["rawScanned"] += 1
            te = ex_val.get("test_example", {})
            prem_sents = split_sentences_verbatim(te.get("question", ""))
            query_str = str(te.get("query", "")).strip()
            ans = str(te.get("answer", "")).strip().lower()
            if not prem_sents or not query_str or ans not in ("true", "false"):
                stats["asaparov/prontoqa"]["droppedFormatOrFilter"] += 1
                continue
            pqa_idx += 1
            turns = group_sentences_into_turns([*prem_sents, query_str], rng, max_setup_turns=4)
            ga = ["yes", "true"] if ans == "true" else ["no", "false"]
            ra = ["no", "false"] if ans == "true" else ["yes", "true"]
            emit({
                "id": f"v7-pqa-{pqa_idx:05d}",
                "group": "rules_deduction",
                "kind": "rules_deduction",
                "sourceDataset": "asaparov/prontoqa",
                "sourceSplit": "train",
                "sourceLicense": "Apache-2.0",
                "sourceItemId": f"prontoqa_seed{seed_tag}_{hop_tag}hop_{ex_key}",
                "turns": turns,
                "goldKind": "answer",
                "goldAnswers": ga,
                "rivalAnswers": ra,
            })

    # =========================================================================
    # 5B. NLGraph train (MIT) & GraphQA zero_shot_train (CC-BY-4.0)
    # =========================================================================
    init_stat("Arthur-Heng/NLGraph", "MIT")
    nlg_conn_path = CACHE_DIR / "nlgraph_connectivity_train.json"
    nlg_sp_path = CACHE_DIR / "nlgraph_shortest_path_train.json"
    record_hash("Arthur-Heng/NLGraph:connectivity_train", nlg_conn_path)
    record_hash("Arthur-Heng/NLGraph:shortest_path_train", nlg_sp_path)

    nlg_conn = json.loads(nlg_conn_path.read_text(encoding="utf-8"))
    for k, item in nlg_conn.items():
        stats["Arthur-Heng/NLGraph"]["rawScanned"] += 1
        q_full = item.get("question", "")
        ans_raw = item.get("answer", "").lower()
        edges = re.findall(r"\((\d+)\s*,\s*(\d+)\)", q_full.split("Graph:", 1)[-1] if "Graph:" in q_full else "")
        qm = re.search(r"Q:\s*([^\n]+)", q_full)
        if not edges or len(edges) > 24 or not qm:
            stats["Arthur-Heng/NLGraph"]["droppedFormatOrFilter"] += 1
            continue
        q_line = qm.group(1).strip()
        all_nodes = sorted({int(u) for u, v in edges} | {int(v) for u, v in edges} | {int(x) for x in re.findall(r"node\s+(\d+)", q_line, re.I)})
        header = f"Consider an undirected graph with nodes {', '.join(str(n) for n in all_nodes[:-1])} and {all_nodes[-1]}."
        edge_sents = [f"Node {u} is connected to node {v}." for u, v in edges]
        edge_turns = [" ".join(edge_sents[i : i + 6]) for i in range(0, len(edge_sents), 6)]
        is_yes = "answer is yes" in ans_raw or ans_raw.strip().startswith("yes")
        emit({
            "id": f"v7-nlgc-{int(k):05d}",
            "group": "graphs_in_words",
            "kind": "graphs_in_words",
            "sourceDataset": "Arthur-Heng/NLGraph",
            "sourceSplit": "train",
            "sourceLicense": "MIT",
            "sourceItemId": f"nlgraph_connectivity_train_{k}",
            "closedWorldGraph": True,
            "turns": [header, *edge_turns, q_line],
            "goldKind": "answer",
            "goldAnswers": ["yes"] if is_yes else ["no"],
            "rivalAnswers": ["no"] if is_yes else ["yes"],
        })

    nlg_sp = json.loads(nlg_sp_path.read_text(encoding="utf-8"))
    for k, item in nlg_sp.items():
        stats["Arthur-Heng/NLGraph"]["rawScanned"] += 1
        q_full = item.get("question", "")
        ans_raw = item.get("answer", "")
        w_edges = re.findall(r"an edge between node (\d+) and node (\d+) with weight (\d+)", q_full, re.I)
        qm = re.search(r"Q:\s*([^\n]+)", q_full)
        wm = re.search(r"total weight of (\d+)", ans_raw, re.I)
        if not w_edges or len(w_edges) > 24 or not qm or not wm:
            stats["Arthur-Heng/NLGraph"]["droppedFormatOrFilter"] += 1
            continue
        gold_w = wm.group(1)
        q_line = qm.group(1).strip()
        edge_sents = [f"Node {u} is connected to node {v} with weight {w}." for u, v, w in w_edges]
        edge_turns = [" ".join(edge_sents[i : i + 6]) for i in range(0, len(edge_sents), 6)]
        rivals = list(dict.fromkeys(w for _, _, w in w_edges if w != gold_w))
        emit({
            "id": f"v7-nlgs-{int(k):05d}",
            "group": "graphs_in_words",
            "kind": "graphs_in_words",
            "sourceDataset": "Arthur-Heng/NLGraph",
            "sourceSplit": "train",
            "sourceLicense": "MIT",
            "sourceItemId": f"nlgraph_shortest_path_train_{k}",
            "closedWorldGraph": True,
            "turns": [*edge_turns, q_line],
            "goldKind": "answer",
            "goldAnswers": [gold_w],
            "rivalAnswers": rivals,
        })

    init_stat("baharef/GraphQA", "CC-BY-4.0")
    gqa_files = sorted(CACHE_DIR.glob("hf_baharef_GraphQA_*_zero_shot_train_*.json"))
    gqa_idx = 0
    for gqf in gqa_files:
        record_hash(f"baharef/GraphQA:{gqf.name}", gqf)
        task_tag = gqf.name.split("GraphQA_")[1].split("_zero_shot")[0]
        doc = json.loads(gqf.read_text(encoding="utf-8"))
        for r_wrap in iter_hf_rows(doc):
            row = r_wrap["row"] if isinstance(r_wrap, dict) and "row" in r_wrap else r_wrap
            r_idx = r_wrap.get("row_idx", gqa_idx) if isinstance(r_wrap, dict) else gqa_idx
            gqa_idx += 1
            stats["baharef/GraphQA"]["rawScanned"] += 1
            q_full = row.get("question", "")
            ans_raw = str(row.get("answer", "")).strip().rstrip(".")
            hm = re.search(r"(G describes a graph among nodes [^\n.]+\.)", q_full)
            edges_line = q_full.split("The edges in G are:", 1)[-1].split("\n")[0] if "The edges in G are:" in q_full else ""
            edges = re.findall(r"\((\d+)\s*,\s*(\d+)\)", edges_line)
            qm = re.search(r"Q:\s*([^\n]+)", q_full)
            if not hm or not edges or len(edges) > 24 or not qm:
                stats["baharef/GraphQA"]["droppedFormatOrFilter"] += 1
                continue
            q_line = qm.group(1).strip()
            edge_sents = [f"Node {u} is connected to node {v}." for u, v in edges]
            edge_turns = [" ".join(edge_sents[i : i + 6]) for i in range(0, len(edge_sents), 6)]
            if ans_raw.lower() in ("yes", "no"):
                ga = [ans_raw.lower()]
                ra = ["no"] if ans_raw.lower() == "yes" else ["yes"]
            elif re.match(r"^\d+$", ans_raw):
                ga = [ans_raw]
                ra = [str(n) for n in range(1, 8) if str(n) != ans_raw]
            else:
                stats["baharef/GraphQA"]["droppedFormatOrFilter"] += 1
                continue
            emit({
                "id": f"v7-gqa-{gqa_idx:05d}",
                "group": "graphs_in_words",
                "kind": "graphs_in_words",
                "sourceDataset": "baharef/GraphQA",
                "sourceSplit": "train",
                "sourceLicense": "CC-BY-4.0",
                "sourceItemId": f"graphqa_{task_tag}_train_{r_idx}",
                "closedWorldGraph": True,
                "turns": [hm.group(1), *edge_turns, q_line],
                "goldKind": "answer",
                "goldAnswers": ga,
                "rivalAnswers": ra,
            })

    # =========================================================================
    # 5C. StepGame train (MIT) & SpaRTUN train (MIT)
    # =========================================================================
    ALL_SPATIAL_DIRS = ["above", "below", "left", "right", "upper-left", "upper-right", "lower-left", "lower-right", "overlap"]
    init_stat("tasksource/stepgame", "MIT")
    sg_files = sorted(CACHE_DIR.glob("hf_tasksource_stepgame_default_train_*.json"))
    sg_idx = 0
    for sgf in sg_files:
        record_hash(f"tasksource/stepgame:{sgf.name}", sgf)
        doc = json.loads(sgf.read_text(encoding="utf-8"))
        for r_wrap in iter_hf_rows(doc):
            row = r_wrap["row"] if isinstance(r_wrap, dict) and "row" in r_wrap else r_wrap
            r_idx = r_wrap.get("row_idx", sg_idx) if isinstance(r_wrap, dict) else sg_idx
            sg_idx += 1
            stats["tasksource/stepgame"]["rawScanned"] += 1
            story_sents = split_sentences_verbatim(row.get("story", ""))
            q_raw = str(row.get("question", "")).strip()
            lbl = str(row.get("label", "")).strip().lower()
            if not story_sents or not q_raw or lbl not in ALL_SPATIAL_DIRS:
                stats["tasksource/stepgame"]["droppedFormatOrFilter"] += 1
                continue
            ga = [lbl] if "-" not in lbl else [lbl, lbl.replace("-", " ")]
            # Exclude bare substring 'left'/'right' from rivals of 'upper-left' because '-' is a regex word boundary!
            ra = [d for d in ALL_SPATIAL_DIRS if d != lbl and d not in lbl]
            turns = group_sentences_into_turns([*story_sents, q_raw], rng, max_setup_turns=4)
            emit({
                "id": f"v7-sg-{sg_idx:05d}",
                "group": "spatial_relations",
                "kind": "spatial_relations",
                "sourceDataset": "tasksource/stepgame",
                "sourceSplit": "train",
                "sourceLicense": "MIT",
                "sourceItemId": f"stepgame_train_{sgf.stem}_{r_idx}",
                "turns": turns,
                "goldKind": "answer",
                "goldAnswers": ga,
                "rivalAnswers": ra,
            })

    init_stat("tasksource/SpaRTUN", "MIT")
    sp_files = sorted(CACHE_DIR.glob("hf_tasksource_SpaRTUN_default_train_*.json"))
    sp_idx = 0
    for spf in sp_files:
        record_hash(f"tasksource/SpaRTUN:{spf.name}", spf)
        doc = json.loads(spf.read_text(encoding="utf-8"))
        for r_wrap in iter_hf_rows(doc):
            row = r_wrap["row"] if isinstance(r_wrap, dict) and "row" in r_wrap else r_wrap
            r_idx = r_wrap.get("row_idx", sp_idx) if isinstance(r_wrap, dict) else sp_idx
            sp_idx += 1
            stats["tasksource/SpaRTUN"]["rawScanned"] += 1
            story_sents = split_sentences_verbatim(row.get("story", ""))
            q_raw = str(row.get("question", "")).strip()
            ans_list = [str(a).strip().lower() for a in (row.get("answer") or []) if str(a).strip()]
            cands_list = [str(c).strip().lower() for c in (row.get("candidate_answers") or []) if str(c).strip()]
            if not story_sents or not q_raw or len(ans_list) != 1:
                stats["tasksource/SpaRTUN"]["droppedFormatOrFilter"] += 1
                continue
            ans0 = ans_list[0]
            if ans0 in ("dc", "ec", "po", "tpp", "ntpp", "tppi", "ntppi"):
                stats["tasksource/SpaRTUN"]["droppedFormatOrFilter"] += 1
                continue
            ra = [c for c in cands_list if c not in ans_list and c not in ("dc", "ec", "po", "tpp", "ntpp", "tppi", "ntppi") and c not in ans0]
            turns = group_sentences_into_turns([*story_sents, q_raw], rng, max_setup_turns=4)
            emit({
                "id": f"v7-spartun-{sp_idx:05d}",
                "group": "spatial_relations",
                "kind": "spatial_relations",
                "sourceDataset": "tasksource/SpaRTUN",
                "sourceSplit": "train",
                "sourceLicense": "MIT",
                "sourceItemId": f"spartun_train_{spf.stem}_{r_idx}",
                "turns": turns,
                "goldKind": "answer",
                "goldAnswers": [ans0],
                "rivalAnswers": ra,
            })

    # =========================================================================
    # 5D. TRACIE train (Apache-2.0), bAbI train Tasks 1,2,3,14,17,18 (BSD), ToMi train (MIT/BSD)
    # =========================================================================
    tracie_path = CACHE_DIR / "pq_tasksource_tracie_default_train_0.parquet"
    record_hash("tasksource/tracie:train", tracie_path)
    init_stat("tasksource/tracie", "Apache-2.0")
    tracie_table = pq.read_table(tracie_path)
    for i in range(tracie_table.num_rows):
        stats["tasksource/tracie"]["rawScanned"] += 1
        prem = str(tracie_table["premise"][i].as_py() or "").strip()
        hyp = re.sub(r"\s+", " ", str(tracie_table["hypothesis"][i].as_py() or "")).strip().rstrip(".")
        ans = str(tracie_table["answer"][i].as_py() or "").strip().lower()
        prem_sents = split_sentences_verbatim(prem)
        if not prem_sents or not hyp or ans not in ("entailment", "contradiction", "not-entailment"):
            stats["tasksource/tracie"]["droppedFormatOrFilter"] += 1
            continue
        is_ent = ans == "entailment"
        turns = group_sentences_into_turns([*prem_sents, f"True or false: {hyp}."], rng, max_setup_turns=4)
        emit({
            "id": f"v7-tracie-{i:05d}",
            "group": "time_and_comparisons",
            "kind": "time_and_comparisons",
            "sourceDataset": "tasksource/tracie",
            "sourceSplit": "train",
            "sourceLicense": "Apache-2.0",
            "sourceItemId": f"tracie_train_{i}",
            "turns": turns,
            "goldKind": "answer",
            "goldAnswers": ["yes", "true"] if is_ent else ["no", "false"],
            "rivalAnswers": ["no", "false"] if is_ent else ["yes", "true"],
        })

    babi_path = CACHE_DIR / "pq_Muennighoff_babi_default_train_0.parquet"
    record_hash("Muennighoff/babi:train", babi_path)
    init_stat("Muennighoff/babi", "BSD-3-Clause")
    babi_table = pq.read_table(babi_path)
    ALLOWED_BABI_TASKS = {1, 2, 3, 14, 17, 18}
    for i in range(babi_table.num_rows):
        tk = int(babi_table["task"][i].as_py())
        if tk not in ALLOWED_BABI_TASKS:
            continue
        stats["Muennighoff/babi"]["rawScanned"] += 1
        passage = str(babi_table["passage"][i].as_py() or "").strip()
        q_raw = str(babi_table["question"][i].as_py() or "").strip()
        ans = str(babi_table["answer"][i].as_py() or "").strip().lower()
        lines = [l.strip() for l in passage.splitlines() if l.strip()]
        if not lines or not q_raw or not ans:
            stats["Muennighoff/babi"]["droppedFormatOrFilter"] += 1
            continue
        turns = group_sentences_into_turns([*lines, q_raw], rng, max_setup_turns=4)
        if ans in ("yes", "no"):
            ga = [ans]
            ra = ["no"] if ans == "yes" else ["yes"]
        else:
            ga = [ans]
            # Extract other location words after "to the " / "in the " in the passage as rival answers
            locs = re.findall(r"\b(?:to|in|into)\s+the\s+([a-z]+)\b", passage.lower())
            ra = list(dict.fromkeys(l for l in locs if l != ans))
        kind = "moved_objects_and_beliefs" if tk in (1, 2, 3) else "time_and_comparisons"
        emit({
            "id": f"v7-babi-t{tk}-{i:05d}",
            "group": kind,
            "kind": kind,
            "sourceDataset": "Muennighoff/babi",
            "sourceSplit": "train",
            "sourceLicense": "BSD-3-Clause",
            "sourceItemId": f"babi_task{tk}_train_{i}",
            "babiTask": tk,
            "turns": turns,
            "goldKind": "answer",
            "goldAnswers": ga,
            "rivalAnswers": ra,
        })

    tomi_zip_path = CACHE_DIR / "tomi_balanced_story_types_train_src.zip"
    record_hash("facebookresearch/ToMi:fb_all_train", tomi_zip_path)
    init_stat("facebookresearch/ToMi", "MIT")
    with zipfile.ZipFile(tomi_zip_path) as zf:
        raw_lines = zf.read("tomi_balanced_story_types/fb_all_train.txt").decode("utf-8").splitlines()
        trace_lines = zf.read("tomi_balanced_story_types/fb_all_train.trace").decode("utf-8").splitlines()

    stories = []
    cur_story = []
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+)\s+(.*)$", line)
        if not m:
            continue
        lnum = int(m.group(1))
        rest = m.group(2)
        if lnum == 1 and cur_story:
            stories.append(cur_story)
            cur_story = []
        cur_story.append(rest)
    if cur_story:
        stories.append(cur_story)

    # Scan all ToMi stories stratified across story trace categories
    tomi_by_cat = {}
    for idx, st in enumerate(stories):
        tr = trace_lines[idx] if idx < len(trace_lines) else "other"
        cat = tr.split(",")[-2] if "," in tr else tr
        tomi_by_cat.setdefault(cat, []).append((idx, st, tr))

    selected_tomi = []
    for cat in sorted(tomi_by_cat.keys()):
        selected_tomi.extend(tomi_by_cat[cat])

    for idx, st, tr in selected_tomi:
        stats["facebookresearch/ToMi"]["rawScanned"] += 1
        q_tab = st[-1].split("\t")
        if len(q_tab) < 2:
            stats["facebookresearch/ToMi"]["droppedFormatOrFilter"] += 1
            continue
        setup_raw = []
        for s_line in st[:-1]:
            clean_s = s_line.replace("_", " ").strip()
            if clean_s and not clean_s.endswith("."):
                clean_s += "."
            setup_raw.append(clean_s)
        q_str = q_tab[0].replace("_", " ").strip()
        ans_str = q_tab[1].replace("_", " ").strip().lower()
        joined_setup = " ".join(setup_raw).lower()
        locs = re.findall(r"\b(?:in|to|entered|exited)\s+the\s+([a-z]+(?:\s+[a-z]+)?)\b", joined_setup)
        rivals = list(dict.fromkeys(l for l in locs if l != ans_str and l not in ans_str and ans_str not in l))
        turns = group_sentences_into_turns([*setup_raw, q_str], rng, max_setup_turns=4)
        emit({
            "id": f"v7-tomi-{idx:05d}",
            "group": "moved_objects_and_beliefs",
            "kind": "moved_objects_and_beliefs",
            "sourceDataset": "facebookresearch/ToMi",
            "sourceSplit": "train",
            "sourceLicense": "MIT",
            "sourceItemId": f"tomi_fb_all_train_{idx}",
            "tomiTrace": tr,
            "turns": turns,
            "goldKind": "answer",
            "goldAnswers": [ans_str],
            "rivalAnswers": rivals,
        })

    cand_path = OUT_DIR / "candidates.jsonl"
    with cand_path.open("w", encoding="utf-8") as out_f:
        for c in candidates:
            out_f.write(json.dumps(c, ensure_ascii=False) + "\n")

    meta_out = {
        "seed": SEED,
        "totalCandidates": len(candidates),
        "personaQuestionsPool": len(pc_questions),
        "bookingQuestionsBySlot": {k: len(v) for k, v in booking_questions_by_slot.items()},
        "leakIndex": {
            "filesIndexed": leak_idx["files"],
            "forbiddenIds": len(leak_idx["ids"]),
            "forbiddenTurns": len(leak_idx["turns"]),
            "forbiddenFiveGrams": len(leak_idx["five_grams"]),
        },
        "sourceHashes": source_hashes,
        "perSourceExtraction": stats,
    }
    (OUT_DIR / "extraction-stats.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"totalCandidates": len(candidates), "perSource": {k: v["emittedCandidates"] for k, v in stats.items()}}, indent=2))


if __name__ == "__main__":
    main()
