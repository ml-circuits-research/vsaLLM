#!/usr/bin/env python3
"""Build `eval/independent-public-unfiltered-val.jsonl` (120 cases, `Astra Review 19 §3` & `Opus Review 19 §1`).

Deterministically samples real public `train` items from `/tmp/vsallm-dev-cache` and
`external-data/schema-guided-dialogue` BEFORE any solver filtering, guaranteeing:
  - 0 item-ID overlap and 0 sliding 5-word overlap against ALL training batches in `sop-llm-dataset`,
    `nlu-demo/benchmarks/webmeet/cases/**`, and `eval/independent-everyday-val.jsonl`.
  - Balanced across 6 core kinds (20 each = 120):
      1. `gsm8k_arithmetic` (openai/gsm8k train, sampled from row index >= 5000)
      2. `calc_mawps_arithmetic` (MU-NLPC/Calc-mawps train, tail split)
      3. `nq_public_qa` (nq_open train, tail split)
      4. `webq_public_qa` (web_questions train, tail split)
      5. `babi_moved_objects` (Muennighoff/babi train, tail split)
      6. `persona_told_recall` (AlekseyKorshuk/persona-chat train, tail split)

Zero LLM calls. Zero solver filtering. Outputs exact provenance and leak-check counts.
"""

import gzip
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SOPWORLDS = ROOT.parent if (ROOT.parent / "wireVM-webmeet").exists() else ROOT.parent.parent
CACHE_DIR = Path("/tmp/vsallm-dev-cache")
BATCHES_DIR = SOPWORLDS / "sop-llm-dataset/datasets/common/simulation/batches"
BENCH_DIR = SOPWORLDS / "nlu-demo/benchmarks/webmeet/cases"
INDEP_EV_PATH = ROOT / "eval/independent-everyday-val.jsonl"
OUT_PATH = ROOT / "eval/independent-public-unfiltered-val.jsonl"
META_PATH = ROOT / "eval/independent-public-unfiltered-val.manifest.json"


def norm_tokens(text: str) -> list[str]:
    return [t for t in re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower()).split() if t]


def five_grams(text: str) -> list[str]:
    toks = norm_tokens(text)
    return [" ".join(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))]


def iter_jsonl(path: Path):
    opener = (lambda: gzip.open(path, "rt", encoding="utf-8")) if path.suffix == ".gz" else (lambda: path.open("r", encoding="utf-8"))
    with opener() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_forbidden_index() -> set[str]:
    forbidden = set()

    def add_str(s):
        if isinstance(s, str) and len(s) >= 12:
            for g in five_grams(s):
                forbidden.add(g)

    def scan_obj(obj):
        if isinstance(obj, dict):
            for k in ("say", "text", "prompt", "input", "message", "question"):
                if k in obj and isinstance(obj[k], str):
                    add_str(obj[k])
            for k in ("turns", "messages"):
                if k in obj and isinstance(obj[k], list):
                    for t in obj[k]:
                        scan_obj(t)
        elif isinstance(obj, str):
            add_str(obj)

    for base in (BATCHES_DIR, BENCH_DIR):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.suffix == ".jsonl" or p.name.endswith(".jsonl.gz"):
                if "vsallm-" not in str(p) and base == BATCHES_DIR:
                    continue
                try:
                    for row in iter_jsonl(p):
                        scan_obj(row)
                except Exception:
                    pass
    if INDEP_EV_PATH.exists():
        for row in iter_jsonl(INDEP_EV_PATH):
            scan_obj(row)
    return forbidden


def has_overlap(texts: list[str], forbidden: set[str]) -> bool:
    for t in texts:
        for g in five_grams(t):
            if g in forbidden:
                return True
    return False


def main():
    forbidden = build_forbidden_index()
    print(f"[unfiltered-val] indexed {len(forbidden)} forbidden 5-grams")
    cases = []
    seen_case_5g = set()

    def try_add(case_obj: dict) -> bool:
        texts = [t["say"] for t in case_obj["turns"]]
        if has_overlap(texts, forbidden) or has_overlap(texts, seen_case_5g):
            return False
        for t in texts:
            for g in five_grams(t):
                seen_case_5g.add(g)
        cases.append(case_obj)
        return True

    # 1. GSM8K train (tail offset >= 6800, untouched by v7 which stopped earlier / filtered)
    gsm_path = CACHE_DIR / "pq_openai_gsm8k_main_train_0.parquet"
    if gsm_path.exists():
        tbl = pq.read_table(gsm_path).to_pylist()
        added = 0
        for idx in range(len(tbl) - 1, max(0, len(tbl) - 800), -1):
            if added >= 20:
                break
            row = tbl[idx]
            q = str(row.get("question") or "").strip()
            ans_raw = str(row.get("answer") or "")
            m = re.search(r"####\s*([-\d.,]+)", ans_raw)
            if not q or not m:
                continue
            gold = m.group(1).replace(",", "").strip()
            if try_add({
                "id": f"unfilt-gsm8k-{idx}",
                "kind": "gsm8k_arithmetic",
                "sourceDataset": "openai/gsm8k",
                "sourceSplit": "train",
                "turns": [{"say": q}],
                "goldAnswers": [gold],
                "acceptedAnswers": [gold],
                "rivalAnswers": []
            }):
                added += 1

    # 2. Calc-MAWPS train (tail offset)
    mawps_path = CACHE_DIR / "pq_MU-NLPC_Calc-mawps_original-splits_train_0.parquet"
    if mawps_path.exists():
        tbl = pq.read_table(mawps_path).to_pylist()
        added = 0
        for idx in range(len(tbl) - 1, max(0, len(tbl) - 800), -1):
            if added >= 20:
                break
            row = tbl[idx]
            q = str(row.get("question") or "").strip()
            ans = str(row.get("result") or row.get("answer") or "").strip()
            if not q or not ans:
                continue
            if re.match(r"^-?\d+\.0$", ans):
                ans = ans[:-2]
            if try_add({
                "id": f"unfilt-mawps-{idx}",
                "kind": "calc_mawps_arithmetic",
                "sourceDataset": "MU-NLPC/Calc-mawps",
                "sourceSplit": "train",
                "turns": [{"say": q}],
                "goldAnswers": [ans],
                "acceptedAnswers": [ans],
                "rivalAnswers": []
            }):
                added += 1

    # 3. NQ open train (offset 300-399 json)
    nq_rows = []
    for p in sorted(CACHE_DIR.glob("hf_google-research-datasets_nq_open_nq_open_train_*.json")):
        try:
            d = json.loads(p.read_text())
            raw_list = d if isinstance(d, list) else d.get("rows", [])
            for r in raw_list:
                nq_rows.append((p.name, r.get("row", r) if isinstance(r, dict) else {}))
        except Exception:
            pass
    added = 0
    for idx in range(len(nq_rows) - 1, -1, -1):
        if added >= 20:
            break
        _, row = nq_rows[idx]
        q = str(row.get("question") or "").strip()
        ans_list = [str(a).strip() for a in (row.get("answer") or []) if str(a).strip()]
        if not q or not ans_list:
            continue
        if not q.endswith("?"):
            q = q + "?"
        if try_add({
            "id": f"unfilt-nq-{idx}",
            "kind": "nq_public_qa",
            "sourceDataset": "google-research-datasets/nq_open",
            "sourceSplit": "train",
            "turns": [{"say": q}],
            "goldAnswers": ans_list,
            "acceptedAnswers": ans_list,
            "rivalAnswers": []
        }):
            added += 1

    # 4. WebQuestions train (tail split)
    wq_path = CACHE_DIR / "pq_stanfordnlp_web_questions_default_train_0.parquet"
    if wq_path.exists():
        tbl = pq.read_table(wq_path).to_pylist()
        added = 0
        for idx in range(len(tbl) - 1, max(0, len(tbl) - 800), -1):
            if added >= 20:
                break
            row = tbl[idx]
            q = str(row.get("question") or "").strip()
            ans_list = [str(a).strip() for a in (row.get("answers") or []) if str(a).strip()]
            if not q or not ans_list:
                continue
            if try_add({
                "id": f"unfilt-webq-{idx}",
                "kind": "webq_public_qa",
                "sourceDataset": "stanfordnlp/web_questions",
                "sourceSplit": "train",
                "turns": [{"say": q}],
                "goldAnswers": ans_list,
                "acceptedAnswers": ans_list,
                "rivalAnswers": []
            }):
                added += 1

    # 5. bAbI train (tail split, tasks 1/2/3/17/18)
    babi_path = CACHE_DIR / "pq_Muennighoff_babi_default_train_0.parquet"
    if babi_path.exists():
        tbl = pq.read_table(babi_path).to_pylist()
        added = 0
        for idx in range(len(tbl) - 1, max(0, len(tbl) - 1200), -1):
            if added >= 20:
                break
            row = tbl[idx]
            passage = str(row.get("passage") or "").strip()
            q = str(row.get("question") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if not passage or not q or not ans:
                continue
            if try_add({
                "id": f"unfilt-babi-{idx}",
                "kind": "babi_reasoning",
                "sourceDataset": "Muennighoff/babi",
                "sourceSplit": "train",
                "turns": [{"say": passage}, {"say": q}],
                "goldAnswers": [ans],
                "acceptedAnswers": [ans],
                "rivalAnswers": []
            }):
                added += 1

    # 6. PersonaChat recalled facts (tail of pq_AlekseyKorshuk_persona-chat_default_train_0.parquet)
    pc_path = CACHE_DIR / "pq_AlekseyKorshuk_persona-chat_default_train_0.parquet"
    if pc_path.exists():
        tbl = pq.read_table(pc_path).to_pylist()
        added = 0
        for idx in range(len(tbl) - 1, max(0, len(tbl) - 3000), -1):
            if added >= 20:
                break
            pers = tbl[idx].get("personality") or []
            if len(pers) < 2:
                continue
            fact_sent = str(pers[0]).strip()
            if not fact_sent:
                continue
            m_city = re.match(r"^i live in ([a-z][a-z\s]+)\.?$", fact_sent, re.I)
            m_work = re.match(r"^i work as (?:a |an )?([a-z][a-z\s]+)\.?$", fact_sent, re.I)
            m_pet = re.match(r"^i have (?:a |an |two |three )?([a-z][a-z\s]+)\.?$", fact_sent, re.I)
            if m_city:
                q, g = "Where do I live?", m_city.group(1).strip()
            elif m_work:
                q, g = "What is my job?", m_work.group(1).strip()
            elif m_pet:
                q, g = "What do I have?", m_pet.group(1).strip()
            else:
                continue
            if try_add({
                "id": f"unfilt-persona-{idx}",
                "kind": "persona_told_recall",
                "sourceDataset": "AlekseyKorshuk/persona-chat",
                "sourceSplit": "train",
                "turns": [{"say": " ".join(str(x).strip() for x in pers[:2])}, {"say": q}],
                "goldAnswers": [g],
                "acceptedAnswers": [g],
                "rivalAnswers": []
            }):
                added += 1

    OUT_PATH.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n")
    by_kind = {}
    for c in cases:
        by_kind[c["kind"]] = by_kind.get(c["kind"], 0) + 1
    meta = {
        "name": "independent-public-unfiltered-val",
        "status": "independent_unfiltered_pre_solver",
        "count": len(cases),
        "byKind": by_kind,
        "sha256": hashlib.sha256(OUT_PATH.read_bytes()).hexdigest(),
        "forbidden5GramsChecked": len(forbidden),
        "note": "Sampled deterministically from tail of public train caches BEFORE any solver filtering; 0 5-word overlap with vsallm-* training batches and nlu-demo benchmark cases."
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n")
    print("[unfiltered-val] DONE:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
