#!/usr/bin/env python3
"""Prepare and freeze canonical datasets for Conformal Uncertainty in Reasoning LLMs.

Downloads:
  1. TIGER-Lab/MMLU-Pro (test split, 14 disciplines, up to 10 choices)
  2. Metric-AI/mmlu-pro-hy-test (1,000 Armenian 10-choice MMLU-Pro items)
  3. Metric-AI/ArmBench-LLM-data MCQA configs (mmlu_pro + native 4-choice MCQA)

Creates deterministic, stratified splits with strict non-overlap:
  - mmlu_pro_dev50.jsonl: 50 stratified items for locking prompt/prefix/temperature (discarded before cal/test)
  - mmlu_pro_pilot200.jsonl: 200 stratified items from remaining pool
  - mmlu_pro_eval_pool.jsonl: all remaining non-dev items (includes pilot200 as an indexed subset)
  - armbench_mmlu_pro_hy_full.jsonl: all clean items from Metric-AI/mmlu-pro-hy-test (excluding dev50 question_ids)
  - armbench_mmlu_pro_hy_pilot200.jsonl: 200 stratified items from Armenian MMLU-Pro
  - armbench_native_mcqa_full.jsonl: all clean native Armenian MCQA items across ArmBench-LLM-data configs
  - manifest.json: full summary statistics + SHA-256 hashes
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset

LETTERS = "ABCDEFGHIJ"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha256_file(path)


def stratified_sample(
    rows: list[dict[str, Any]],
    n_total: int,
    strata_key: str,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Proportional stratified sample without replacement, minimum 1 per non-empty stratum."""
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_stratum[str(r[strata_key])].append(r)

    strata = sorted(by_stratum.keys())
    for s in strata:
        rng.shuffle(by_stratum[s])

    total_avail = len(rows)
    if n_total >= total_avail:
        return list(rows), []

    # Proportional allocation with largest-remainder method, ensuring >=1 if possible.
    raw = {s: len(by_stratum[s]) * n_total / total_avail for s in strata}
    alloc = {s: max(1, int(raw[s])) if len(strata) <= n_total else int(raw[s]) for s in strata}
    alloc = {s: min(alloc[s], len(by_stratum[s])) for s in strata}

    # Adjust to hit n_total exactly.
    cur = sum(alloc.values())
    if cur < n_total:
        order = sorted(strata, key=lambda s: (raw[s] - int(raw[s]), s), reverse=True)
        for s in order:
            if cur >= n_total:
                break
            if alloc[s] < len(by_stratum[s]):
                alloc[s] += 1
                cur += 1
    elif cur > n_total:
        order = sorted(strata, key=lambda s: (raw[s] - int(raw[s]), s))
        for s in order:
            if cur <= n_total:
                break
            if alloc[s] > 1:
                alloc[s] -= 1
                cur -= 1

    picked: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    for s in strata:
        k = alloc[s]
        picked.extend(by_stratum[s][:k])
        rest.extend(by_stratum[s][k:])

    # Deterministic canonical order by item_id
    picked.sort(key=lambda r: str(r["item_id"]))
    rest.sort(key=lambda r: str(r["item_id"]))
    return picked, rest


def normalize_mmlu_pro_row(row: dict[str, Any], lang: str = "en") -> dict[str, Any] | None:
    if lang == "hy":
        question = (row.get("question_arm") or "").strip()
        options = row.get("options_arm") or []
    else:
        question = (row.get("question") or "").strip()
        options = row.get("options") or []

    options = [str(o).strip() for o in options if str(o).strip() != ""]
    ans_idx = int(row["answer_index"])
    if not question or len(options) < 2 or len(options) > 10:
        return None
    if not (0 <= ans_idx < len(options)):
        return None
    ans_letter = LETTERS[ans_idx]
    if str(row.get("answer", "")).strip().upper() != ans_letter:
        return None

    return {
        "item_id": f"mmlu_pro_{lang}_{row['question_id']}",
        "question_id": int(row["question_id"]),
        "dataset": "mmlu_pro_hy" if lang == "hy" else "mmlu_pro_en",
        "language": lang,
        "category": str(row.get("category", "unknown")).strip().lower(),
        "src": str(row.get("src", "")),
        "question": question,
        "options": options,
        "num_options": len(options),
        "answer_index": ans_idx,
        "answer_letter": ans_letter,
    }


def load_armbench_native_mcqa() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Inspect and normalize native Armenian MCQA subsets from Metric-AI/ArmBench-LLM-data."""
    configs = [
        "exam_history",
        "exam_literature",
        "exam_math",
        "belebele-in-context-mcqa",
        "include-mcqa",
        "public-services-mcqa",
        "scientific-in-context-mcqa",
        "syndarin-in-context-mcqa",
    ]
    items: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}

    for cfg in configs:
        ds = load_dataset("Metric-AI/ArmBench-LLM-data", cfg, split="train")
        kept = 0
        skipped = 0
        for idx, row in enumerate(ds):
            question = ""
            context = ""
            options: list[str] = []
            ans_idx: int | None = None

            if cfg.startswith("exam_"):
                # Only keep single-choice items (len(label) == 1)
                labels = row.get("label") or []
                choices = row.get("choices") or []
                if isinstance(labels, list) and len(labels) == 1 and isinstance(choices, list):
                    try:
                        # ArmBench exam labels appear to be 1-based or 0-based; check!
                        raw_l = int(labels[0])
                        # Verify below by inspecting min/max in config stats
                        question = str(row.get("question") or "").strip()
                        context = str(row.get("context") or "").strip()
                        options = [str(c).strip() for c in choices]
                        ans_idx = raw_l
                    except Exception:
                        ans_idx = None
            elif "mc_answer1" in row:
                context = str(row.get("flores_passage") or row.get("context") or "").strip()
                question = str(row.get("question") or "").strip()
                options = [
                    str(row.get(f"mc_answer{k}") or "").strip()
                    for k in range(1, 5)
                    if row.get(f"mc_answer{k}") is not None
                ]
                try:
                    ans_idx = int(row["correct_answer_num"]) - 1
                except Exception:
                    ans_idx = None
            elif "options" in row or "choices" in row:
                context = str(row.get("context") or row.get("passage") or "").strip()
                question = str(row.get("question") or "").strip()
                raw_opts = row.get("options") or row.get("choices") or []
                options = [str(o).strip() for o in raw_opts]
                raw_ans = row.get("answer_index", row.get("answer", row.get("label")))
                if isinstance(raw_ans, list) and len(raw_ans) == 1:
                    raw_ans = raw_ans[0]
                if isinstance(raw_ans, str) and raw_ans.strip().upper() in LETTERS:
                    ans_idx = LETTERS.index(raw_ans.strip().upper())
                else:
                    try:
                        ans_idx = int(raw_ans)
                    except Exception:
                        ans_idx = None

            # Record raw schema for diagnostics if first item
            if idx == 0:
                stats[cfg] = {
                    "raw_rows": len(ds),
                    "columns": list(ds.column_names),
                    "sample_label": str(row.get("label", row.get("correct_answer_num", row.get("answer", ""))))[:40],
                }

            if cfg.startswith("exam_"):
                # Inspect 1-based vs 0-based carefully: exam_history labels in ArmBench
                # are 1-indexed if max == len(choices) and min >= 1; we'll check per config below!
                pass

            if question and 2 <= len(options) <= 10 and ans_idx is not None:
                items.append({
                    "item_id": f"armbench_{cfg}_{idx}",
                    "question_id": idx,
                    "dataset": f"armbench_{cfg}",
                    "language": "hy",
                    "category": cfg,
                    "src": f"Metric-AI/ArmBench-LLM-data:{cfg}",
                    "question": (f"{context}\n\n{question}" if context else question),
                    "options": options,
                    "num_options": len(options),
                    "raw_ans_idx": ans_idx,
                })
                kept += 1
            else:
                skipped += 1

        stats[cfg]["parsed_raw"] = kept
        stats[cfg]["skipped"] = skipped

    # Normalize 1-based vs 0-based indexing per config safely
    clean_items: list[dict[str, Any]] = []
    by_cfg: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        by_cfg[it["category"]].append(it)

    for cfg, grp in by_cfg.items():
        raw_vals = [x["raw_ans_idx"] for x in grp]
        min_v, max_v = min(raw_vals), max(raw_vals)
        max_k = max(x["num_options"] for x in grp)
        is_one_based = (min_v >= 1 and max_v == max_k and cfg.startswith("exam_"))
        stats[cfg]["min_raw_label"] = min_v
        stats[cfg]["max_raw_label"] = max_v
        stats[cfg]["inferred_one_based"] = is_one_based
        valid = 0
        for x in grp:
            idx_0 = x["raw_ans_idx"] - 1 if is_one_based else x["raw_ans_idx"]
            if 0 <= idx_0 < x["num_options"]:
                rec = {k: v for k, v in x.items() if k != "raw_ans_idx"}
                rec["answer_index"] = idx_0
                rec["answer_letter"] = LETTERS[idx_0]
                clean_items.append(rec)
                valid += 1
        stats[cfg]["valid_clean"] = valid

    return clean_items, stats


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cats = collections.Counter(r["category"] for r in rows)
    n_opts = collections.Counter(r["num_options"] for r in rows)
    return {
        "count": len(rows),
        "categories": dict(sorted(cats.items())),
        "num_options_dist": {str(k): v for k, v in sorted(n_opts.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--dev-size", type=int, default=50)
    parser.add_argument("--pilot-size", type=int, default=200)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading TIGER-Lab/MMLU-Pro (test)...")
    ds_en = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    en_rows = [r for raw in ds_en if (r := normalize_mmlu_pro_row(raw, lang="en")) is not None]
    print(f"  Clean MMLU-Pro EN rows: {len(en_rows)} / {len(ds_en)}")

    # Split off 50-question stratified dev slice FIRST (permanently discarded before cal/test)
    dev50, en_eval_pool = stratified_sample(en_rows, args.dev_size, "category", seed=args.seed)
    dev_qids = {r["question_id"] for r in dev50}
    pilot200_en, _ = stratified_sample(en_eval_pool, args.pilot_size, "category", seed=args.seed + 1)

    print("Loading Metric-AI/mmlu-pro-hy-test (test)...")
    ds_hy = load_dataset("Metric-AI/mmlu-pro-hy-test", split="test")
    hy_all = [r for raw in ds_hy if (r := normalize_mmlu_pro_row(raw, lang="hy")) is not None]
    # Also check overlap with Metric-AI/ArmBench-LLM-data:mmlu_pro
    ds_arm_mp = load_dataset("Metric-AI/ArmBench-LLM-data", "mmlu_pro", split="train")
    arm_mp_qids = {int(r["question_id"]) for r in ds_arm_mp}
    hy_qids = {r["question_id"] for r in hy_all}

    # Exclude any question_id that appeared in EN dev50 to guarantee zero cross-lingual leakage
    hy_eval_pool = [r for r in hy_all if r["question_id"] not in dev_qids]
    pilot200_hy, _ = stratified_sample(hy_eval_pool, args.pilot_size, "category", seed=args.seed + 2)
    print(f"  Clean MMLU-Pro HY rows: {len(hy_all)} (eval pool excluding dev50 overlap: {len(hy_eval_pool)})")

    print("Loading Metric-AI/ArmBench-LLM-data native MCQA configs...")
    native_mcqa, native_stats = load_armbench_native_mcqa()
    print(f"  Clean native Armenian MCQA rows: {len(native_mcqa)}")

    files = {
        "mmlu_pro_en_dev50.jsonl": dev50,
        "mmlu_pro_en_pilot200.jsonl": pilot200_en,
        "mmlu_pro_en_eval_pool.jsonl": en_eval_pool,
        "armbench_mmlu_pro_hy_full.jsonl": hy_eval_pool,
        "armbench_mmlu_pro_hy_pilot200.jsonl": pilot200_hy,
        "armbench_native_mcqa_full.jsonl": native_mcqa,
    }

    manifest: dict[str, Any] = {
        "seed": args.seed,
        "dev_question_ids": sorted(dev_qids),
        "overlap_mmlu_pro_hy_test_vs_armbench_mmlu_pro": {
            "mmlu_pro_hy_test_count": len(hy_qids),
            "armbench_mmlu_pro_count": len(arm_mp_qids),
            "intersection_count": len(hy_qids & arm_mp_qids),
        },
        "overlap_hy_with_dev50": sorted(hy_qids & dev_qids),
        "armbench_native_mcqa_configs": native_stats,
        "files": {},
    }

    for fname, rows in files.items():
        fpath = out_dir / fname
        digest = write_jsonl(fpath, rows)
        manifest["files"][fname] = {
            "path": str(fpath),
            "sha256": digest,
            **summarize_rows(rows),
        }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== FROZEN DATASET MANIFEST SUMMARY ===")
    for fname, info in manifest["files"].items():
        print(f"  {fname:38} rows={info['count']:5d}  opts={info['num_options_dist']}")
    print("  Overlap mmlu-pro-hy-test vs ArmBench mmlu_pro:", manifest["overlap_mmlu_pro_hy_test_vs_armbench_mmlu_pro"])
    print("  Native Armenian MCQA per config:")
    for cfg, st in native_stats.items():
        print(f"    {cfg:30} raw={st['raw_rows']:3d} valid={st.get('valid_clean', 0):3d} cols={st['columns']}")


if __name__ == "__main__":
    main()
