#!/usr/bin/env python3
"""Gate 1: Build and freeze the canonical, leakage-free splits_manifest.json.

Produces:
  - data/en_eval_nonpaired_2800.jsonl : 200 items/discipline x 14 disciplines (disjoint from dev50 & paired994)
  - data/en_paired_994.jsonl          : Exact EN counterparts of the 994 HY items (disjoint from dev50 & nonpaired)
  - data/en_eval_combined_3794.jsonl  : Union of en_eval_nonpaired_2800 + en_paired_994 (single GPU inference pass!)
  - data/hy_eval_994.jsonl            : All 994 clean 10-choice Armenian MMLU-Pro items (disjoint from dev50)
  - data/hy_dev56_leakfree.jsonl      : 6 mmlu-pro-hy dev50 overlaps + 50 belebele-in-context-mcqa HY items
                                        (for Gate 2 HY smoke testing with zero leakage into hy_eval_994)
  - data/splits_manifest.json         : Frozen manifest with ID lists, discipline counts, K_i metadata,
                                        explicit assertion checks, and SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset
from data_prep import LETTERS, normalize_mmlu_pro_row


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha256_file(path)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cats = collections.Counter(r["category"] for r in rows)
    k_dist = collections.Counter(int(r["num_options"]) for r in rows)
    ks = [int(r["num_options"]) for r in rows]
    return {
        "count": len(rows),
        "mean_num_options": round(sum(ks) / max(len(ks), 1), 4),
        "min_num_options": min(ks) if ks else 0,
        "max_num_options": max(ks) if ks else 0,
        "num_options_dist": {str(k): v for k, v in sorted(k_dist.items())},
        "categories": dict(sorted(cats.items())),
        "categories_lt_40": sorted([c for c, v in cats.items() if v < 40]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--per-discipline-nonpaired", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260401)
    args = parser.parse_args()

    ddir: Path = args.data_dir
    dev50 = load_jsonl(ddir / "mmlu_pro_en_dev50.jsonl")
    en_pool = load_jsonl(ddir / "mmlu_pro_en_eval_pool.jsonl")
    hy_eval = load_jsonl(ddir / "armbench_mmlu_pro_hy_full.jsonl")
    pilot200_en = load_jsonl(ddir / "mmlu_pro_en_pilot200.jsonl")
    pilot200_hy = load_jsonl(ddir / "armbench_mmlu_pro_hy_pilot200.jsonl")

    dev50_ids = {int(r["question_id"]) for r in dev50}
    hy_ids = {int(r["question_id"]) for r in hy_eval}
    en_by_qid = {int(r["question_id"]): r for r in en_pool}

    # Assertion 1: Zero overlap with dev50
    assert dev50_ids.isdisjoint(en_by_qid.keys()), "LEAKAGE: dev50 overlaps en_pool!"
    assert dev50_ids.isdisjoint(hy_ids), "LEAKAGE: dev50 overlaps hy_eval!"

    # Assertion 2: Exact 100% EN <-> HY question_id mapping
    missing_in_en = hy_ids - set(en_by_qid.keys())
    assert len(missing_in_en) == 0, f"Unmapped HY question_ids: {missing_in_en}"

    # Build paired994 EN directly from Metric-AI/mmlu-pro-hy-test's English columns so all
    # 994 paired EN <-> HY items have 100% identical option orderings and answer_index.
    # Also cross-check against TIGER-Lab/MMLU-Pro and log any option-permutation / errata diffs.
    ds_hy_raw = load_dataset("Metric-AI/mmlu-pro-hy-test", split="test")
    ds_hy_by_qid = {int(r["question_id"]): r for r in ds_hy_raw}

    hy_eval_sorted = sorted(hy_eval, key=lambda r: int(r["question_id"]))
    en_paired_994 = []
    permuted_option_qids: list[int] = []
    upstream_errata_qids: list[int] = []

    for hr in hy_eval_sorted:
        qid = int(hr["question_id"])
        raw_h = ds_hy_by_qid[qid]
        er = normalize_mmlu_pro_row(raw_h, lang="en")
        assert er is not None, f"Failed to normalize EN side of mmlu-pro-hy qid {qid}"
        assert er["num_options"] == hr["num_options"], f"K mismatch on qid {qid}"
        assert er["answer_index"] == hr["answer_index"], f"Answer mismatch on qid {qid}"
        assert er["category"] == hr["category"], f"Category mismatch on qid {qid}"

        tiger_r = en_by_qid[qid]
        if tiger_r["answer_index"] != er["answer_index"]:
            tiger_ans_txt = tiger_r["options"][tiger_r["answer_index"]].strip()
            hy_en_ans_txt = er["options"][er["answer_index"]].strip()
            if tiger_ans_txt == hy_en_ans_txt:
                permuted_option_qids.append(qid)
            else:
                upstream_errata_qids.append(qid)

        er["split_role"] = "en_paired994"
        er["upstream_label_errata"] = qid in upstream_errata_qids
        en_paired_994.append(er)

    # Build balanced en_eval_nonpaired (exact per_discipline_nonpaired per discipline, excluding hy_ids)
    # Also ensure pilot200_en non-paired items are prioritized/included if helpful, or pure random stratified
    rng = random.Random(args.seed + 100)
    by_cat_nonpaired: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in en_pool:
        if int(r["question_id"]) not in hy_ids:
            by_cat_nonpaired[r["category"]].append(r)

    en_nonpaired: list[dict[str, Any]] = []
    for cat in sorted(by_cat_nonpaired.keys()):
        bucket = list(by_cat_nonpaired[cat])
        assert len(bucket) >= args.per_discipline_nonpaired, (
            f"Discipline {cat} only has {len(bucket)} non-paired items (< {args.per_discipline_nonpaired})"
        )
        bucket.sort(key=lambda r: int(r["question_id"]))
        rng.shuffle(bucket)
        picked = bucket[: args.per_discipline_nonpaired]
        for r in picked:
            rec = dict(r)
            rec["split_role"] = "en_nonpaired"
            en_nonpaired.append(rec)

    en_nonpaired.sort(key=lambda r: int(r["question_id"]))
    nonpaired_ids = {int(r["question_id"]) for r in en_nonpaired}
    paired_ids = {int(r["question_id"]) for r in en_paired_994}

    # Strict disjointness assertions for Exp 5 leakage lock
    assert nonpaired_ids.isdisjoint(paired_ids), "LEAKAGE: en_nonpaired overlaps paired994!"
    assert nonpaired_ids.isdisjoint(hy_ids), "LEAKAGE: en_nonpaired overlaps hy_eval!"
    assert nonpaired_ids.isdisjoint(dev50_ids), "LEAKAGE: en_nonpaired overlaps dev50!"

    # Combined EN inference set (run GPU once, slice cleanly on CPU!)
    en_combined = sorted(en_nonpaired + en_paired_994, key=lambda r: int(r["question_id"]))
    combined_ids = {int(r["question_id"]) for r in en_combined}
    assert len(combined_ids) == len(en_nonpaired) + len(en_paired_994)
    assert combined_ids.isdisjoint(dev50_ids)

    # Also build a leak-free HY dev set for Gate 2 smoke testing:
    # 6 items from Metric-AI/mmlu-pro-hy-test whose question_id is in dev50
    # + 50 items from ArmBench belebele-in-context-mcqa (completely separate task)
    hy_dev_items: list[dict[str, Any]] = []
    for raw in ds_hy_raw:
        if int(raw["question_id"]) in dev50_ids:
            norm = normalize_mmlu_pro_row(raw, lang="hy")
            if norm is not None:
                norm["split_role"] = "hy_dev_mmlu_pro_overlap"
                hy_dev_items.append(norm)
    native_all = load_jsonl(ddir / "armbench_native_mcqa_full.jsonl")
    for r in native_all:
        if r["category"] == "belebele-in-context-mcqa":
            rec = dict(r)
            rec["split_role"] = "hy_dev_belebele"
            hy_dev_items.append(rec)

    # Verify every item across all splits has valid K_i in [2, 10] and valid answer_index < K_i
    for name, rows in [
        ("dev50", dev50),
        ("en_eval_nonpaired_2800", en_nonpaired),
        ("en_paired_994", en_paired_994),
        ("en_eval_combined_3794", en_combined),
        ("hy_eval_994", hy_eval_sorted),
        ("hy_dev_leakfree", hy_dev_items),
    ]:
        for r in rows:
            k = int(r["num_options"])
            y = int(r["answer_index"])
            assert 2 <= k <= 10 and k == len(r["options"]), f"Bad K_i in {name}: {r['item_id']}"
            assert 0 <= y < k and r["answer_letter"] == LETTERS[y], f"Bad label in {name}: {r['item_id']}"

    outputs = {
        "en_eval_nonpaired_2800.jsonl": en_nonpaired,
        "en_paired_994.jsonl": en_paired_994,
        "en_eval_combined_3794.jsonl": en_combined,
        "hy_eval_994.jsonl": hy_eval_sorted,
        "hy_dev56_leakfree.jsonl": hy_dev_items,
    }
    file_entries: dict[str, Any] = {
        "mmlu_pro_en_dev50.jsonl": {
            "path": str(ddir / "mmlu_pro_en_dev50.jsonl"),
            "sha256": sha256_file(ddir / "mmlu_pro_en_dev50.jsonl"),
            **summarize(dev50),
        },
        "mmlu_pro_en_pilot200.jsonl": {
            "path": str(ddir / "mmlu_pro_en_pilot200.jsonl"),
            "sha256": sha256_file(ddir / "mmlu_pro_en_pilot200.jsonl"),
            **summarize(pilot200_en),
        },
        "armbench_mmlu_pro_hy_pilot200.jsonl": {
            "path": str(ddir / "armbench_mmlu_pro_hy_pilot200.jsonl"),
            "sha256": sha256_file(ddir / "armbench_mmlu_pro_hy_pilot200.jsonl"),
            **summarize(pilot200_hy),
        },
    }
    for fname, rows in outputs.items():
        fpath = ddir / fname
        digest = write_jsonl(fpath, rows)
        file_entries[fname] = {
            "path": str(fpath),
            "sha256": digest,
            **summarize(rows),
        }

    manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "per_discipline_nonpaired": args.per_discipline_nonpaired,
        "assertions": {
            "dev50_disjoint_from_en_combined": True,
            "dev50_disjoint_from_hy_eval": True,
            "en_nonpaired_disjoint_from_hy_eval_exp5_lock": True,
            "en_nonpaired_disjoint_from_en_paired994": True,
            "hy_eval_exact_100pct_mapped_to_en_paired994": True,
            "all_paired_items_match_K_label_category": True,
        },
        "paired_en_hy_reconciliation": {
            "total_hy_eval": len(hy_eval_sorted),
            "mapped_to_tiger_mmlu_pro": len(hy_eval_sorted),
            "permuted_option_order_vs_tiger_count": len(permuted_option_qids),
            "permuted_option_order_qids": sorted(permuted_option_qids),
            "upstream_label_errata_vs_tiger_count": len(upstream_errata_qids),
            "upstream_label_errata_qids": sorted(upstream_errata_qids),
        },
        "question_ids": {
            "dev50": sorted(dev50_ids),
            "en_eval_nonpaired_2800": sorted(nonpaired_ids),
            "en_paired_994": sorted(paired_ids),
            "hy_eval_994": sorted(hy_ids),
        },
        "splits": file_entries,
    }

    manifest_path = ddir / "splits_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_sha = sha256_file(manifest_path)

    print("=== GATE 1: FROZEN SPLITS MANIFEST ===")
    print(f"splits_manifest.json SHA-256: {manifest_sha}")
    for k, v in manifest["assertions"].items():
        print(f"  ASSERT {k}: {v}")
    print("\nSplit summaries:")
    for fname, info in file_entries.items():
        print(
            f"  {fname:36} N={info['count']:4d}  mean_K={info['mean_num_options']:.3f}  "
            f"range=[{info['min_num_options']},{info['max_num_options']}]  lt40={info['categories_lt_40']}"
        )


if __name__ == "__main__":
    main()
