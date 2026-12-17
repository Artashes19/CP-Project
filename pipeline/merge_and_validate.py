#!/usr/bin/env python3
"""Gate 4 Post-Merge Validator & Shard Merger.

Merges one or more canonical Parquet shards and asserts strict integrity against
`data/splits_manifest.json` before any CPU conformal analysis runs:
  1. Exact `question_id` set equality (`3,794` EN combined or `994` HY)
  2. Exact row count & zero duplicate `(question_id, budget, rollout_idx)` keys
  3. Zero NaNs, +inf, or missing `-1e9` sentinel values in valid `option_logprobs[0:num_options]`
  4. Median `option_mass_total > 0.98` across every budget
  5. Exact match of `num_options` and `true_label` against the frozen split JSONL
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def validate_and_merge(
    parquet_paths: list[Path],
    manifest_path: Path,
    expected_split: str,
    out_parquet: Path | None = None,
    min_median_mass: float = 0.98,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if expected_split == "en_eval_combined":
        expected_qids = set(manifest["question_ids"]["en_eval_nonpaired_2800"]) | set(
            manifest["question_ids"]["en_paired_994"]
        )
        split_jsonl = Path(manifest["splits"]["en_eval_combined_3794.jsonl"]["path"])
    elif expected_split == "hy_eval":
        expected_qids = set(manifest["question_ids"]["hy_eval_994"])
        split_jsonl = Path(manifest["splits"]["hy_eval_994.jsonl"]["path"])
    else:
        raise ValueError(f"Unknown expected_split: {expected_split}")

    # Load ground-truth metadata from frozen split JSONL
    gt_by_qid: dict[int, tuple[int, int]] = {}
    for line in split_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        gt_by_qid[int(r["question_id"])] = (int(r["num_options"]), int(r["answer_index"]))

    assert set(gt_by_qid.keys()) == expected_qids, "Manifest question_ids disagree with split JSONL!"

    tables = [pq.read_table(p) for p in parquet_paths]
    merged_table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    df = merged_table.to_pandas()

    # 1. Exact question_id set equality
    obs_qids = set(int(q) for q in df["question_id"].unique())
    missing = expected_qids - obs_qids
    extra = obs_qids - expected_qids
    assert not missing and not extra, (
        f"question_id mismatch vs {expected_split}: missing={len(missing)} extra={len(extra)}"
    )

    # 2. Zero duplicate (question_id, budget, rollout_idx)
    dup_count = int(df.duplicated(subset=["question_id", "budget", "rollout_idx"]).sum())
    assert dup_count == 0, f"Found {dup_count} duplicate (question_id, budget, rollout_idx) rows!"

    # 3. Verify num_options & true_label per question_id
    item_meta = df[["question_id", "num_options", "true_label"]].drop_duplicates("question_id")
    assert len(item_meta) == len(expected_qids)
    for row in item_meta.itertuples(index=False):
        gt_k, gt_y = gt_by_qid[int(row.question_id)]
        assert int(row.num_options) == gt_k, f"num_options mismatch on qid {row.question_id}"
        assert int(row.true_label) == gt_y, f"true_label mismatch on qid {row.question_id}"

    # 4. Zero NaNs, +inf, or sentinel -1e9 in valid logprobs
    lp_mat = np.stack(df["option_logprobs"].to_numpy())  # (R, 10)
    k_vec = df["num_options"].to_numpy(dtype=np.int64)
    valid = np.arange(10)[None, :] < k_vec[:, None]
    valid_vals = lp_mat[valid]
    assert not np.any(np.isnan(valid_vals)), "NaN detected in valid option_logprobs!"
    assert not np.any(np.isposinf(valid_vals)), "+inf detected in valid option_logprobs!"
    assert not np.any(valid_vals <= -1e8), "Missing-token sentinel (-1e9) detected in valid option_logprobs!"
    assert not np.any(np.isnan(df["option_mass_total"].to_numpy())), "NaN in option_mass_total!"

    # 5. Per-budget completeness & median option_mass_total > 0.98
    budgets = sorted(int(b) for b in df["budget"].unique())
    per_budget: dict[str, Any] = {}
    for b in budgets:
        sub = df[df["budget"] == b]
        n_q = int(sub["question_id"].nunique())
        assert n_q == len(expected_qids), f"Budget {b} only has {n_q} / {len(expected_qids)} questions!"
        med_mass = float(np.median(sub["option_mass_total"].to_numpy()))
        mean_mass = float(np.mean(sub["option_mass_total"].to_numpy()))
        assert med_mass > min_median_mass, (
            f"Budget {b} median option_mass_total={med_mass:.5f} <= {min_median_mass}"
        )
        per_budget[str(b)] = {
            "rows": int(len(sub)),
            "unique_questions": n_q,
            "rollouts_per_question": int(len(sub) // n_q),
            "median_option_mass": round(med_mass, 6),
            "mean_option_mass": round(mean_mass, 6),
        }

    # Sort canonically and write merged Parquet if requested
    if out_parquet is not None:
        df_sorted = df.sort_values(["question_id", "budget", "rollout_idx"]).reset_index(drop=True)
        out_table = pa.Table.from_pandas(df_sorted, schema=merged_table.schema, preserve_index=False)
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(out_table, out_parquet, compression="zstd")
        sz_mb = out_parquet.stat().st_size / (1024 * 1024)
    else:
        sz_mb = sum(p.stat().st_size for p in parquet_paths) / (1024 * 1024)

    report = {
        "status": "PASS",
        "expected_split": expected_split,
        "num_questions": len(expected_qids),
        "total_rows": int(len(df)),
        "size_mib": round(sz_mb, 3),
        "inputs": [str(p) for p in parquet_paths],
        "output": str(out_parquet) if out_parquet else str(parquet_paths[0]),
        "per_budget": per_budget,
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquets", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-split", type=str, choices=["en_eval_combined", "hy_eval"], required=True)
    parser.add_argument("--out-parquet", type=Path, default=None)
    parser.add_argument("--min-median-mass", type=float, default=0.98)
    args = parser.parse_args()
    validate_and_merge(
        args.parquets,
        args.manifest,
        args.expected_split,
        args.out_parquet,
        args.min_median_mass,
    )


if __name__ == "__main__":
    main()
