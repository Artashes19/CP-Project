#!/usr/bin/env python3
"""Gate 4 Canonical Parquet Exporter.

Converts raw extraction outputs (`logits.npz`, `rollouts.jsonl`, `summary.json`, `run_config.json`)
into the frozen, canonical `predictions_<model_slug>_<lang>.parquet` table with float64[10] raw
option log-probabilities and full per-rollout generation diagnostics.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from prompts import LETTERS

ARMENIAN_RE = re.compile(r"[\u0530-\u058F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def classify_trace_language(text: str) -> str:
    if not text:
        return "none"
    n_arm = len(ARMENIAN_RE.findall(text))
    n_lat = len(LATIN_RE.findall(text))
    total = n_arm + n_lat
    if total == 0:
        return "other"
    frac_arm = n_arm / total
    if frac_arm >= 0.60:
        return "hy"
    if frac_arm <= 0.15:
        return "en"
    return "mixed"


def letter_to_int(ch: str | None) -> int:
    if ch is None:
        return -1
    s = str(ch).strip().upper()
    if len(s) == 1 and s in LETTERS:
        return LETTERS.index(s)
    return -1


def export_run_to_parquet(run_artifact_dir: Path, out_parquet: Path | None = None) -> Path:
    summary = json.loads((run_artifact_dir / "summary.json").read_text(encoding="utf-8"))
    npz = dict(np.load(run_artifact_dir / "logits.npz"))
    rollouts = [
        json.loads(line)
        for line in (run_artifact_dir / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    model_id = str(summary["model"])
    model_slug = model_id.split("/")[-1].replace(".", "p").replace("/", "_")
    lang = str(rollouts[0].get("language", "en")) if rollouts else "en"
    if out_parquet is None:
        out_parquet = run_artifact_dir / f"predictions_{model_slug}_{lang}.parquet"

    variant = str(summary.get("primary_variant", "spaced"))
    seed = int(summary.get("seed", 1234))
    budgets = [int(b) for b in npz["budgets"]]
    pos_budgets = [int(b) for b in npz["pos_budgets"]]
    b_max = max(pos_budgets) if pos_budgets else 0
    has_b0 = 0 in budgets

    lp_b0 = npz[f"b0_logprobs_{variant}"].astype(np.float64)
    lp_think = npz[f"think_logprobs_{variant}"].astype(np.float64)
    realized = npz["realized_tokens"]
    trunc = npz["truncated"]
    has_loop_arr = "loop_flags" in npz
    loop_flags = npz["loop_flags"] if has_loop_arr else None
    u4_ratios = npz["unique_4gram_ratios"] if "unique_4gram_ratios" in npz else None

    rows: dict[str, list[Any]] = {
        "question_id": [],
        "item_id": [],
        "lang": [],
        "discipline": [],
        "num_options": [],
        "true_label": [],
        "model_id": [],
        "seed": [],
        "budget": [],
        "rollout_idx": [],
        "thinking_tokens": [],
        "effective_thinking_tokens": [],
        "hit_cap_bmax": [],
        "hit_cap_4096": [],
        "truncated_at_budget": [],
        "loop_flag": [],
        "unique_4gram_ratio_last200": [],
        "freeform_pred": [],
        "trace_lang": [],
        "option_logprobs": [],
        "option_mass_total": [],
    }

    n_items = len(rollouts)
    for i, rec in enumerate(rollouts):
        qid = int(rec["question_id"])
        item_id = str(rec["item_id"])
        it_lang = str(rec["language"])
        disc = str(rec["category"])
        k = int(rec["num_options"])
        y = int(rec["answer_index"])

        if has_b0:
            lps = lp_b0[i].tolist()
            mass = float(np.sum(np.exp(lp_b0[i, :k])))
            rows["question_id"].append(qid)
            rows["item_id"].append(item_id)
            rows["lang"].append(it_lang)
            rows["discipline"].append(disc)
            rows["num_options"].append(k)
            rows["true_label"].append(y)
            rows["model_id"].append(model_id)
            rows["seed"].append(seed)
            rows["budget"].append(0)
            rows["rollout_idx"].append(0)
            rows["thinking_tokens"].append(0)
            rows["effective_thinking_tokens"].append(0)
            rows["hit_cap_bmax"].append(False)
            rows["hit_cap_4096"].append(False)
            rows["truncated_at_budget"].append(False)
            rows["loop_flag"].append(False)
            rows["unique_4gram_ratio_last200"].append(1.0)
            rows["freeform_pred"].append(letter_to_int(rec.get("b0_free_form_parsed")))
            rows["trace_lang"].append("none")
            rows["option_logprobs"].append(lps)
            rows["option_mass_total"].append(mass)

        if pos_budgets:
            m_roll = len(rec["rollouts"])
            for m in range(m_roll):
                ro = rec["rollouts"][m]
                full_len = int(ro["think_len"])
                nat_end = bool(ro["naturally_ended"])
                hit_bmax = not nat_end
                hit_4096 = bool(hit_bmax and b_max == 4096)
                lf = bool(loop_flags[i, m]) if loop_flags is not None else bool(ro.get("loop_flag", False))
                u4 = float(u4_ratios[i, m]) if u4_ratios is not None else float(ro.get("unique_4gram_ratio_last200", 1.0))
                ff_pred = letter_to_int(ro.get("free_form_parsed"))
                tlang = classify_trace_language(ro.get("think_text", ""))

                for bi, b in enumerate(pos_budgets):
                    lps_arr = lp_think[i, bi, m]
                    mass = float(np.sum(np.exp(lps_arr[:k])))
                    rows["question_id"].append(qid)
                    rows["item_id"].append(item_id)
                    rows["lang"].append(it_lang)
                    rows["discipline"].append(disc)
                    rows["num_options"].append(k)
                    rows["true_label"].append(y)
                    rows["model_id"].append(model_id)
                    rows["seed"].append(seed)
                    rows["budget"].append(b)
                    rows["rollout_idx"].append(m)
                    rows["thinking_tokens"].append(full_len)
                    rows["effective_thinking_tokens"].append(int(realized[i, bi, m]))
                    rows["hit_cap_bmax"].append(hit_bmax)
                    rows["hit_cap_4096"].append(hit_4096)
                    rows["truncated_at_budget"].append(bool(trunc[i, bi, m]))
                    rows["loop_flag"].append(lf)
                    rows["unique_4gram_ratio_last200"].append(u4)
                    rows["freeform_pred"].append(ff_pred)
                    rows["trace_lang"].append(tlang)
                    rows["option_logprobs"].append(lps_arr.tolist())
                    rows["option_mass_total"].append(mass)

    schema = pa.schema([
        ("question_id", pa.int64()),
        ("item_id", pa.string()),
        ("lang", pa.string()),
        ("discipline", pa.string()),
        ("num_options", pa.int32()),
        ("true_label", pa.int32()),
        ("model_id", pa.string()),
        ("seed", pa.int32()),
        ("budget", pa.int32()),
        ("rollout_idx", pa.int32()),
        ("thinking_tokens", pa.int32()),
        ("effective_thinking_tokens", pa.int32()),
        ("hit_cap_bmax", pa.bool_()),
        ("hit_cap_4096", pa.bool_()),
        ("truncated_at_budget", pa.bool_()),
        ("loop_flag", pa.bool_()),
        ("unique_4gram_ratio_last200", pa.float32()),
        ("freeform_pred", pa.int32()),
        ("trace_lang", pa.string()),
        ("option_logprobs", pa.list_(pa.float64(), 10)),
        ("option_mass_total", pa.float32()),
    ])

    table = pa.table(rows, schema=schema)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_parquet, compression="zstd")
    sz_mb = out_parquet.stat().st_size / (1024 * 1024)
    print(f"Exported {len(table)} rows -> {out_parquet} ({sz_mb:.2f} MiB)")
    return out_parquet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-parquet", type=Path, default=None)
    args = parser.parse_args()
    export_run_to_parquet(args.run_dir, args.out_parquet)


if __name__ == "__main__":
    main()
