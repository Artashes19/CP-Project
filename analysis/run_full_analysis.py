"""Comprehensive 5-part statistical conformal prediction analysis across all Qwen3.5 runs.

Loads all 8 validated Parquets (Qwen3.5-{0.8B, 4B, 9B, 27B} x {EN 3,794, HY 994})
and the frozen leakage-locked splits_manifest.json, executes:
  - Extraction health & float64 underflow audit
  - Experiment 1: Finite-sample bounds, Beta(n+1-l, l) density, naive calibration collapse
  - Experiment 2: Score degeneracy, tie-breaking, and rollout saturation (M = 1..16)
  - Experiment 3: Parameter scaling vs. test-time reasoning scaling (alpha in {0.05, 0.10, 0.20})
  - Experiment 4: Subgroup conditional coverage & Mondrian CP (14 disciplines + completion status)
  - Experiment 5: Exchangeability shifts (Domain, Budget, Leakage-Free Language)
  - Experiment 5d (MUST-HAVE): Matched EN <-> HY Conformal Set Comparison on paired994 (+ clean 992)
  - Extra Discoveries:
      A. Mechanistic decomposition of the Single-Pass Overconfidence U-Turn (B=2048 -> 4096)
      B. The English-Pivot Translation Tax in Armenian Reasoning
      C. Completion-status risk stratification & singleton selective-abstention utility

Outputs machine-readable JSON to report/analysis_results.json and split arrays for plotting
to report/plot_cache.npz.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ANALYSIS_DIR))

from conformal import (  # noqa: E402
    evaluate_naive_thresholding,
    evaluate_prediction_sets,
    log_softmax_over_valid,
    predict_sets,
    probs_hard_voting,
    probs_marginalized_softmax,
    scores_aps,
    scores_lac,
    scores_lac_nll,
    scores_marginalized_nll,
    softmax_over_valid,
    split_cp_quantile,
)

PARQUET_DIR = REPO_ROOT / "data" / "parquets"
MANIFEST_PATH = REPO_ROOT / "data" / "splits_manifest.json"
REPORT_DIR = ANALYSIS_DIR

MODELS = [
    {"key": "0.8B", "tag": "Qwen3p5-0p8B", "hf_id": "Qwen/Qwen3.5-0.8B", "params_b": 0.8, "M": 8},
    {"key": "4B", "tag": "Qwen3p5-4B", "hf_id": "Qwen/Qwen3.5-4B", "params_b": 4.0, "M": 8},
    {"key": "9B", "tag": "Qwen3p5-9B", "hf_id": "Qwen/Qwen3.5-9B", "params_b": 9.0, "M": 16},
    {"key": "27B", "tag": "Qwen3p5-27B", "hf_id": "Qwen/Qwen3.5-27B", "params_b": 27.0, "M": 8},
]
BUDGETS = [0, 256, 512, 1024, 2048, 4096]
ALPHAS = [0.05, 0.10, 0.20]

STEM_DISCIPLINES = {"math", "physics", "chemistry", "engineering", "computer science"}
CORE_STEM_DISCIPLINES = {"math", "physics", "chemistry", "biology"}
HUMANITIES_DISCIPLINES = {"history", "philosophy", "law", "psychology"}


def load_parquet_structured(path: Path) -> dict[str, Any]:
    """Load Parquet into clean (N, M, K) arrays indexed by sorted question_id and budget."""
    tbl = pq.read_table(path)
    qids = tbl["question_id"].to_numpy()
    budgets = tbl["budget"].to_numpy()
    ridx = tbl["rollout_idx"].to_numpy()
    num_opts = tbl["num_options"].to_numpy()
    y_true = tbl["true_label"].to_numpy()
    disciplines = tbl["discipline"].to_pylist()
    think_tok = tbl["thinking_tokens"].to_numpy()
    eff_tok = tbl["effective_thinking_tokens"].to_numpy()
    hit_4096 = tbl["hit_cap_4096"].to_numpy()
    trunc_b = tbl["truncated_at_budget"].to_numpy()
    loop_flag = tbl["loop_flag"].to_numpy()
    freeform = tbl["freeform_pred"].to_numpy()
    trace_lang = tbl["trace_lang"].to_pylist()
    opt_mass = tbl["option_mass_total"].to_numpy()
    lp_flat = tbl["option_logprobs"].combine_chunks().values.to_numpy(zero_copy_only=False)
    lp_all = lp_flat.reshape(-1, 10).astype(np.float64)

    # Identify unique sorted items from B=0, r=0
    mask0 = (budgets == 0) & (ridx == 0)
    idx0 = np.where(mask0)[0]
    order0 = np.argsort(qids[idx0])
    idx0 = idx0[order0]

    unique_qids = qids[idx0].astype(np.int64)
    n_items = len(unique_qids)
    qid_to_pos = {int(q): i for i, q in enumerate(unique_qids)}
    item_num_opts = num_opts[idx0].astype(np.int64)
    item_y_true = y_true[idx0].astype(np.int64)
    item_disc = np.array([disciplines[i] for i in idx0], dtype=object)

    max_m = int(np.max(ridx[budgets == 4096])) + 1

    # Allocate per-budget structures
    by_budget: dict[int, dict[str, np.ndarray]] = {}
    for b in BUDGETS:
        m_b = 1 if b == 0 else max_m
        lp_b = np.full((n_items, m_b, 10), np.nan, dtype=np.float64)
        mass_b = np.full((n_items, m_b), np.nan, dtype=np.float64)
        eff_b = np.zeros((n_items, m_b), dtype=np.int32)
        trunc_arr = np.zeros((n_items, m_b), dtype=bool)
        by_budget[b] = {
            "logprobs": lp_b,
            "mass": mass_b,
            "eff_tokens": eff_b,
            "truncated": trunc_arr,
        }

    # Per-rollout (budget-independent) metadata from B=4096
    rollout_think_tok = np.zeros((n_items, max_m), dtype=np.int32)
    rollout_hit_4096 = np.zeros((n_items, max_m), dtype=bool)
    rollout_loop = np.zeros((n_items, max_m), dtype=bool)
    rollout_freeform = np.full((n_items, max_m), -1, dtype=np.int32)
    rollout_lang = np.empty((n_items, max_m), dtype=object)
    b0_freeform = np.full(n_items, -1, dtype=np.int32)

    # Vectorized fill per budget
    pos_all = np.array([qid_to_pos[int(q)] for q in qids], dtype=np.int64)
    for b in BUDGETS:
        mb = budgets == b
        p_b = pos_all[mb]
        r_b = ridx[mb]
        by_budget[b]["logprobs"][p_b, r_b] = lp_all[mb]
        by_budget[b]["mass"][p_b, r_b] = opt_mass[mb]
        by_budget[b]["eff_tokens"][p_b, r_b] = eff_tok[mb]
        by_budget[b]["truncated"][p_b, r_b] = trunc_b[mb]
        if b == 4096:
            rollout_think_tok[p_b, r_b] = think_tok[mb]
            rollout_hit_4096[p_b, r_b] = hit_4096[mb]
            rollout_loop[p_b, r_b] = loop_flag[mb]
            rollout_freeform[p_b, r_b] = freeform[mb]
            tl_mb = [trace_lang[i] for i in np.where(mb)[0]]
            for p_i, r_i, tl_i in zip(p_b, r_b, tl_mb):
                rollout_lang[p_i, r_i] = tl_i
        if b == 0:
            b0_freeform[p_b] = freeform[mb]

    # Sanity: zero NaNs
    for b in BUDGETS:
        assert not np.any(np.isnan(by_budget[b]["logprobs"])), f"NaN logprobs at B={b} in {path}"

    return {
        "question_ids": unique_qids,
        "num_options": item_num_opts,
        "y_true": item_y_true,
        "discipline": item_disc,
        "M": max_m,
        "by_budget": by_budget,
        "rollout_think_tok": rollout_think_tok,
        "rollout_hit_4096": rollout_hit_4096,
        "rollout_loop": rollout_loop,
        "rollout_freeform": rollout_freeform,
        "rollout_lang": rollout_lang,
        "b0_freeform": b0_freeform,
    }


def fast_mc_split_cp(
    score_matrix: np.ndarray,
    y_true: np.ndarray,
    num_options: np.ndarray,
    alpha: float,
    n_cal: int,
    n_splits: int = 1000,
    seed: int = 42,
    return_arrays: bool = False,
) -> dict[str, Any]:
    """Fast exact Split CP Monte Carlo over n_splits random permutations.

    Uses sorted item scores + binary search for O(N log N) per split instead of
    allocating (N_test, K) boolean matrices in Python.
    """
    rng = np.random.default_rng(seed)
    n_total, k_max = score_matrix.shape
    assert 1 <= n_cal < n_total
    valid = np.arange(k_max)[None, :] < num_options[:, None]
    sm = np.where(valid, score_matrix, np.inf)
    true_scores = sm[np.arange(n_total), y_true]

    k_idx = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
    covs = np.empty(n_splits, dtype=np.float64)
    sizes = np.empty(n_splits, dtype=np.float64)
    empties = np.empty(n_splits, dtype=np.float64)
    singletons = np.empty(n_splits, dtype=np.float64)
    q_hats = np.empty(n_splits, dtype=np.float64)

    for s in range(n_splits):
        perm = rng.permutation(n_total)
        cal_idx = perm[:n_cal]
        test_idx = perm[n_cal:]
        cal_s = true_scores[cal_idx]
        if k_idx > n_cal:
            q_hat = float(np.inf)
        else:
            q_hat = float(np.partition(cal_s, k_idx - 1)[k_idx - 1])
        q_hats[s] = q_hat
        covs[s] = float(np.mean(true_scores[test_idx] <= q_hat))
        set_sizes = np.sum(sm[test_idx] <= q_hat, axis=1)
        sizes[s] = float(np.mean(set_sizes))
        empties[s] = float(np.mean(set_sizes == 0))
        singletons[s] = float(np.mean(set_sizes == 1))

    l_param = int(np.floor((n_cal + 1) * alpha))
    beta_a = n_cal + 1 - l_param
    beta_b = max(l_param, 1)
    upper_bound = 1.0 - alpha + 1.0 / (n_cal + 1)

    unique_vals, counts = np.unique(np.round(true_scores, 12), return_counts=True)
    out: dict[str, Any] = {
        "n_total": int(n_total),
        "n_cal": int(n_cal),
        "n_test": int(n_total - n_cal),
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "theorem1_upper_bound": float(upper_bound),
        "beta_params": {"a": int(beta_a), "b": int(beta_b), "mean": float(beta_a / (beta_a + beta_b))},
        "mean_coverage": float(np.mean(covs)),
        "std_coverage": float(np.std(covs, ddof=1)),
        "mean_set_size": float(np.mean(sizes)),
        "std_set_size": float(np.std(sizes, ddof=1)),
        "mean_empty_rate": float(np.mean(empties)),
        "mean_singleton_rate": float(np.mean(singletons)),
        "mean_q_hat": float(np.mean(q_hats[np.isfinite(q_hats)])) if np.any(np.isfinite(q_hats)) else float("inf"),
        "exceeds_upper_bound": bool(np.mean(covs) > upper_bound),
        "score_tie_diagnostics": {
            "num_unique_true_scores": int(len(unique_vals)),
            "unique_fraction": float(len(unique_vals) / n_total),
            "max_tie_fraction": float(np.max(counts) / n_total),
        },
    }
    if return_arrays:
        out["coverages"] = covs
        out["set_sizes"] = sizes
    return out


def compute_scores_for_budget(data: dict[str, Any], b: int, m_use: int | None = None) -> dict[str, np.ndarray]:
    """Compute all relevant probability/score matrices for a dataset at budget b."""
    num_opts = data["num_options"]
    lp = data["by_budget"][b]["logprobs"]  # (N, M_b, 10)
    if m_use is not None and b > 0:
        lp = lp[:, :m_use, :]

    # Single-pass (rollout 0)
    lp0 = lp[:, 0, :]
    probs0 = softmax_over_valid(lp0, num_opts)
    logp0 = log_softmax_over_valid(lp0, num_opts)
    s_single_nll = scores_lac_nll(lp0, num_opts)
    s_single_lac = scores_lac(probs0)

    if b == 0:
        probs_marg = probs0
        s_marg_nll = s_single_nll
        s_marg_lac = s_single_lac
        probs_vote = probs0
    else:
        r_probs = softmax_over_valid(lp, num_opts)  # (N, M, 10)
        probs_marg = probs_marginalized_softmax(r_probs)
        s_marg_nll = scores_marginalized_nll(lp, num_opts)
        s_marg_lac = scores_lac(probs_marg)
        probs_vote = probs_hard_voting(r_probs, num_opts)

    return {
        "probs_single": probs0,
        "logp_single": logp0,
        "s_single_nll": s_single_nll,
        "s_single_lac": s_single_lac,
        "probs_marg": probs_marg,
        "s_marg_nll": s_marg_nll,
        "s_marg_lac": s_marg_lac,
        "probs_vote": probs_vote,
    }


def matched_rollout_scaling(data: dict[str, Any], budget: int) -> dict[str, Any]:
    """Evaluate 9B with the same eight thinking rollouts and splits as the other scales."""
    scores = compute_scores_for_budget(data, budget, m_use=8)["s_marg_nll"]
    labels = data["y_true"]
    result = {"q90": split_cp_quantile(scores[np.arange(len(labels)), labels], 0.10),
              "by_alpha": {}}
    for alpha in ALPHAS:
        metrics = fast_mc_split_cp(scores, labels, data["num_options"], alpha,
                                   n_cal=len(labels) // 2, n_splits=1000, seed=500 + budget)
        result["by_alpha"][f"{alpha:.2f}"] = {
            "mean_set_size": metrics["mean_set_size"],
            "mean_coverage": metrics["mean_coverage"],
        }
    return result


def eval_accuracy(probs: np.ndarray, y_true: np.ndarray, num_options: np.ndarray) -> float:
    valid = np.arange(probs.shape[1])[None, :] < num_options[:, None]
    masked = np.where(valid, probs, -1.0)
    preds = np.argmax(masked, axis=1)
    return float(np.mean(preds == y_true))


def out_of_fold_cp_sets(
    score_matrix: np.ndarray,
    y_true: np.ndarray,
    num_options: np.ndarray,
    alpha: float,
    n_folds: int = 10,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free K-fold cross-conformal sets on a fixed permutation shared across EN & HY."""
    rng = np.random.default_rng(seed)
    n_total = len(y_true)
    perm = rng.permutation(n_total)
    folds = np.array_split(perm, n_folds)
    true_scores = score_matrix[np.arange(n_total), y_true]
    pred_sets = np.zeros_like(score_matrix, dtype=bool)
    q_per_item = np.zeros(n_total, dtype=np.float64)

    for f_idx in range(n_folds):
        test_idx = folds[f_idx]
        cal_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
        q_hat = split_cp_quantile(true_scores[cal_idx], alpha)
        pred_sets[test_idx] = predict_sets(score_matrix[test_idx], q_hat, num_options[test_idx])
        q_per_item[test_idx] = q_hat

    return pred_sets, q_per_item


def run_mondrian_mc(
    score_matrix: np.ndarray,
    y_true: np.ndarray,
    num_options: np.ndarray,
    groups: np.ndarray,
    alpha: float,
    n_splits: int = 1000,
    seed: int = 42,
    stratified_half: bool = True,
) -> dict[str, Any]:
    """Run n_splits Global vs. Mondrian Split CP evaluations and aggregate per-group metrics."""
    rng = np.random.default_rng(seed)
    n_total, k_max = score_matrix.shape
    valid = np.arange(k_max)[None, :] < num_options[:, None]
    sm = np.where(valid, score_matrix, np.inf)
    true_scores = sm[np.arange(n_total), y_true]
    g_str = np.asarray([str(x) for x in groups])
    unique_groups = sorted(set(g_str))
    g_indices = {g: np.where(g_str == g)[0] for g in unique_groups}

    glob_cov_all = np.zeros(n_splits)
    glob_sz_all = np.zeros(n_splits)
    mond_cov_all = np.zeros(n_splits)
    mond_sz_all = np.zeros(n_splits)

    per_g_glob_cov = {g: np.zeros(n_splits) for g in unique_groups}
    per_g_glob_sz = {g: np.zeros(n_splits) for g in unique_groups}
    per_g_mond_cov = {g: np.zeros(n_splits) for g in unique_groups}
    per_g_mond_sz = {g: np.zeros(n_splits) for g in unique_groups}
    per_g_q = {g: np.zeros(n_splits) for g in unique_groups}

    for s in range(n_splits):
        if stratified_half:
            cal_parts, test_parts = [], []
            for g in unique_groups:
                idxs = rng.permutation(g_indices[g])
                half = len(idxs) // 2
                cal_parts.append(idxs[:half])
                test_parts.append(idxs[half:])
            cal_idx = np.concatenate(cal_parts)
            test_idx = np.concatenate(test_parts)
        else:
            perm = rng.permutation(n_total)
            half = n_total // 2
            cal_idx = perm[:half]
            test_idx = perm[half:]

        q_glob = split_cp_quantile(true_scores[cal_idx], alpha)
        glob_covered = true_scores[test_idx] <= q_glob
        glob_sizes = np.sum(sm[test_idx] <= q_glob, axis=1)
        glob_cov_all[s] = float(np.mean(glob_covered))
        glob_sz_all[s] = float(np.mean(glob_sizes))

        mond_covered_list = []
        mond_sizes_list = []
        cal_g = g_str[cal_idx]
        test_g = g_str[test_idx]

        for g in unique_groups:
            gc = cal_idx[cal_g == g]
            gt_mask = test_g == g
            gt = test_idx[gt_mask]
            if len(gt) == 0:
                continue
            qg = split_cp_quantile(true_scores[gc], alpha) if len(gc) >= 2 else q_glob
            per_g_q[g][s] = qg
            mc = true_scores[gt] <= qg
            ms = np.sum(sm[gt] <= qg, axis=1)
            per_g_glob_cov[g][s] = float(np.mean(glob_covered[gt_mask]))
            per_g_glob_sz[g][s] = float(np.mean(glob_sizes[gt_mask]))
            per_g_mond_cov[g][s] = float(np.mean(mc))
            per_g_mond_sz[g][s] = float(np.mean(ms))
            mond_covered_list.append(mc)
            mond_sizes_list.append(ms)

        mond_cov_all[s] = float(np.mean(np.concatenate(mond_covered_list)))
        mond_sz_all[s] = float(np.mean(np.concatenate(mond_sizes_list)))

    per_group_out = {}
    for g in unique_groups:
        n_g = len(g_indices[g])
        per_group_out[g] = {
            "n_total": int(n_g),
            "n_cal_approx": int(n_g // 2),
            "global_cov": float(np.mean(per_g_glob_cov[g])),
            "global_cov_std": float(np.std(per_g_glob_cov[g], ddof=1)),
            "global_size": float(np.mean(per_g_glob_sz[g])),
            "mondrian_cov": float(np.mean(per_g_mond_cov[g])),
            "mondrian_cov_std": float(np.std(per_g_mond_cov[g], ddof=1)),
            "mondrian_size": float(np.mean(per_g_mond_sz[g])),
            "mean_q_group": float(np.mean(per_g_q[g][np.isfinite(per_g_q[g])])) if np.any(np.isfinite(per_g_q[g])) else float("inf"),
        }

    return {
        "n_splits": n_splits,
        "alpha": alpha,
        "overall": {
            "global_cov": float(np.mean(glob_cov_all)),
            "global_size": float(np.mean(glob_sz_all)),
            "mondrian_cov": float(np.mean(mond_cov_all)),
            "mondrian_size": float(np.mean(mond_sz_all)),
            "size_cost": float(np.mean(mond_sz_all) - np.mean(glob_sz_all)),
        },
        "per_group": per_group_out,
    }


def _entropy_rows(probs: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.sum(np.where(probs > 1e-15, probs * np.log(probs), 0.0), axis=1)


def _boot_ci(arr: np.ndarray, seed: int = 2026, n_boot: int = 5000) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def compute_quantile_contagion(
    datasets: dict[str, dict[str, dict[str, Any]]],
    errata_set: set[int],
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Counterfactual decomposition of the Armenian Uncertainty Tax into Local Sharpness vs.
    Global Quantile Contagion, plus 2-Group Mondrian CP (Core STEM vs. Non-STEM) cure."""
    out: dict[str, Any] = {
        "core_stem_disciplines": sorted(CORE_STEM_DISCIPLINES),
        "alpha": alpha,
        "budget": 4096,
        "by_model": {},
    }
    for m in MODELS:
        mk = m["key"]
        de = datasets[mk]["en"]
        dh = datasets[mk]["hy"]
        en_map = {int(q): i for i, q in enumerate(de["question_ids"])}
        pidx = np.array([en_map[int(q)] for q in dh["question_ids"]], dtype=np.int64)
        yt = dh["y_true"]
        no = dh["num_options"]
        disc = dh["discipline"]
        n = len(yt)
        valid = np.arange(10)[None, :] < no[:, None]

        lp_en = de["by_budget"][4096]["logprobs"][pidx]
        lp_hy = dh["by_budget"][4096]["logprobs"]
        sm_en = scores_marginalized_nll(lp_en, no)
        sm_hy = scores_marginalized_nll(lp_hy, no)
        pm_en = np.mean(softmax_over_valid(lp_en, no), axis=1)
        pm_hy = np.mean(softmax_over_valid(lp_hy, no), axis=1)
        h_en = _entropy_rows(pm_en)
        h_hy = _entropy_rows(pm_hy)

        # Global 10-fold OOF paired conformal sets
        ps_en, q_en = out_of_fold_cp_sets(sm_en, yt, no, alpha=alpha, n_folds=10, seed=2026)
        ps_hy, q_hy = out_of_fold_cp_sets(sm_hy, yt, no, alpha=alpha, n_folds=10, seed=2026)
        sz_en = np.sum(ps_en, axis=1).astype(np.float64)
        sz_hy = np.sum(ps_hy, axis=1).astype(np.float64)
        # Counterfactual: Armenian scores evaluated at the English conformal threshold q_en
        sz_hy_at_qen = np.sum(valid & (sm_hy <= q_en[:, None]), axis=1).astype(np.float64)
        cov_hy_at_qen = float(np.mean(sm_hy[np.arange(n), yt] <= q_en))

        delta_tot = sz_hy - sz_en
        delta_local = sz_hy_at_qen - sz_en
        delta_contagion = sz_hy - sz_hy_at_qen

        tot_mean = float(np.mean(delta_tot))
        loc_mean = float(np.mean(delta_local))
        cnt_mean = float(np.mean(delta_contagion))

        # Per-discipline decomposition
        by_disc: dict[str, Any] = {}
        for g in sorted(set(str(x) for x in disc)):
            gm = np.array([str(x) == g for x in disc])
            by_disc[g] = {
                "n": int(np.sum(gm)),
                "is_core_stem": bool(g in CORE_STEM_DISCIPLINES),
                "total_tax": float(np.mean(delta_tot[gm])),
                "local_sharpness": float(np.mean(delta_local[gm])),
                "quantile_contagion": float(np.mean(delta_contagion[gm])),
                "entropy_en": float(np.mean(h_en[gm])),
                "entropy_hy": float(np.mean(h_hy[gm])),
                "en_size": float(np.mean(sz_en[gm])),
                "hy_size": float(np.mean(sz_hy[gm])),
            }

        # 2-Group Mondrian CP (Core STEM vs. Non-STEM) using exact same 10 folds
        g_stem = np.where(np.array([str(x) in CORE_STEM_DISCIPLINES for x in disc]), "CoreSTEM", "NonSTEM")
        rng = np.random.default_rng(2026)
        folds = np.array_split(rng.permutation(n), 10)
        ps_en_m = np.zeros_like(ps_en)
        ps_hy_m = np.zeros_like(ps_hy)
        ts_en = sm_en[np.arange(n), yt]
        ts_hy = sm_hy[np.arange(n), yt]
        q_by_g: dict[str, dict[str, list[float]]] = {
            "CoreSTEM": {"en": [], "hy": []},
            "NonSTEM": {"en": [], "hy": []},
        }
        for f in range(10):
            ti = folds[f]
            ci = np.concatenate([folds[j] for j in range(10) if j != f])
            for grp in ("CoreSTEM", "NonSTEM"):
                gc = ci[g_stem[ci] == grp]
                gt = ti[g_stem[ti] == grp]
                qe = split_cp_quantile(ts_en[gc], alpha)
                qh = split_cp_quantile(ts_hy[gc], alpha)
                q_by_g[grp]["en"].append(qe)
                q_by_g[grp]["hy"].append(qh)
                ps_en_m[gt] = predict_sets(sm_en[gt], qe, no[gt])
                ps_hy_m[gt] = predict_sets(sm_hy[gt], qh, no[gt])
        s_en_m = np.sum(ps_en_m, axis=1).astype(np.float64)
        s_hy_m = np.sum(ps_hy_m, axis=1).astype(np.float64)

        mond_groups: dict[str, Any] = {}
        for grp in ("CoreSTEM", "NonSTEM"):
            gm = g_stem == grp
            d_glob = delta_tot[gm]
            d_mond = (s_hy_m - s_en_m)[gm]
            _, pw_glob = stats.wilcoxon(sz_hy[gm], sz_en[gm]) if np.any(d_glob != 0) else (0.0, 1.0)
            _, pw_mond = stats.wilcoxon(s_hy_m[gm], s_en_m[gm]) if np.any(d_mond != 0) else (0.0, 1.0)
            g_tax = float(np.mean(d_glob))
            m_tax = float(np.mean(d_mond))
            mond_groups[grp] = {
                "n": int(np.sum(gm)),
                "q_en": float(np.mean(q_by_g[grp]["en"])),
                "q_hy": float(np.mean(q_by_g[grp]["hy"])),
                "global_en_size": float(np.mean(sz_en[gm])),
                "global_hy_size": float(np.mean(sz_hy[gm])),
                "global_tax": g_tax,
                "global_tax_ci95": _boot_ci(d_glob, seed=1100),
                "global_wilcox_p": float(pw_glob),
                "global_en_cov": float(np.mean(ps_en[gm, yt[gm]])),
                "global_hy_cov": float(np.mean(ps_hy[gm, yt[gm]])),
                "mondrian_en_size": float(np.mean(s_en_m[gm])),
                "mondrian_hy_size": float(np.mean(s_hy_m[gm])),
                "mondrian_tax": m_tax,
                "mondrian_tax_ci95": _boot_ci(d_mond, seed=1200),
                "mondrian_wilcox_p": float(pw_mond),
                "mondrian_en_cov": float(np.mean(ps_en_m[gm, yt[gm]])),
                "mondrian_hy_cov": float(np.mean(ps_hy_m[gm, yt[gm]])),
                "tax_reduction_pct": float(100.0 * (1.0 - m_tax / g_tax)) if abs(g_tax) > 1e-9 else 0.0,
            }

        # Clean-992 sensitivity check on Core STEM Mondrian tax
        clean_mask = np.array([int(q) not in errata_set for q in dh["question_ids"]])
        cs_clean = (g_stem == "CoreSTEM") & clean_mask
        core_stem_clean992_mond_tax = float(np.mean((s_hy_m - s_en_m)[cs_clean]))

        q_en_mean = float(np.mean(q_en))
        q_hy_mean = float(np.mean(q_hy))
        out["by_model"][mk] = {
            "q_en_mean": q_en_mean,
            "q_hy_mean": q_hy_mean,
            "implied_p_en": float(np.exp(-q_en_mean)),
            "implied_p_hy": float(np.exp(-q_hy_mean)),
            "cutoff_ratio_en_over_hy": float(np.exp(q_hy_mean - q_en_mean)),
            "mean_entropy_en": float(np.mean(h_en)),
            "mean_entropy_hy": float(np.mean(h_hy)),
            "total_tax": tot_mean,
            "local_sharpness_shift": loc_mean,
            "local_sharpness_pct": float(100.0 * loc_mean / tot_mean) if abs(tot_mean) > 1e-9 else 0.0,
            "quantile_contagion": cnt_mean,
            "quantile_contagion_pct": float(100.0 * cnt_mean / tot_mean) if abs(tot_mean) > 1e-9 else 0.0,
            "local_ci95": _boot_ci(delta_local, seed=1300),
            "contagion_ci95": _boot_ci(delta_contagion, seed=1400),
            "hy_at_qen_cov": cov_hy_at_qen,
            "overall_mondrian_en_size": float(np.mean(s_en_m)),
            "overall_mondrian_hy_size": float(np.mean(s_hy_m)),
            "overall_mondrian_tax": float(np.mean(s_hy_m - s_en_m)),
            "overall_mondrian_en_cov": float(np.mean(ps_en_m[np.arange(n), yt])),
            "overall_mondrian_hy_cov": float(np.mean(ps_hy_m[np.arange(n), yt])),
            "core_stem_clean992_mond_tax": core_stem_clean992_mond_tax,
            "mondrian_2group": mond_groups,
            "by_discipline": by_disc,
        }
    return out


def main() -> None:
    only_contagion = "--only-contagion" in sys.argv
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text())

    en_nonpaired_set = set(int(x) for x in manifest["question_ids"]["en_eval_nonpaired_2800"])
    en_paired_set = set(int(x) for x in manifest["question_ids"]["en_paired_994"])
    hy_eval_set = set(int(x) for x in manifest["question_ids"]["hy_eval_994"])
    errata_set = set(int(x) for x in manifest["paired_en_hy_reconciliation"]["upstream_label_errata_qids"])

    assert en_nonpaired_set.isdisjoint(hy_eval_set), "Manifest leakage assertion failed!"
    assert en_paired_set == hy_eval_set, "Paired EN and HY question_ids must match 100%!"

    print("Loading all 8 validated Parquets...")
    datasets: dict[str, dict[str, dict[str, Any]]] = {}
    for m in MODELS:
        k = m["key"]
        datasets[k] = {
            "en": load_parquet_structured(PARQUET_DIR / f"predictions_{m['tag']}_en.parquet"),
            "hy": load_parquet_structured(PARQUET_DIR / f"predictions_{m['tag']}_hy.parquet"),
        }
        # Assert exact question_id sets
        assert len(datasets[k]["en"]["question_ids"]) == 3794
        assert len(datasets[k]["hy"]["question_ids"]) == 994
        assert set(datasets[k]["hy"]["question_ids"].tolist()) == hy_eval_set

    print(f"Loaded all 8 Parquets in {time.time() - t0:.1f}s.")

    if only_contagion:
        out_json = REPORT_DIR / "analysis_results.json"
        existing = json.loads(out_json.read_text())
        print("[FAST] Computing Quantile Contagion decomposition & 2-Group Mondrian cure...")
        existing["quantile_contagion"] = compute_quantile_contagion(datasets, errata_set)
        out_json.write_text(json.dumps(existing, indent=2))
        print(f"Updated {out_json} in {time.time() - t0:.1f}s.")
        return

    results: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": MODELS,
        "budgets": BUDGETS,
        "alphas": ALPHAS,
        "manifest_summary": {
            "en_combined_n": 3794,
            "en_nonpaired_n": len(en_nonpaired_set),
            "paired_n": len(en_paired_set),
            "clean_paired_n": len(en_paired_set - errata_set),
            "errata_qids": sorted(errata_set),
        },
    }
    plot_cache: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 0. EXTRACTION HEALTH & FLOAT64 UNDERFLOW AUDIT
    # ------------------------------------------------------------------
    print("[0/7] Extraction health & float64 underflow audit...")
    health: dict[str, Any] = {}
    for m in MODELS:
        mk = m["key"]
        health[mk] = {}
        for lang in ("en", "hy"):
            d = datasets[mk][lang]
            num_opts = d["num_options"]
            y_true = d["y_true"]
            # B=4096 diagnostics
            lp4096 = d["by_budget"][4096]["logprobs"]  # (N, M, 10)
            p_r0 = softmax_over_valid(lp4096[:, 0, :], num_opts)
            logp_r0 = log_softmax_over_valid(lp4096[:, 0, :], num_opts)
            p_y_r0 = p_r0[np.arange(len(y_true)), y_true]
            logp_y_r0 = logp_r0[np.arange(len(y_true)), y_true]
            sat_count_r0 = int(np.sum((1.0 - p_y_r0) == 1.0))

            # Marginalized saturation check
            p_all = softmax_over_valid(lp4096, num_opts)
            p_marg = probs_marginalized_softmax(p_all)
            p_y_marg = p_marg[np.arange(len(y_true)), y_true]
            sat_count_marg = int(np.sum((1.0 - p_y_marg) == 1.0))

            # Freeform agreement at B=4096 (where freeform >= 0)
            valid_mask = np.arange(10)[None, None, :] < num_opts[:, None, None]
            forced_preds = np.argmax(np.where(valid_mask, lp4096, -np.inf), axis=-1)
            ff = d["rollout_freeform"]
            parsed = ff >= 0
            agree_4096 = float(np.mean(forced_preds[parsed] == ff[parsed])) if np.any(parsed) else float("nan")
            parsed_rate = float(np.mean(parsed))

            # B=0 agreement
            lp0 = d["by_budget"][0]["logprobs"][:, 0, :]
            valid0 = np.arange(10)[None, :] < num_opts[:, None]
            forced0 = np.argmax(np.where(valid0, lp0, -np.inf), axis=-1)
            ff0 = d["b0_freeform"]
            parsed0 = ff0 >= 0
            agree_b0 = float(np.mean(forced0[parsed0] == ff0[parsed0])) if np.any(parsed0) else float("nan")

            # Pairwise rollout disagreement at B=4096
            n_i, m_i = forced_preds.shape
            disagree_all = []
            disagree_err = []
            r0_wrong = forced_preds[:, 0] != y_true
            for i in range(n_i):
                # pairwise disagreement = 1 - sum_k c_k*(c_k-1) / (M*(M-1))
                counts = np.bincount(forced_preds[i], minlength=10)
                same_pairs = np.sum(counts * (counts - 1))
                dis = 1.0 - same_pairs / (m_i * (m_i - 1))
                disagree_all.append(dis)
                if r0_wrong[i]:
                    disagree_err.append(dis)

            # Trace language breakdown
            tl_flat = d["rollout_lang"].ravel()
            tl_counts = {lbl: float(np.mean(tl_flat == lbl)) for lbl in ("en", "hy", "mixed", "other")}

            health[mk][lang] = {
                "n_items": int(len(y_true)),
                "M": int(d["M"]),
                "median_option_mass_b0": float(np.median(d["by_budget"][0]["mass"])),
                "median_option_mass_b4096": float(np.median(d["by_budget"][4096]["mass"])),
                "p05_option_mass_b4096": float(np.percentile(d["by_budget"][4096]["mass"], 5)),
                "freeform_parsed_rate_b4096": parsed_rate,
                "freeform_agreement_b0": agree_b0,
                "freeform_agreement_b4096": agree_4096,
                "mean_think_tokens_4096": float(np.mean(d["rollout_think_tok"])),
                "median_think_tokens_4096": float(np.median(d["rollout_think_tok"])),
                "hit_cap_4096_rate": float(np.mean(d["rollout_hit_4096"])),
                "loop_rate_4096": float(np.mean(d["rollout_loop"])),
                "min_p_y_single_4096": float(np.min(p_y_r0)),
                "min_logp_y_single_4096": float(np.min(logp_y_r0)),
                "float64_saturated_single_count": sat_count_r0,
                "float64_saturated_marg_count": sat_count_marg,
                "mean_pairwise_disagreement_all": float(np.mean(disagree_all)),
                "mean_pairwise_disagreement_on_r0_errors": float(np.mean(disagree_err)),
                "trace_lang_fractions": tl_counts,
            }
    results["health_audit"] = health

    # ------------------------------------------------------------------
    # 1. EXPERIMENT 1: FINITE-SAMPLE BOUNDS & NAIVE CALIBRATION COLLAPSE
    # ------------------------------------------------------------------
    print("[1/7] Experiment 1: Finite-sample bounds, Beta density & naive thresholding...")
    d9_en = datasets["9B"]["en"]
    sc9_en_4096 = compute_scores_for_budget(d9_en, 4096)

    exp1_ncal: dict[str, Any] = {}
    for n_cal in [50, 200, 1000, 3000]:
        res_marg = fast_mc_split_cp(
            sc9_en_4096["s_marg_nll"], d9_en["y_true"], d9_en["num_options"],
            alpha=0.10, n_cal=n_cal, n_splits=1000, seed=100 + n_cal, return_arrays=True
        )
        res_single = fast_mc_split_cp(
            sc9_en_4096["s_single_nll"], d9_en["y_true"], d9_en["num_options"],
            alpha=0.10, n_cal=n_cal, n_splits=1000, seed=200 + n_cal, return_arrays=True
        )
        # Theoretical Beta vs Empirical KS test (note: finite test set adds binomial noise;
        # theoretical distribution of conditional coverage P(Y in C | D_cal) is Beta(n+1-l, l);
        # empirical mean over n_test has variance Var(Beta) + E[p(1-p)]/n_test)
        a_b = res_marg["beta_params"]["a"]
        b_b = res_marg["beta_params"]["b"]
        beta_mean = a_b / (a_b + b_b)
        beta_var = (a_b * b_b) / (((a_b + b_b) ** 2) * (a_b + b_b + 1))
        n_test = 3794 - n_cal
        expected_emp_std = float(np.sqrt(beta_var + beta_mean * (1.0 - beta_mean) / n_test))

        plot_cache[f"exp1_cov_marg_ncal{n_cal}"] = res_marg.pop("coverages")
        plot_cache[f"exp1_sz_marg_ncal{n_cal}"] = res_marg.pop("set_sizes")
        plot_cache[f"exp1_cov_single_ncal{n_cal}"] = res_single.pop("coverages")
        plot_cache[f"exp1_sz_single_ncal{n_cal}"] = res_single.pop("set_sizes")

        exp1_ncal[str(n_cal)] = {
            "marg_nll": res_marg,
            "single_nll": res_single,
            "theoretical_beta_mean": float(beta_mean),
            "theoretical_beta_std": float(np.sqrt(beta_var)),
            "expected_finite_test_std": expected_emp_std,
        }

    # Naive thresholding collapse & hyper-peaked overconfidence across all models & budgets
    naive_collapse: dict[str, Any] = {}
    for m in MODELS:
        mk = m["key"]
        naive_collapse[mk] = {}
        for lang in ("en", "hy"):
            d = datasets[mk][lang]
            naive_collapse[mk][lang] = {}
            for b in BUDGETS:
                sc = compute_scores_for_budget(d, b)
                p0 = sc["probs_single"]
                pm = sc["probs_marg"]
                yt = d["y_true"]
                no = d["num_options"]

                n_aps_s = evaluate_naive_thresholding(p0, yt, no, alpha=0.10, mode="aps")
                n_lac_s = evaluate_naive_thresholding(p0, yt, no, alpha=0.10, mode="lac")
                n_aps_m = evaluate_naive_thresholding(pm, yt, no, alpha=0.10, mode="aps")

                # Overconfidence stats on wrong predictions (single-pass & marg)
                pred0 = np.argmax(p0, axis=1)
                maxp0 = np.max(p0, axis=1)
                wrong0 = pred0 != yt
                predm = np.argmax(pm, axis=1)
                maxpm = np.max(pm, axis=1)
                wrongm = predm != yt

                naive_collapse[mk][lang][str(b)] = {
                    "naive_aps_single": n_aps_s,
                    "naive_lac_single": n_lac_s,
                    "naive_aps_marg": n_aps_m,
                    "single_wrong_gt99": float(np.mean(maxp0[wrong0] > 0.99)) if np.any(wrong0) else 0.0,
                    "single_wrong_gt999": float(np.mean(maxp0[wrong0] > 0.999)) if np.any(wrong0) else 0.0,
                    "single_all_gt99": float(np.mean(maxp0 > 0.99)),
                    "marg_wrong_gt99": float(np.mean(maxpm[wrongm] > 0.99)) if np.any(wrongm) else 0.0,
                    "marg_wrong_gt999": float(np.mean(maxpm[wrongm] > 0.999)) if np.any(wrongm) else 0.0,
                    "marg_all_gt99": float(np.mean(maxpm > 0.99)),
                }

    results["exp1"] = {
        "ncal_sweep_qwen35_9b_en_b4096_alpha10": exp1_ncal,
        "naive_collapse": naive_collapse,
    }

    # ------------------------------------------------------------------
    # 2. EXPERIMENT 2: SCORE DEGENERACY, TIES & ROLLOUT SATURATION
    # ------------------------------------------------------------------
    print("[2/7] Experiment 2: Score degeneracy, ties, and rollout saturation (M=1..16)...")
    exp2_scores: dict[str, Any] = {}
    for mk in ("4B", "9B", "27B"):
        exp2_scores[mk] = {}
        for lang in ("en", "hy"):
            d = datasets[mk][lang]
            n_tot = len(d["y_true"])
            n_cal = n_tot // 2
            sc = compute_scores_for_budget(d, 4096)
            rng_aps = np.random.default_rng(2026)
            rng_vote = np.random.default_rng(2027)
            rng_maps = np.random.default_rng(2028)

            s_single_nll = sc["s_single_nll"]
            s_single_lac = sc["s_single_lac"]
            s_det_aps = scores_aps(sc["probs_single"], d["num_options"], randomized=False)
            s_rand_aps = scores_aps(sc["probs_single"], d["num_options"], randomized=True, rng=rng_aps)
            s_det_vote = scores_lac(sc["probs_vote"])
            # Randomized tie-broken hard voting: add U(0, 1e-6) noise to break discrete ties
            noise = rng_vote.uniform(0.0, 1e-6, size=s_det_vote.shape)
            s_rand_vote = s_det_vote + noise
            s_marg_nll = sc["s_marg_nll"]
            s_marg_aps_rand = scores_aps(sc["probs_marg"], d["num_options"], randomized=True, rng=rng_maps)

            score_map = {
                "single_lac_nll": s_single_nll,
                "single_lac_1mp": s_single_lac,
                "det_aps": s_det_aps,
                "rand_aps": s_rand_aps,
                "det_hard_vote": s_det_vote,
                "rand_hard_vote": s_rand_vote,
                "marg_softmax_nll": s_marg_nll,
                "marg_aps_rand": s_marg_aps_rand,
            }
            exp2_scores[mk][lang] = {}
            for sname, smat in score_map.items():
                keep_arr = (mk == "9B")
                res = fast_mc_split_cp(
                    smat, d["y_true"], d["num_options"],
                    alpha=0.10, n_cal=n_cal, n_splits=1000, seed=300, return_arrays=keep_arr
                )
                if keep_arr:
                    plot_cache[f"exp2_9b_{lang}_{sname}_cov"] = res.pop("coverages")
                    plot_cache[f"exp2_9b_{lang}_{sname}_sz"] = res.pop("set_sizes")
                exp2_scores[mk][lang][sname] = res

    # Rollout saturation M in {1, 2, 4, 8, 16} on Qwen3.5-9B (EN & HY)
    exp2_msat: dict[str, Any] = {}
    for lang in ("en", "hy"):
        d = datasets["9B"][lang]
        n_cal = len(d["y_true"]) // 2
        exp2_msat[lang] = {}
        for m_val in [1, 2, 4, 8, 16]:
            sc_m = compute_scores_for_budget(d, 4096, m_use=m_val)
            res_marg = fast_mc_split_cp(
                sc_m["s_marg_nll"], d["y_true"], d["num_options"],
                alpha=0.10, n_cal=n_cal, n_splits=1000, seed=400 + m_val
            )
            s_dv = scores_lac(sc_m["probs_vote"])
            rng_v = np.random.default_rng(400 + m_val)
            s_rv = s_dv + rng_v.uniform(0.0, 1e-6, size=s_dv.shape)
            res_dv = fast_mc_split_cp(
                s_dv, d["y_true"], d["num_options"],
                alpha=0.10, n_cal=n_cal, n_splits=1000, seed=400 + m_val
            )
            res_rv = fast_mc_split_cp(
                s_rv, d["y_true"], d["num_options"],
                alpha=0.10, n_cal=n_cal, n_splits=1000, seed=400 + m_val
            )
            exp2_msat[lang][str(m_val)] = {
                "acc_marg": eval_accuracy(sc_m["probs_marg"], d["y_true"], d["num_options"]),
                "acc_vote": eval_accuracy(sc_m["probs_vote"], d["y_true"], d["num_options"]),
                "marg_softmax_nll": res_marg,
                "det_hard_vote": res_dv,
                "rand_hard_vote": res_rv,
            }

    results["exp2"] = {
        "score_comparison_b4096_alpha10": exp2_scores,
        "rollout_saturation_qwen35_9b_b4096_alpha10": exp2_msat,
    }

    # ------------------------------------------------------------------
    # 3. EXPERIMENT 3: PARAMETER SCALING VS. TEST-TIME REASONING SCALING
    # ------------------------------------------------------------------
    print("[3/7] Experiment 3: Full 4-model x 6-budget x 3-alpha scaling sweep...")
    exp3: dict[str, Any] = {}
    for m in MODELS:
        mk = m["key"]
        exp3[mk] = {}
        for lang in ("en", "hy"):
            d = datasets[mk][lang]
            n_cal = len(d["y_true"]) // 2
            exp3[mk][lang] = {}
            for b in BUDGETS:
                sc = compute_scores_for_budget(d, b)
                eff_tok_mean = float(np.mean(d["by_budget"][b]["eff_tokens"]))
                eff_tok_med = float(np.median(d["by_budget"][b]["eff_tokens"]))
                trunc_rate = float(np.mean(d["by_budget"][b]["truncated"]))
                acc_s = eval_accuracy(sc["probs_single"], d["y_true"], d["num_options"])
                acc_m = eval_accuracy(sc["probs_marg"], d["y_true"], d["num_options"])

                b_dict: dict[str, Any] = {
                    "mean_eff_tokens": eff_tok_mean,
                    "median_eff_tokens": eff_tok_med,
                    "truncation_rate": trunc_rate,
                    "acc_single": acc_s,
                    "acc_marg": acc_m,
                    "by_alpha": {},
                }
                for alpha in ALPHAS:
                    a_key = f"{alpha:.2f}"
                    r_single = fast_mc_split_cp(
                        sc["s_single_nll"], d["y_true"], d["num_options"],
                        alpha=alpha, n_cal=n_cal, n_splits=1000, seed=500 + b
                    )
                    if b == 0:
                        r_marg = r_single
                    else:
                        r_marg = fast_mc_split_cp(
                            sc["s_marg_nll"], d["y_true"], d["num_options"],
                            alpha=alpha, n_cal=n_cal, n_splits=1000, seed=500 + b
                        )
                    b_dict["by_alpha"][a_key] = {
                        "single_nll": r_single,
                        "marg_nll": r_marg,
                    }
                if mk == "9B" and b > 0:
                    b_dict["marg_nll_m8"] = matched_rollout_scaling(d, b)
                exp3[mk][lang][str(b)] = b_dict
    results["exp3"] = exp3

    # ------------------------------------------------------------------
    # 4. EXPERIMENT 4: SUBGROUP CONDITIONAL COVERAGE & MONDRIAN CP
    # ------------------------------------------------------------------
    print("[4/7] Experiment 4: Subgroup conditional coverage & Mondrian CP (disciplines + completion)...")
    exp4_disc: dict[str, Any] = {}
    for mk in ("4B", "9B", "27B"):
        d = datasets[mk]["en"]
        # Use strictly balanced en_eval_nonpaired_2800 (exact 200/discipline x 14)
        mask_2800 = np.array([int(q) in en_nonpaired_set for q in d["question_ids"]])
        assert int(np.sum(mask_2800)) == 2800
        sc = compute_scores_for_budget(d, 4096)
        exp4_disc[mk] = {
            "marg_nll": run_mondrian_mc(
                sc["s_marg_nll"][mask_2800], d["y_true"][mask_2800], d["num_options"][mask_2800],
                d["discipline"][mask_2800], alpha=0.10, n_splits=1000, seed=600, stratified_half=True
            ),
            "single_nll": run_mondrian_mc(
                sc["s_single_nll"][mask_2800], d["y_true"][mask_2800], d["num_options"][mask_2800],
                d["discipline"][mask_2800], alpha=0.10, n_splits=1000, seed=600, stratified_half=True
            ),
        }

    # Completion status stratification (naturally finished vs. truncated at B=4096)
    exp4_comp: dict[str, Any] = {}
    for mk in ("0.8B", "4B", "9B", "27B"):
        exp4_comp[mk] = {}
        for lang in ("en", "hy"):
            d = datasets[mk][lang]
            sc = compute_scores_for_budget(d, 4096)
            # Single-pass completion status (rollout 0)
            r0_trunc = d["rollout_hit_4096"][:, 0]
            g_single = np.where(r0_trunc, "truncated", "finished")
            # Multi-rollout completion strata: all_finished (0% trunc), partial (0<f<1), all_truncated (100% trunc)
            trunc_frac = np.mean(d["rollout_hit_4096"], axis=1)
            g_marg_2 = np.where(trunc_frac > 0.0, "any_truncated", "all_finished")
            g_marg_3 = np.where(
                trunc_frac == 0.0, "all_finished",
                np.where(trunc_frac == 1.0, "all_truncated", "mixed_truncated")
            )

            # Accuracy by completion stratum
            pred_s = np.argmax(sc["probs_single"], axis=1)
            pred_m = np.argmax(sc["probs_marg"], axis=1)
            acc_by_single_g = {
                str(g): {"n": int(np.sum(g_single == g)), "acc": float(np.mean(pred_s[g_single == g] == d["y_true"][g_single == g]))}
                for g in ("finished", "truncated") if np.any(g_single == g)
            }
            acc_by_marg3_g = {
                str(g): {"n": int(np.sum(g_marg_3 == g)), "acc": float(np.mean(pred_m[g_marg_3 == g] == d["y_true"][g_marg_3 == g]))}
                for g in ("all_finished", "mixed_truncated", "all_truncated") if np.any(g_marg_3 == g)
            }

            exp4_comp[mk][lang] = {
                "acc_single_by_status": acc_by_single_g,
                "acc_marg_by_3status": acc_by_marg3_g,
                "single_mondrian": run_mondrian_mc(
                    sc["s_single_nll"], d["y_true"], d["num_options"], g_single,
                    alpha=0.10, n_splits=1000, seed=610, stratified_half=True
                ),
                "marg_mondrian_2group": run_mondrian_mc(
                    sc["s_marg_nll"], d["y_true"], d["num_options"], g_marg_2,
                    alpha=0.10, n_splits=1000, seed=611, stratified_half=True
                ),
                "marg_mondrian_3group": run_mondrian_mc(
                    sc["s_marg_nll"], d["y_true"], d["num_options"], g_marg_3,
                    alpha=0.10, n_splits=1000, seed=612, stratified_half=True
                ),
            }

    results["exp4"] = {
        "disciplines_balanced_2800_b4096_alpha10": exp4_disc,
        "completion_status_b4096_alpha10": exp4_comp,
    }

    # ------------------------------------------------------------------
    # 5a/5b/5c. EXPERIMENT 5: EXCHANGEABILITY SHIFTS (DOMAIN, BUDGET, LANGUAGE)
    # ------------------------------------------------------------------
    print("[5/7] Experiment 5a/5b/5c: Exchangeability shifts (Domain, Budget, Language)...")
    exp5_shifts: dict[str, Any] = {
        "domain_shift": {},
        "budget_shift": {},
        "language_shift": {},
    }

    for m in MODELS:
        mk = m["key"]
        d_en = datasets[mk]["en"]
        d_hy = datasets[mk]["hy"]
        sc_en_4096 = compute_scores_for_budget(d_en, 4096)
        sc_en_0 = compute_scores_for_budget(d_en, 0)
        sc_hy_4096 = compute_scores_for_budget(d_hy, 4096)
        sc_hy_0 = compute_scores_for_budget(d_hy, 0)

        # (5a) Domain shift on balanced en_eval_nonpaired_2800 (STEM=1000 vs Humanities=800)
        mask_2800 = np.array([int(q) in en_nonpaired_set for q in d_en["question_ids"]])
        stem_mask = mask_2800 & np.array([str(g) in STEM_DISCIPLINES for g in d_en["discipline"]])
        hum_mask = mask_2800 & np.array([str(g) in HUMANITIES_DISCIPLINES for g in d_en["discipline"]])

        dom_out = {}
        for sc_name, smat in (("marg_nll", sc_en_4096["s_marg_nll"]), ("single_nll", sc_en_4096["s_single_nll"])):
            ts = smat[np.arange(len(d_en["y_true"])), d_en["y_true"]]
            q_stem = split_cp_quantile(ts[stem_mask], 0.10)
            q_hum = split_cp_quantile(ts[hum_mask], 0.10)
            ps_s2h = predict_sets(smat[hum_mask], q_stem, d_en["num_options"][hum_mask])
            ps_h2s = predict_sets(smat[stem_mask], q_hum, d_en["num_options"][stem_mask])
            dom_out[sc_name] = {
                "n_stem": int(np.sum(stem_mask)),
                "n_humanities": int(np.sum(hum_mask)),
                "q_stem": q_stem,
                "q_humanities": q_hum,
                "stem_to_humanities": evaluate_prediction_sets(ps_s2h, d_en["y_true"][hum_mask]),
                "humanities_to_stem": evaluate_prediction_sets(ps_h2s, d_en["y_true"][stem_mask]),
            }
        exp5_shifts["domain_shift"][mk] = dom_out

        # (5b) Budget shift on EN (N=3,794, 500 random 50/50 cal/test splits)
        rng_bs = np.random.default_rng(700)
        n_en = len(d_en["y_true"])
        half_en = n_en // 2
        bshift_out = {}
        for sc_name, sm0, sm4 in (
            ("marg_nll", sc_en_0["s_marg_nll"], sc_en_4096["s_marg_nll"]),
            ("single_nll", sc_en_0["s_single_nll"], sc_en_4096["s_single_nll"]),
        ):
            ts0 = sm0[np.arange(n_en), d_en["y_true"]]
            ts4 = sm4[np.arange(n_en), d_en["y_true"]]
            c_0to4, sz_0to4, c_4to0, sz_4to0 = [], [], [], []
            q0_list, q4_list = [], []
            for _ in range(500):
                perm = rng_bs.permutation(n_en)
                ci, ti = perm[:half_en], perm[half_en:]
                q0 = split_cp_quantile(ts0[ci], 0.10)
                q4 = split_cp_quantile(ts4[ci], 0.10)
                q0_list.append(q0)
                q4_list.append(q4)
                p_0to4 = predict_sets(sm4[ti], q0, d_en["num_options"][ti])
                p_4to0 = predict_sets(sm0[ti], q4, d_en["num_options"][ti])
                m_0to4 = evaluate_prediction_sets(p_0to4, d_en["y_true"][ti])
                m_4to0 = evaluate_prediction_sets(p_4to0, d_en["y_true"][ti])
                c_0to4.append(m_0to4["coverage"])
                sz_0to4.append(m_0to4["mean_set_size"])
                c_4to0.append(m_4to0["coverage"])
                sz_4to0.append(m_4to0["mean_set_size"])
            bshift_out[sc_name] = {
                "mean_q_b0": float(np.mean(q0_list)),
                "mean_q_b4096": float(np.mean(q4_list)),
                "b0_to_b4096": {"coverage": float(np.mean(c_0to4)), "std_cov": float(np.std(c_0to4, ddof=1)), "mean_set_size": float(np.mean(sz_0to4))},
                "b4096_to_b0": {"coverage": float(np.mean(c_4to0)), "std_cov": float(np.std(c_4to0, ddof=1)), "mean_set_size": float(np.mean(sz_4to0))},
            }
        exp5_shifts["budget_shift"][mk] = bshift_out

        # (5c) Leakage-free Language shift: calibrate strictly on en_eval_nonpaired_2800 -> test on hy_eval_994
        lshift_out = {}
        for b_tag, sc_e, sc_h in (("0", sc_en_0, sc_hy_0), ("4096", sc_en_4096, sc_hy_4096)):
            lshift_out[b_tag] = {}
            for sc_name in ("marg_nll", "single_nll"):
                key_s = "s_" + sc_name
                sm_e = sc_e[key_s][mask_2800]
                yt_e = d_en["y_true"][mask_2800]
                no_e = d_en["num_options"][mask_2800]
                sm_h = sc_h[key_s]
                yt_h = d_hy["y_true"]
                no_h = d_hy["num_options"]

                ts_e = sm_e[np.arange(len(yt_e)), yt_e]
                ts_h = sm_h[np.arange(len(yt_h)), yt_h]
                q_en = split_cp_quantile(ts_e, 0.10)
                q_hy = split_cp_quantile(ts_h, 0.10)

                ps_e2h = predict_sets(sm_h, q_en, no_h)
                ps_h2e = predict_sets(sm_e, q_hy, no_e)
                lshift_out[b_tag][sc_name] = {
                    "n_en_cal": int(len(yt_e)),
                    "n_hy_test": int(len(yt_h)),
                    "q_en_nonpaired": q_en,
                    "q_hy": q_hy,
                    "en_to_hy": evaluate_prediction_sets(ps_e2h, yt_h),
                    "hy_to_en": evaluate_prediction_sets(ps_h2e, yt_e),
                }
        exp5_shifts["language_shift"][mk] = lshift_out

    results["exp5_shifts"] = exp5_shifts

    # ------------------------------------------------------------------
    # 5d. MUST-HAVE MATCHED EN <-> HY CONFORMAL SET COMPARISON (paired994)
    # ------------------------------------------------------------------
    print("[6/7] Experiment 5d (MUST-HAVE): Matched EN <-> HY Conformal Set Study on paired994...")
    exp5_paired: dict[str, Any] = {"by_model_budget": {}, "by_discipline_9b_27b": {}, "clean992_sensitivity": {}}

    for m in MODELS:
        mk = m["key"]
        d_en = datasets[mk]["en"]
        d_hy = datasets[mk]["hy"]

        # Extract exact paired 994 indices in EN matching HY sorted question_ids
        en_qid_to_idx = {int(q): i for i, q in enumerate(d_en["question_ids"])}
        hy_qids = d_hy["question_ids"]
        en_pair_idx = np.array([en_qid_to_idx[int(q)] for q in hy_qids], dtype=np.int64)

        # Strict assertions on exact pairing
        assert np.array_equal(d_en["question_ids"][en_pair_idx], d_hy["question_ids"])
        assert np.array_equal(d_en["num_options"][en_pair_idx], d_hy["num_options"])
        assert np.array_equal(d_en["y_true"][en_pair_idx], d_hy["y_true"])
        assert np.array_equal(d_en["discipline"][en_pair_idx], d_hy["discipline"])

        clean992_mask = np.array([int(q) not in errata_set for q in hy_qids])
        assert int(np.sum(clean992_mask)) == 992

        exp5_paired["by_model_budget"][mk] = {}
        for b in BUDGETS:
            sc_e = compute_scores_for_budget(d_en, b)
            sc_h = compute_scores_for_budget(d_hy, b)

            sm_e = sc_e["s_marg_nll"][en_pair_idx]
            sm_h = sc_h["s_marg_nll"]
            sm_e_s = sc_e["s_single_nll"][en_pair_idx]
            sm_h_s = sc_h["s_single_nll"]

            yt = d_hy["y_true"]
            no = d_hy["num_options"]
            acc_en = eval_accuracy(sc_e["probs_marg"][en_pair_idx], yt, no)
            acc_hy = eval_accuracy(sc_h["probs_marg"], yt, no)
            acc_en_s = eval_accuracy(sc_e["probs_single"][en_pair_idx], yt, no)
            acc_hy_s = eval_accuracy(sc_h["probs_single"], yt, no)

            # Protocol 1: 1,000 paired 50/50 splits (identical question_id cal/test split in EN & HY)
            rng_p = np.random.default_rng(800 + b)
            n_p = len(yt)
            half_p = n_p // 2
            ts_e = sm_e[np.arange(n_p), yt]
            ts_h = sm_h[np.arange(n_p), yt]
            valid_p = np.arange(10)[None, :] < no[:, None]
            sm_e_m = np.where(valid_p, sm_e, np.inf)
            sm_h_m = np.where(valid_p, sm_h, np.inf)

            mc_en_sz, mc_hy_sz, mc_diff = [], [], []
            mc_en_cov, mc_hy_cov = [], []
            k_idx_p = int(np.ceil((half_p + 1) * 0.90))
            for _ in range(1000):
                perm = rng_p.permutation(n_p)
                ci, ti = perm[:half_p], perm[half_p:]
                qe = float(np.partition(ts_e[ci], k_idx_p - 1)[k_idx_p - 1])
                qh = float(np.partition(ts_h[ci], k_idx_p - 1)[k_idx_p - 1])
                se = np.sum(sm_e_m[ti] <= qe, axis=1)
                sh = np.sum(sm_h_m[ti] <= qh, axis=1)
                mc_en_sz.append(float(np.mean(se)))
                mc_hy_sz.append(float(np.mean(sh)))
                mc_diff.append(float(np.mean(sh - se)))
                mc_en_cov.append(float(np.mean(ts_e[ti] <= qe)))
                mc_hy_cov.append(float(np.mean(ts_h[ti] <= qh)))

            # Protocol 2: 10-fold out-of-fold paired conformal sets on ALL 994 items (same folds!)
            ps_en, q_en_oof = out_of_fold_cp_sets(sm_e, yt, no, alpha=0.10, n_folds=10, seed=2026)
            ps_hy, q_hy_oof = out_of_fold_cp_sets(sm_h, yt, no, alpha=0.10, n_folds=10, seed=2026)
            sz_en = np.sum(ps_en, axis=1).astype(np.int64)
            sz_hy = np.sum(ps_hy, axis=1).astype(np.int64)
            delta = (sz_hy - sz_en).astype(np.int64)

            # Single-pass OOF too
            ps_en_s, _ = out_of_fold_cp_sets(sm_e_s, yt, no, alpha=0.10, n_folds=10, seed=2026)
            ps_hy_s, _ = out_of_fold_cp_sets(sm_h_s, yt, no, alpha=0.10, n_folds=10, seed=2026)
            sz_en_s = np.sum(ps_en_s, axis=1).astype(np.int64)
            sz_hy_s = np.sum(ps_hy_s, axis=1).astype(np.int64)
            delta_s = (sz_hy_s - sz_en_s).astype(np.int64)

            # Paired significance tests (t-test, Wilcoxon signed-rank, 5,000-rep bootstrap CI)
            t_stat, t_pval = stats.ttest_rel(sz_hy, sz_en)
            if np.any(delta != 0):
                w_stat, w_pval = stats.wilcoxon(sz_hy, sz_en, zero_method="wilcox")
            else:
                w_stat, w_pval = 0.0, 1.0
            rng_boot = np.random.default_rng(900 + b)
            boot_idx = rng_boot.integers(0, n_p, size=(5000, n_p))
            boot_means = np.mean(delta[boot_idx], axis=1)
            ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

            # Set geometry: Jaccard, containment, disjointness, joint coverage
            inter = np.sum(ps_en & ps_hy, axis=1)
            union = np.sum(ps_en | ps_hy, axis=1)
            jaccard = np.divide(inter, union, out=np.ones_like(inter, dtype=np.float64), where=union > 0)
            en_sub_hy = np.all((~ps_en) | ps_hy, axis=1)
            hy_sub_en = np.all((~ps_hy) | ps_en, axis=1)
            exact_eq = np.all(ps_en == ps_hy, axis=1)
            disjoint = inter == 0
            cov_en = ps_en[np.arange(n_p), yt]
            cov_hy = ps_hy[np.arange(n_p), yt]
            joint_cov = cov_en & cov_hy
            either_cov = cov_en | cov_hy

            # Paired thinking token overhead at budget b
            tok_en = np.mean(d_en["by_budget"][b]["eff_tokens"][en_pair_idx], axis=1)
            tok_hy = np.mean(d_hy["by_budget"][b]["eff_tokens"], axis=1)
            tok_diff = tok_hy - tok_en

            if b == 4096:
                plot_cache[f"paired_delta_{mk}_b4096"] = delta
                plot_cache[f"paired_szen_{mk}_b4096"] = sz_en
                plot_cache[f"paired_szhy_{mk}_b4096"] = sz_hy
                plot_cache[f"paired_tokdiff_{mk}_b4096"] = tok_diff
                plot_cache[f"paired_jaccard_{mk}_b4096"] = jaccard

            exp5_paired["by_model_budget"][mk][str(b)] = {
                "acc_en_marg": acc_en,
                "acc_hy_marg": acc_hy,
                "acc_gap_en_minus_hy": float(acc_en - acc_hy),
                "acc_en_single": acc_en_s,
                "acc_hy_single": acc_hy_s,
                "mc_1000": {
                    "en_cov": float(np.mean(mc_en_cov)),
                    "hy_cov": float(np.mean(mc_hy_cov)),
                    "en_size": float(np.mean(mc_en_sz)),
                    "hy_size": float(np.mean(mc_hy_sz)),
                    "tax_mean": float(np.mean(mc_diff)),
                    "tax_std": float(np.std(mc_diff, ddof=1)),
                    "tax_pct": float(100.0 * np.mean(mc_diff) / np.mean(mc_en_sz)),
                },
                "oof_10fold": {
                    "en_cov": float(np.mean(cov_en)),
                    "hy_cov": float(np.mean(cov_hy)),
                    "en_size": float(np.mean(sz_en)),
                    "hy_size": float(np.mean(sz_hy)),
                    "tax_mean": float(np.mean(delta)),
                    "tax_median": float(np.median(delta)),
                    "tax_ci95": [ci_lo, ci_hi],
                    "tax_pct": float(100.0 * np.mean(delta) / np.mean(sz_en)),
                    "paired_t_stat": float(t_stat),
                    "paired_t_pval": float(t_pval),
                    "wilcoxon_stat": float(w_stat),
                    "wilcoxon_pval": float(w_pval),
                    "frac_hy_wider": float(np.mean(delta > 0)),
                    "frac_equal_size": float(np.mean(delta == 0)),
                    "frac_hy_tighter": float(np.mean(delta < 0)),
                    "single_en_size": float(np.mean(sz_en_s)),
                    "single_hy_size": float(np.mean(sz_hy_s)),
                    "single_tax_mean": float(np.mean(delta_s)),
                    "geometry": {
                        "mean_jaccard": float(np.mean(jaccard)),
                        "frac_en_subset_hy": float(np.mean(en_sub_hy)),
                        "frac_hy_subset_en": float(np.mean(hy_sub_en)),
                        "frac_exact_set_equal": float(np.mean(exact_eq)),
                        "frac_disjoint": float(np.mean(disjoint)),
                        "joint_coverage": float(np.mean(joint_cov)),
                        "either_coverage": float(np.mean(either_cov)),
                    },
                    "token_overhead": {
                        "mean_en_tokens": float(np.mean(tok_en)),
                        "mean_hy_tokens": float(np.mean(tok_hy)),
                        "mean_hy_minus_en": float(np.mean(tok_diff)),
                        "pct_increase": float(100.0 * np.mean(tok_diff) / np.mean(tok_en)) if np.mean(tok_en) > 0 else 0.0,
                        "spearman_tokdiff_vs_delta": (
                            {
                                "rho": float(stats.spearmanr(tok_diff, delta).statistic),
                                "pval": float(stats.spearmanr(tok_diff, delta).pvalue),
                            }
                            if b > 0 else {"rho": 0.0, "pval": 1.0}
                        ),
                    },
                },
            }

        # Clean-992 sensitivity check at B=0 and B=4096
        exp5_paired["clean992_sensitivity"][mk] = {}
        for b in (0, 4096):
            sc_e = compute_scores_for_budget(d_en, b)
            sc_h = compute_scores_for_budget(d_hy, b)
            sm_e = sc_e["s_marg_nll"][en_pair_idx][clean992_mask]
            sm_h = sc_h["s_marg_nll"][clean992_mask]
            yt992 = d_hy["y_true"][clean992_mask]
            no992 = d_hy["num_options"][clean992_mask]
            ps_e992, _ = out_of_fold_cp_sets(sm_e, yt992, no992, alpha=0.10, n_folds=10, seed=2026)
            ps_h992, _ = out_of_fold_cp_sets(sm_h, yt992, no992, alpha=0.10, n_folds=10, seed=2026)
            s_e992 = np.sum(ps_e992, axis=1)
            s_h992 = np.sum(ps_h992, axis=1)
            d992 = s_h992 - s_e992
            exp5_paired["clean992_sensitivity"][mk][str(b)] = {
                "n": 992,
                "en_size": float(np.mean(s_e992)),
                "hy_size": float(np.mean(s_h992)),
                "tax_mean": float(np.mean(d992)),
                "en_cov": float(np.mean(ps_e992[np.arange(992), yt992])),
                "hy_cov": float(np.mean(ps_h992[np.arange(992), yt992])),
            }

        # Per-discipline paired Armenian Uncertainty Tax for 9B and 27B (B=4096 & B=0)
        if mk in ("9B", "27B"):
            exp5_paired["by_discipline_9b_27b"][mk] = {}
            for b in (0, 4096):
                sc_e = compute_scores_for_budget(d_en, b)
                sc_h = compute_scores_for_budget(d_hy, b)
                sm_e = sc_e["s_marg_nll"][en_pair_idx]
                sm_h = sc_h["s_marg_nll"]
                yt = d_hy["y_true"]
                no = d_hy["num_options"]
                disc = d_hy["discipline"]
                ps_e, _ = out_of_fold_cp_sets(sm_e, yt, no, alpha=0.10, n_folds=10, seed=2026)
                ps_h, _ = out_of_fold_cp_sets(sm_h, yt, no, alpha=0.10, n_folds=10, seed=2026)
                sz_e = np.sum(ps_e, axis=1)
                sz_h = np.sum(ps_h, axis=1)
                delta = sz_h - sz_e
                acc_e_vec = np.argmax(sc_e["probs_marg"][en_pair_idx], axis=1) == yt
                acc_h_vec = np.argmax(sc_h["probs_marg"], axis=1) == yt
                tok_e = np.mean(d_en["by_budget"][b]["eff_tokens"][en_pair_idx], axis=1)
                tok_h = np.mean(d_hy["by_budget"][b]["eff_tokens"], axis=1)

                disc_res = {}
                for g in sorted(set(str(x) for x in disc)):
                    gm = np.array([str(x) == g for x in disc])
                    ng = int(np.sum(gm))
                    dg = delta[gm]
                    rng_dg = np.random.default_rng(1000 + ng)
                    bidx = rng_dg.integers(0, ng, size=(2000, ng))
                    bmeans = np.mean(dg[bidx], axis=1)
                    disc_res[g] = {
                        "n": ng,
                        "low_n_flag": bool(ng < 40),
                        "en_size": float(np.mean(sz_e[gm])),
                        "hy_size": float(np.mean(sz_h[gm])),
                        "tax_mean": float(np.mean(dg)),
                        "tax_ci95": [float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))],
                        "acc_en": float(np.mean(acc_e_vec[gm])),
                        "acc_hy": float(np.mean(acc_h_vec[gm])),
                        "acc_gap": float(np.mean(acc_e_vec[gm]) - np.mean(acc_h_vec[gm])),
                        "mean_tok_diff": float(np.mean(tok_h[gm] - tok_e[gm])),
                    }
                exp5_paired["by_discipline_9b_27b"][mk][str(b)] = disc_res

    results["exp5_paired_en_hy"] = exp5_paired

    # ------------------------------------------------------------------
    # 6. EXTRA DEEP-DIVE DISCOVERIES (A, B, C)
    # ------------------------------------------------------------------
    print("[7/7] Extra discoveries (A: U-Turn mechanism, B: English-Pivot tax, C: Selective singletons)...")
    discoveries: dict[str, Any] = {}

    # Discovery A: Mechanistic decomposition of Single-Pass U-Turn (Qwen3.5-9B EN)
    disc_a: dict[str, Any] = {}
    for mk in ("4B", "9B", "27B"):
        d = datasets[mk]["en"]
        yt = d["y_true"]
        no = d["num_options"]
        disc_a[mk] = {}
        for b in BUDGETS:
            sc = compute_scores_for_budget(d, b)
            s_nll = sc["s_single_nll"][np.arange(len(yt)), yt]
            m_nll = sc["s_marg_nll"][np.arange(len(yt)), yt]
            pred_s = np.argmax(sc["probs_single"], axis=1)
            pred_m = np.argmax(sc["probs_marg"], axis=1)
            err_s = pred_s != yt
            err_m = pred_m != yt
            q90_s = split_cp_quantile(s_nll, 0.10)
            q90_m = split_cp_quantile(m_nll, 0.10)
            if mk == "9B" and b in (0, 1024, 2048, 4096):
                plot_cache[f"disca_9b_snll_err_b{b}"] = s_nll[err_s]
                plot_cache[f"disca_9b_mnll_err_b{b}"] = m_nll[err_m]
                plot_cache[f"disca_9b_snll_all_b{b}"] = s_nll
                plot_cache[f"disca_9b_mnll_all_b{b}"] = m_nll
            disc_a[mk][str(b)] = {
                "q90_single_nll": float(q90_s),
                "q90_marg_nll": float(q90_m),
                "implied_p_thresh_single": float(np.exp(-q90_s)),
                "implied_p_thresh_marg": float(np.exp(-q90_m)),
                "median_nll_on_errors_single": float(np.median(s_nll[err_s])) if np.any(err_s) else 0.0,
                "p75_nll_on_errors_single": float(np.percentile(s_nll[err_s], 75)) if np.any(err_s) else 0.0,
                "median_nll_on_errors_marg": float(np.median(m_nll[err_m])) if np.any(err_m) else 0.0,
                "p75_nll_on_errors_marg": float(np.percentile(m_nll[err_m], 75)) if np.any(err_m) else 0.0,
                "err_rate_single": float(np.mean(err_s)),
                "err_rate_marg": float(np.mean(err_m)),
            }
    discoveries["A_uturn_mechanism"] = disc_a

    # Discovery B: English-Pivot Translation Tax on HY prompts
    disc_b: dict[str, Any] = {}
    for m in MODELS:
        mk = m["key"]
        d_hy = datasets[mk]["hy"]
        d_en = datasets[mk]["en"]
        en_qid_to_idx = {int(q): i for i, q in enumerate(d_en["question_ids"])}
        en_pair_idx = np.array([en_qid_to_idx[int(q)] for q in d_hy["question_ids"]], dtype=np.int64)

        sc_hy = compute_scores_for_budget(d_hy, 4096)
        lp_hy = d_hy["by_budget"][4096]["logprobs"]
        valid_hy = np.arange(10)[None, None, :] < d_hy["num_options"][:, None, None]
        rollout_preds = np.argmax(np.where(valid_hy, lp_hy, -np.inf), axis=-1)
        rollout_correct = rollout_preds == d_hy["y_true"][:, None]
        tl = d_hy["rollout_lang"]

        by_tl = {}
        for lbl in ("en", "mixed", "hy"):
            m_lbl = tl == lbl
            if np.any(m_lbl):
                by_tl[lbl] = {
                    "rollout_frac": float(np.mean(m_lbl)),
                    "rollout_count": int(np.sum(m_lbl)),
                    "rollout_acc": float(np.mean(rollout_correct[m_lbl])),
                    "mean_think_tokens": float(np.mean(d_hy["rollout_think_tok"][m_lbl])),
                    "hit_cap_4096_rate": float(np.mean(d_hy["rollout_hit_4096"][m_lbl])),
                }

        tok_en_4096 = np.mean(d_en["rollout_think_tok"][en_pair_idx], axis=1)
        tok_hy_4096 = np.mean(d_hy["rollout_think_tok"], axis=1)
        # Item-level dominant trace language
        en_frac_item = np.mean(tl == "en", axis=1)
        disc_b[mk] = {
            "by_trace_lang": by_tl,
            "paired_mean_tok_en": float(np.mean(tok_en_4096)),
            "paired_mean_tok_hy": float(np.mean(tok_hy_4096)),
            "paired_tok_overhead": float(np.mean(tok_hy_4096 - tok_en_4096)),
            "paired_tok_overhead_pct": float(100.0 * np.mean(tok_hy_4096 - tok_en_4096) / np.mean(tok_en_4096)),
            "paired_hit4096_en": float(np.mean(d_en["rollout_hit_4096"][en_pair_idx])),
            "paired_hit4096_hy": float(np.mean(d_hy["rollout_hit_4096"])),
            "frac_items_all_en_traces": float(np.mean(en_frac_item == 1.0)),
            "frac_items_any_hy_or_mixed": float(np.mean(en_frac_item < 1.0)),
        }
    discoveries["B_english_pivot_tax"] = disc_b

    # Discovery C: Selective Abstention Utility (Singleton Precision & Coverage at alpha=0.10, B=4096)
    disc_c: dict[str, Any] = {}
    for m in MODELS:
        mk = m["key"]
        disc_c[mk] = {}
        for lang in ("en", "hy"):
            d = datasets[mk][lang]
            sc = compute_scores_for_budget(d, 4096)
            yt = d["y_true"]
            no = d["num_options"]
            ps_m, _ = out_of_fold_cp_sets(sc["s_marg_nll"], yt, no, alpha=0.10, n_folds=10, seed=2026)
            ps_s, _ = out_of_fold_cp_sets(sc["s_single_nll"], yt, no, alpha=0.10, n_folds=10, seed=2026)
            sz_m = np.sum(ps_m, axis=1)
            sz_s = np.sum(ps_s, axis=1)
            cov_m = ps_m[np.arange(len(yt)), yt]
            cov_s = ps_s[np.arange(len(yt)), yt]
            s1_m = sz_m == 1
            s1_s = sz_s == 1
            s2_m = (sz_m >= 1) & (sz_m <= 2)
            disc_c[mk][lang] = {
                "marg_singleton_rate": float(np.mean(s1_m)),
                "marg_singleton_acc": float(np.mean(cov_m[s1_m])) if np.any(s1_m) else float("nan"),
                "marg_nonsingleton_acc": float(np.mean(np.argmax(sc["probs_marg"][~s1_m], axis=1) == yt[~s1_m])) if np.any(~s1_m) else float("nan"),
                "marg_le2_rate": float(np.mean(s2_m)),
                "marg_le2_cov": float(np.mean(cov_m[s2_m])) if np.any(s2_m) else float("nan"),
                "single_singleton_rate": float(np.mean(s1_s)),
                "single_singleton_acc": float(np.mean(cov_s[s1_s])) if np.any(s1_s) else float("nan"),
            }
    discoveries["C_selective_abstention"] = disc_c
    results["discoveries"] = discoveries
    print("[8/8] Quantile Contagion decomposition & 2-Group Mondrian cure...")
    results["quantile_contagion"] = compute_quantile_contagion(datasets, errata_set)

    # Save outputs
    out_json = REPORT_DIR / "analysis_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    np.savez_compressed(REPORT_DIR / "plot_cache.npz", **plot_cache)

    elapsed = time.time() - t0
    print(f"\nDONE in {elapsed:.1f}s!")
    print(f"Saved JSON:  {out_json}")
    print(f"Saved cache: {REPORT_DIR / 'plot_cache.npz'}")

    # Print key headline summary for immediate audit
    print("\n=== HEADLINE PAIRED EN <-> HY ARMENIAN UNCERTAINTY TAX (paired994, alpha=0.10, 10-fold OOF) ===")
    for mk in ("0.8B", "4B", "9B", "27B"):
        for b in (0, 1024, 4096):
            r = exp5_paired["by_model_budget"][mk][str(b)]
            oof = r["oof_10fold"]
            print(
                f"  {mk:>4} B={b:<4} | Acc EN={r['acc_en_marg']*100:5.1f}% HY={r['acc_hy_marg']*100:5.1f}% "
                f"| |C_EN|={oof['en_size']:.2f} |C_HY|={oof['hy_size']:.2f} "
                f"| Tax={oof['tax_mean']:+.2f} (95% CI [{oof['tax_ci95'][0]:+.2f},{oof['tax_ci95'][1]:+.2f}], p={oof['wilcoxon_pval']:.1e}) "
                f"| Jacc={oof['geometry']['mean_jaccard']:.2f} | EN<=HY={oof['geometry']['frac_en_subset_hy']*100:4.1f}%"
            )


if __name__ == "__main__":
    main()
