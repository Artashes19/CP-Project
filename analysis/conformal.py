"""Conformal prediction score functions, split CP, Mondrian CP, and diagnostics.

Implements the four nonconformity score functions from Section 2 of the Experimental Plan:
  1. Single-Pass Post-CoT LAC: s(x, y) = 1 - p_hat(y | x)
  2. Adaptive Prediction Sets (APS): cumulative sorted probability mass up to y
     (supports both deterministic APS and randomized U-tie-broken APS)
  3. Hard M-Rollout Self-Consistency Voting: s_vote(x, y) = 1 - p_vote(y | x)
  4. 1 - Marginalized Softmax (Proposed): s_marg(x, y) = 1 - (1/M) sum_m p_hat(y | x, Z^(m))
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def softmax_over_valid(logprobs: np.ndarray, num_options: np.ndarray) -> np.ndarray:
    """Compute stable softmax over valid options [0, num_options[i]) and zero out padding.

    Args:
        logprobs: shape (..., K_max) float array of option log-probabilities/logits.
        num_options: shape (N,) int array of valid option counts per item.
    Returns:
        probs: same shape as logprobs, summing to 1.0 across valid options per item.
    """
    lp = np.asarray(logprobs, dtype=np.float64)
    k_max = lp.shape[-1]
    n_opts = np.asarray(num_options, dtype=np.int64)
    # Broadcast mask across middle axes (e.g. rollouts)
    extra_dims = lp.ndim - 2
    mask_shape = (len(n_opts),) + (1,) * extra_dims + (k_max,)
    valid_mask = np.arange(k_max)[None, ...] < n_opts.reshape((-1,) + (1,) * extra_dims + (1,))
    valid_mask = valid_mask.reshape(mask_shape)

    masked = np.where(valid_mask, lp, -np.inf)
    max_lp = np.max(masked, axis=-1, keepdims=True)
    shifted = np.where(valid_mask, masked - max_lp, -np.inf)
    exp_v = np.where(valid_mask, np.exp(shifted), 0.0)
    denom = np.sum(exp_v, axis=-1, keepdims=True)
    probs = np.divide(exp_v, denom, out=np.zeros_like(exp_v), where=denom > 0)
    return probs


def log_softmax_over_valid(logprobs: np.ndarray, num_options: np.ndarray) -> np.ndarray:
    """Compute exact normalized log-probabilities over valid options [0, num_options[i]).

    Preserves exact rank order with zero float64 underflow even at p = 1e-300.
    Invalid padded options receive -inf.
    """
    lp = np.asarray(logprobs, dtype=np.float64)
    k_max = lp.shape[-1]
    n_opts = np.asarray(num_options, dtype=np.int64)
    extra_dims = lp.ndim - 2
    mask_shape = (len(n_opts),) + (1,) * extra_dims + (k_max,)
    valid_mask = np.arange(k_max)[None, ...] < n_opts.reshape((-1,) + (1,) * extra_dims + (1,))
    valid_mask = valid_mask.reshape(mask_shape)

    masked = np.where(valid_mask, lp, -np.inf)
    max_lp = np.max(masked, axis=-1, keepdims=True)
    shifted = np.where(valid_mask, masked - max_lp, -np.inf)
    lse = max_lp + np.log(np.sum(np.where(valid_mask, np.exp(shifted), 0.0), axis=-1, keepdims=True))
    return np.where(valid_mask, masked - lse, -np.inf)


def scores_lac_nll(logprobs: np.ndarray, num_options: np.ndarray) -> np.ndarray:
    """Underflow-safe LAC score: -log p(y | x) (monotonically equivalent to 1 - p(y | x))."""
    log_p = log_softmax_over_valid(logprobs, num_options)
    return np.where(np.isfinite(log_p), -log_p, np.inf)


def scores_marginalized_nll(rollout_logprobs: np.ndarray, num_options: np.ndarray) -> np.ndarray:
    """Underflow-safe marginalized softmax score: -logsumexp_m(log p(y | x, Z^(m))) + log(M)."""
    log_p = log_softmax_over_valid(rollout_logprobs, num_options)  # (N, M, K)
    m = log_p.shape[1]
    k_max = log_p.shape[-1]
    valid = np.arange(k_max)[None, :] < np.asarray(num_options, dtype=np.int64)[:, None]
    mx = np.max(log_p, axis=1)  # (N, K)
    mx_safe = np.where(valid, mx, 0.0)
    diff = np.where(valid[:, None, :], log_p - mx_safe[:, None, :], -np.inf)
    sum_exp = np.sum(np.where(valid[:, None, :], np.exp(diff), 0.0), axis=1)
    with np.errstate(divide="ignore"):
        log_sum_exp = np.where(valid, mx_safe + np.log(sum_exp) - np.log(float(m)), -np.inf)
    return np.where(valid, -log_sum_exp, np.inf)


def scores_lac(probs: np.ndarray) -> np.ndarray:
    """LAC nonconformity score matrix s(x, y) = 1 - p(y | x), shape (N, K)."""
    return 1.0 - np.asarray(probs, dtype=np.float64)


def scores_aps(
    probs: np.ndarray,
    num_options: np.ndarray,
    randomized: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Adaptive Prediction Sets (APS) nonconformity score matrix, shape (N, K).

    For each item i, sort valid probabilities descending: p_(1) >= p_(2) >= ... >= p_(K_i).
    Non-randomized APS score for label y at rank r: sum_{j=1}^r p_(j).
    Randomized APS score: sum_{j=1}^{r-1} p_(j) + U_i * p_(r), U_i ~ Uniform(0, 1).
    Invalid padded options (> num_options[i]) receive score +inf so they are never included.
    """
    p = np.asarray(probs, dtype=np.float64)
    n, k_max = p.shape
    out = np.full((n, k_max), np.inf, dtype=np.float64)
    if randomized:
        if rng is None:
            rng = np.random.default_rng(0)
        u = rng.random(n)
    else:
        u = np.ones(n, dtype=np.float64)

    for i in range(n):
        k = int(num_options[i])
        pi = p[i, :k]
        # Deterministic tie-breaking by descending probability
        order = np.argsort(-pi, kind="mergesort")
        sorted_p = pi[order]
        csum = np.cumsum(sorted_p)
        prev = np.concatenate(([0.0], csum[:-1]))
        s_ordered = prev + u[i] * sorted_p
        out[i, order] = s_ordered
    return out


def probs_hard_voting(rollout_probs: np.ndarray, num_options: np.ndarray) -> np.ndarray:
    """Empirical argmax vote frequencies across M rollouts.

    Args:
        rollout_probs: shape (N, M, K)
    Returns:
        vote_probs: shape (N, K) taking values in {0, 1/M, ..., 1}
    """
    rp = np.asarray(rollout_probs, dtype=np.float64)
    n, m, k_max = rp.shape
    votes = np.zeros((n, k_max), dtype=np.float64)
    for i in range(n):
        k = int(num_options[i])
        preds = np.argmax(rp[i, :, :k], axis=-1)
        counts = np.bincount(preds, minlength=k)
        votes[i, :k] = counts / float(m)
    return votes


def probs_marginalized_softmax(rollout_probs: np.ndarray) -> np.ndarray:
    """Marginalized continuous softmax across M rollouts: (1/M) sum_m p(y | x, Z^(m))."""
    rp = np.asarray(rollout_probs, dtype=np.float64)
    return np.mean(rp, axis=1)


def split_cp_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample Split Conformal quantile: ceil((n+1)*(1-alpha))/n order statistic."""
    s = np.asarray(cal_scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        raise ValueError("Calibration set must be non-empty.")
    k_idx = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k_idx > n:
        return float(np.inf)
    if k_idx <= 0:
        return float(-np.inf)
    sorted_s = np.sort(s)
    return float(sorted_s[k_idx - 1])


def predict_sets(score_matrix: np.ndarray, q_hat: float, num_options: np.ndarray) -> np.ndarray:
    """Return boolean inclusion matrix C(X_i) of shape (N, K), masking invalid options."""
    sm = np.asarray(score_matrix, dtype=np.float64)
    k_max = sm.shape[1]
    valid = np.arange(k_max)[None, :] < np.asarray(num_options)[:, None]
    return valid & (sm <= q_hat)


def evaluate_prediction_sets(
    pred_sets: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, float]:
    """Compute empirical coverage, mean set size, singleton/empty rates."""
    n = len(y_true)
    covered = pred_sets[np.arange(n), y_true]
    sizes = np.sum(pred_sets, axis=1)
    return {
        "coverage": float(np.mean(covered)),
        "mean_set_size": float(np.mean(sizes)),
        "median_set_size": float(np.median(sizes)),
        "empty_rate": float(np.mean(sizes == 0)),
        "singleton_rate": float(np.mean(sizes == 1)),
    }


def evaluate_naive_thresholding(
    probs: np.ndarray,
    y_true: np.ndarray,
    num_options: np.ndarray,
    alpha: float,
    mode: str = "aps",
) -> dict[str, float]:
    """Naive probability thresholding at nominal target 1 - alpha (no conformal calibration).

    mode='aps': include top classes until cumulative probability >= 1 - alpha
                (equivalent to APS score matrix thresholded at q = 1 - alpha with standard tie rule,
                 or smallest prefix whose cumulative prob >= 1 - alpha).
    mode='lac': include y iff p(y | x) >= alpha (i.e. 1 - p(y | x) <= 1 - alpha).
    """
    p = np.asarray(probs, dtype=np.float64)
    n, k_max = p.shape
    target = 1.0 - alpha
    pred_sets = np.zeros((n, k_max), dtype=bool)
    if mode == "lac":
        valid = np.arange(k_max)[None, :] < np.asarray(num_options)[:, None]
        pred_sets = valid & (p >= alpha)
    elif mode == "aps":
        for i in range(n):
            k = int(num_options[i])
            order = np.argsort(-p[i, :k], kind="mergesort")
            csum = np.cumsum(p[i, order])
            # Include smallest prefix reaching >= target
            idx = int(np.searchsorted(csum, target, side="left"))
            idx = min(idx, k - 1)
            pred_sets[i, order[: idx + 1]] = True
    else:
        raise ValueError(f"Unknown naive mode: {mode}")
    return evaluate_prediction_sets(pred_sets, y_true)


def monte_carlo_split_cp(
    score_matrix: np.ndarray,
    y_true: np.ndarray,
    num_options: np.ndarray,
    alpha: float,
    n_cal: int,
    n_splits: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run n_splits random cal/test splits and collect exact coverage & efficiency distributions."""
    rng = np.random.default_rng(seed)
    n_total = len(y_true)
    if not (1 <= n_cal < n_total):
        raise ValueError(f"n_cal={n_cal} must satisfy 1 <= n_cal < n_total={n_total}")

    true_scores = score_matrix[np.arange(n_total), y_true]
    covs = np.empty(n_splits, dtype=np.float64)
    sizes = np.empty(n_splits, dtype=np.float64)
    empties = np.empty(n_splits, dtype=np.float64)
    q_hats = np.empty(n_splits, dtype=np.float64)

    for s in range(n_splits):
        perm = rng.permutation(n_total)
        cal_idx = perm[:n_cal]
        test_idx = perm[n_cal:]
        q_hat = split_cp_quantile(true_scores[cal_idx], alpha)
        pset = predict_sets(score_matrix[test_idx], q_hat, num_options[test_idx])
        m = evaluate_prediction_sets(pset, y_true[test_idx])
        covs[s] = m["coverage"]
        sizes[s] = m["mean_set_size"]
        empties[s] = m["empty_rate"]
        q_hats[s] = q_hat

    # Theoretical Theorem 1 bounds & Beta parameters
    l = int(np.floor((n_cal + 1) * alpha))
    beta_a = n_cal + 1 - l
    beta_b = l
    upper_bound = 1.0 - alpha + 1.0 / (n_cal + 1)
    # Tie diagnostics on true scores
    unique_vals, counts = np.unique(np.round(true_scores, 12), return_counts=True)
    max_tie_frac = float(np.max(counts) / n_total)
    unique_frac = float(len(unique_vals) / n_total)

    return {
        "n_total": n_total,
        "n_cal": n_cal,
        "n_test": n_total - n_cal,
        "alpha": alpha,
        "target_coverage": 1.0 - alpha,
        "theorem1_upper_bound": float(upper_bound),
        "beta_params": {"a": beta_a, "b": beta_b, "mean": beta_a / (beta_a + beta_b)},
        "mean_coverage": float(np.mean(covs)),
        "std_coverage": float(np.std(covs, ddof=1)),
        "mean_set_size": float(np.mean(sizes)),
        "std_set_size": float(np.std(sizes, ddof=1)),
        "mean_empty_rate": float(np.mean(empties)),
        "mean_q_hat": float(np.mean(q_hats[np.isfinite(q_hats)])) if np.any(np.isfinite(q_hats)) else float("inf"),
        "exceeds_upper_bound": bool(np.mean(covs) > upper_bound),
        "score_tie_diagnostics": {
            "num_unique_true_scores": int(len(unique_vals)),
            "unique_fraction": unique_frac,
            "max_tie_fraction": max_tie_frac,
            "at_zero_fraction": float(np.mean(true_scores <= 1e-12)),
            "at_one_fraction": float(np.mean(true_scores >= 1.0 - 1e-12)),
        },
        "coverages": covs,
        "set_sizes": sizes,
    }


def mondrian_split_cp(
    score_matrix: np.ndarray,
    y_true: np.ndarray,
    num_options: np.ndarray,
    groups: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    """Compare global Split CP vs Mondrian CP per subgroup on a given cal/test split."""
    true_scores = score_matrix[np.arange(len(y_true)), y_true]
    q_global = split_cp_quantile(true_scores[cal_idx], alpha)
    pset_global = predict_sets(score_matrix[test_idx], q_global, num_options[test_idx])

    pset_mondrian = np.zeros_like(pset_global)
    q_by_group: dict[str, float] = {}
    unique_groups = sorted(set(str(g) for g in groups))

    cal_groups = np.asarray([str(g) for g in groups[cal_idx]])
    test_groups = np.asarray([str(g) for g in groups[test_idx]])

    per_group: dict[str, Any] = {}
    for g in unique_groups:
        g_cal = cal_idx[cal_groups == g]
        g_test_mask = test_groups == g
        g_test = test_idx[g_test_mask]
        if len(g_test) == 0:
            continue
        qg = split_cp_quantile(true_scores[g_cal], alpha) if len(g_cal) > 0 else q_global
        q_by_group[g] = qg
        pset_g_m = predict_sets(score_matrix[g_test], qg, num_options[g_test])
        pset_mondrian[g_test_mask] = pset_g_m

        m_glob = evaluate_prediction_sets(pset_global[g_test_mask], y_true[g_test])
        m_mond = evaluate_prediction_sets(pset_g_m, y_true[g_test])
        per_group[g] = {
            "n_cal": int(len(g_cal)),
            "n_test": int(len(g_test)),
            "q_group": qg,
            "global": m_glob,
            "mondrian": m_mond,
        }

    return {
        "q_global": q_global,
        "overall_global": evaluate_prediction_sets(pset_global, y_true[test_idx]),
        "overall_mondrian": evaluate_prediction_sets(pset_mondrian, y_true[test_idx]),
        "per_group": per_group,
    }


def theoretical_beta_pdf(x: np.ndarray, n_cal: int, alpha: float) -> np.ndarray:
    """Exact marginal coverage density Beta(n+1-l, l) for continuous exchangeable scores."""
    l = int(np.floor((n_cal + 1) * alpha))
    a = n_cal + 1 - l
    b = max(l, 1)
    return stats.beta.pdf(x, a, b)
