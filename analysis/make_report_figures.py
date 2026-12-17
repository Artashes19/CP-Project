"""Generate 7 publication-grade figures (vector PDF + 220-DPI PNG) from analysis_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = Path(__file__).resolve().parent
FIG_DIR = REPO_ROOT / "writing" / "full_experimental_report" / "figures"

# Colorblind-safe Okabe-Ito / publication palette
PALETTE = {
    "0.8B": "#7F7F7F",  # neutral slate
    "4B": "#E69F00",    # warm amber
    "9B": "#0072B2",    # deep steel blue (primary)
    "27B": "#009E73",   # teal green
    "red": "#D55E00",   # vermilion
    "purple": "#CC79A7",
    "navy": "#1B365D",
    "light_blue": "#56B4E9",
}


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "legend.fontsize": 7.8,
        "figure.titlesize": 11.4,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.axisbelow": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def make_fig1(res: dict, cache: np.lib.npyio.NpzFile) -> None:
    """Exp 1: Finite-sample Beta & Beta-Binomial coverage distributions + Naive collapse."""
    fig = plt.figure(figsize=(11.6, 4.9))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 0.14, 1.50], hspace=0.48, wspace=0.32)

    ncals = [50, 200, 1000, 3000]
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for nc, (r, c) in zip(ncals, positions):
        ax = fig.add_subplot(gs[r, c])
        covs = cache[f"exp1_cov_marg_ncal{nc}"]
        info = res["exp1"]["ncal_sweep_qwen35_9b_en_b4096_alpha10"][str(nc)]
        a_b = info["marg_nll"]["beta_params"]["a"]
        b_b = info["marg_nll"]["beta_params"]["b"]
        n_test = info["marg_nll"]["n_test"]
        ub = info["marg_nll"]["theorem1_upper_bound"]
        mean_c = info["marg_nll"]["mean_coverage"]

        lo = max(0.70, float(np.percentile(covs, 0.2)) - 0.015)
        hi = min(1.00, float(np.percentile(covs, 99.8)) + 0.015)
        bins = np.linspace(lo, hi, 26)
        ax.hist(covs * 100, bins=bins * 100, density=True, color=PALETTE["light_blue"],
                alpha=0.55, edgecolor=PALETTE["navy"], linewidth=0.45, label="Empirical (1k splits)")

        # Exact conditional Beta(a, b) density (n_test -> inf)
        xs = np.linspace(lo, hi, 300)
        pdf_beta = stats.beta.pdf(xs, a_b, b_b) / 100.0
        ax.plot(xs * 100, pdf_beta, color=PALETTE["navy"], lw=1.6, label=rf"$\mathrm{{Beta}}({a_b},{b_b})$")

        # Finite-test Beta-Binomial envelope (exact marginal density over n_test items)
        ks = np.arange(max(0, int(np.floor(lo * n_test))), min(n_test, int(np.ceil(hi * n_test))) + 1)
        pmf_bb = stats.betabinom.pmf(ks, n_test, a_b, b_b)
        density_bb = pmf_bb * (n_test / 100.0)
        ax.plot((ks / n_test) * 100, density_bb, color=PALETTE["red"], ls="-", lw=1.2, alpha=0.85,
                label="Finite-test BetaBinom")

        ax.axvline(90.0, color="#333333", ls="--", lw=1.0, label=r"$1-\alpha=90\%$")
        ax.axvline(ub * 100, color=PALETTE["27B"], ls=":", lw=1.2, label=f"Thm 1 UB")
        ax.set_title(rf"$n_{{\mathrm{{cal}}}}={nc}$ ($n_{{\mathrm{{test}}}}={n_test}$, mean {mean_c*100:.2f}%)", fontsize=8.8)
        if r == 1:
            ax.set_xlabel("Empirical Test Coverage (%)")
        if c == 0:
            ax.set_ylabel("Density")
        if nc == 50:
            ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.92)

    # Right panel: Naive thresholding collapse + >0.99 overconfidence on errors
    ax_r = fig.add_subplot(gs[:, 3])
    models = ["0.8B", "4B", "9B", "27B"]
    x = np.arange(len(models))
    w = 0.25

    cov_b0 = [res["exp1"]["naive_collapse"][m]["en"]["0"]["naive_aps_single"]["coverage"] * 100 for m in models]
    cov_b4k = [res["exp1"]["naive_collapse"][m]["en"]["4096"]["naive_aps_single"]["coverage"] * 100 for m in models]
    cov_cp = [res["exp3"][m]["en"]["4096"]["by_alpha"]["0.10"]["marg_nll"]["mean_coverage"] * 100 for m in models]
    wrong99_b0 = [res["exp1"]["naive_collapse"][m]["en"]["0"]["single_wrong_gt99"] * 100 for m in models]
    wrong99_b4k = [res["exp1"]["naive_collapse"][m]["en"]["4096"]["single_wrong_gt99"] * 100 for m in models]

    b1 = ax_r.bar(x - w, cov_b0, w, color="#9DB2CE", edgecolor="#334E68", lw=0.6, label="Naive APS (B=0)")
    b2 = ax_r.bar(x, cov_b4k, w, color=PALETTE["red"], edgecolor="#7B2D00", lw=0.6, label="Naive APS (B=4096)")
    b3 = ax_r.bar(x + w, cov_cp, w, color=PALETTE["27B"], edgecolor="#004D38", lw=0.6, label="Split CP Marg (4096)")

    ax_r.axhline(90.0, color="black", ls="--", lw=1.0, label=r"Target $1-\alpha=90\%$")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_r.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax_r.set_xticks(x)
    ax_r.set_xticklabels(models)
    ax_r.set_xlabel("Qwen3.5 Model Scale")
    ax_r.set_ylim(38, 108)
    ax_r.set_ylabel("Empirical Coverage (%)")
    ax_r.set_title("(b) Naive Thresholding Collapses Under CoT\nvs. Split CP Validity (EN, N=3,794)")
    ax_r.legend(loc="upper center", ncol=2, fontsize=7.0, frameon=True, framealpha=0.95)

    txt = (
        "Wrong answers with p̂ > 0.99 (B=0 → B=4096):\n"
        f"0.8B: {wrong99_b0[0]:.1f}% → {wrong99_b4k[0]:.1f}%   |   "
        f"4B: {wrong99_b0[1]:.1f}% → {wrong99_b4k[1]:.1f}%\n"
        f"9B:   {wrong99_b0[2]:.1f}% → {wrong99_b4k[2]:.1f}%   |   "
        f"27B: {wrong99_b0[3]:.1f}% → {wrong99_b4k[3]:.1f}%"
    )
    ax_r.text(0.50, 0.11, txt, transform=ax_r.transAxes, fontsize=7.0, ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF6EE", edgecolor=PALETTE["red"], lw=0.85))

    fig.suptitle("Experiment 1: Finite-Sample Theorem 1 Verification (a) & Post-CoT Calibration Collapse (b)", y=1.01)
    save_fig(fig, "fig1_exp1_bounds_and_naive")


def make_fig2(res: dict, cache: np.lib.npyio.NpzFile) -> None:
    """Exp 2: Score degeneracy/ties comparison + Rollout saturation M=1..16."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]})
    plt.subplots_adjust(wspace=0.28)

    score_keys = [
        ("det_hard_vote", "Det.\nVote"),
        ("det_aps", "Det.\nAPS"),
        ("single_lac_nll", "Single\nLAC"),
        ("rand_aps", "Rand.\nAPS"),
        ("rand_hard_vote", "Rand.\nVote"),
        ("marg_softmax_nll", "Marg.\nSoft."),
    ]
    labels = [s[1] for s in score_keys]
    x = np.arange(len(score_keys))
    w = 0.36

    # Panel (a): Coverage across score functions
    ax = axes[0]
    cov_en = [res["exp2"]["score_comparison_b4096_alpha10"]["9B"]["en"][k]["mean_coverage"] * 100 for k, _ in score_keys]
    cov_hy = [res["exp2"]["score_comparison_b4096_alpha10"]["9B"]["hy"][k]["mean_coverage"] * 100 for k, _ in score_keys]
    ax.bar(x - w / 2, cov_en, w, color=PALETTE["9B"], label="EN (N=3,794)")
    ax.bar(x + w / 2, cov_hy, w, color=PALETTE["red"], label="HY (N=994)")
    ax.axhline(90.0, color="black", ls="--", lw=1.0, label="Target 90%")
    ax.axhline(90.20, color=PALETTE["27B"], ls=":", lw=1.1, label="Thm 1 UB (HY)")
    ax.text(x[0] - w / 2, cov_en[0] + 0.35, f"{cov_en[0]:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["9B"])
    ax.text(x[0] + w / 2, cov_hy[0] + 0.35, f"{cov_hy[0]:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["red"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.9)
    ax.set_ylim(87.0, 102.5)
    ax.set_ylabel("Mean Empirical Coverage (%)")
    ax.set_title("(a) Discrete Ties Violate Theorem 1 UB\n(Qwen3.5-9B, B=4096, M=16)")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)

    # Panel (b): Mean Set Size |C(X)| across score functions
    ax = axes[1]
    sz_en = [res["exp2"]["score_comparison_b4096_alpha10"]["9B"]["en"][k]["mean_set_size"] for k, _ in score_keys]
    sz_hy = [res["exp2"]["score_comparison_b4096_alpha10"]["9B"]["hy"][k]["mean_set_size"] for k, _ in score_keys]
    b1 = ax.bar(x - w / 2, sz_en, w, color=PALETTE["9B"], label="EN (N=3,794)")
    b2 = ax.bar(x + w / 2, sz_hy, w, color=PALETTE["red"], label="HY (N=994)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.9)
    ax.set_ylim(0, 10.6)
    ax.set_ylabel(r"Mean Conformal Set Size $\mathbb{E}[|C(X)|]$")
    ax.set_title("(b) Set-Size Efficiency at 90% Coverage\n(Lower is Better)")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)

    # Panel (c): Rollout saturation M in {1, 2, 4, 8, 16}
    ax = axes[2]
    ms = [1, 2, 4, 8, 16]
    sat = res["exp2"]["rollout_saturation_qwen35_9b_b4096_alpha10"]
    en_marg = [sat["en"][str(m)]["marg_softmax_nll"]["mean_set_size"] for m in ms]
    hy_marg = [sat["hy"][str(m)]["marg_softmax_nll"]["mean_set_size"] for m in ms]
    en_rv = [sat["en"][str(m)]["rand_hard_vote"]["mean_set_size"] for m in ms]
    hy_rv = [sat["hy"][str(m)]["rand_hard_vote"]["mean_set_size"] for m in ms]

    ax.plot(ms, en_marg, "o-", color=PALETTE["9B"], lw=2.0, ms=5.5, label="EN Marg. Softmax")
    ax.plot(ms, hy_marg, "s-", color=PALETTE["red"], lw=2.0, ms=5.5, label="HY Marg. Softmax")
    ax.plot(ms, en_rv, "o--", color=PALETTE["light_blue"], lw=1.4, ms=4.5, label="EN Rand. Hard Vote")
    ax.plot(ms, hy_rv, "s--", color=PALETTE["4B"], lw=1.4, ms=4.5, label="HY Rand. Hard Vote")
    for m, ve, vh in zip(ms, en_marg, hy_marg):
        if m in (1, 8, 16):
            ax.annotate(f"{ve:.2f}", (m, ve), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7.2, color=PALETTE["9B"], fontweight="bold")
            ax.annotate(f"{vh:.2f}", (m, vh), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.2, color=PALETTE["red"], fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms)
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel(r"Number of Rollouts $M$ (log$_2$ scale)")
    ax.set_ylabel(r"Mean Set Size $\mathbb{E}[|C(X)|]$")
    ax.set_ylim(0.8, 6.8)
    ax.set_title("(c) Rollout Saturation ($M=1\\to 16$)\n($M=8$ Captures ~92% of Gain)")
    ax.legend(loc="upper right", fontsize=7.1, frameon=True)

    fig.suptitle("Experiment 2: Nonconformity Score Degeneracy, Tie-Breaking & Rollout Saturation", y=1.03)
    save_fig(fig, "fig2_exp2_scores_and_rollouts")


def make_fig3(res: dict) -> None:
    """Exp 3: Parameter scaling vs test-time reasoning scaling & Pareto frontier."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    plt.subplots_adjust(wspace=0.25)

    models = ["0.8B", "4B", "9B", "27B"]
    budgets = [0, 256, 512, 1024, 2048, 4096]
    markers = {"0.8B": "^", "4B": "s", "9B": "o", "27B": "D"}

    # Panel (a): Mean Set Size vs Realized Thinking Tokens
    ax = axes[0]
    for mk in models:
        c = PALETTE[mk]
        toks = [res["exp3"][mk]["en"][str(b)]["mean_eff_tokens"] for b in budgets]
        sz_m = [res["exp3"][mk]["en"][str(b)]["by_alpha"]["0.10"]["marg_nll"]["mean_set_size"] for b in budgets]
        sz_s = [res["exp3"][mk]["en"][str(b)]["by_alpha"]["0.10"]["single_nll"]["mean_set_size"] for b in budgets]
        ax.plot(toks, sz_m, marker=markers[mk], ls="-", color=c, lw=2.1, ms=5.5, label=f"{mk} Marg. Soft.")
        ax.plot(toks, sz_s, marker=markers[mk], ls="--", color=c, lw=1.2, ms=3.8, alpha=0.68, label=f"{mk} Single LAC")

    ax.annotate("Single-Pass\nU-turn (2k→4k)", xy=(2699, 3.06), xytext=(2820, 4.35),
                arrowprops=dict(arrowstyle="->", color=PALETTE["4B"], lw=1.1),
                fontsize=7.6, color="#8C5A00", fontweight="bold")
    ax.annotate("4B + CoT (1.96)\nbeats 27B B=0 (2.53)", xy=(2699, 1.96), xytext=(1550, 4.85),
                arrowprops=dict(arrowstyle="->", color=PALETTE["4B"], lw=1.0, connectionstyle="arc3,rad=0.12"),
                fontsize=7.4, color="#333333",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFFDF0", ec=PALETTE["4B"], lw=0.75))
    ax.axhline(2.53, color=PALETTE["27B"], ls=":", lw=1.0, alpha=0.75)

    ax.set_xlabel("Mean Realized Thinking Tokens (EN MMLU-Pro, N=3,794)")
    ax.set_ylabel(r"Mean Conformal Set Size $\mathbb{E}[|C(X)|]$ ($\alpha=0.10$)")
    ax.set_ylim(0.5, 9.6)
    ax.set_xlim(-120, 3950)
    ax.set_title("(a) Set Size vs. Realized Thinking Tokens\n(Solid: Marginalized, Dashed: Single-Pass)")
    ax.legend(loc="upper right", ncol=2, fontsize=6.7, frameon=True, framealpha=0.94)

    # Panel (b): Accuracy vs. Mean Set Size Pareto Frontier
    ax = axes[1]
    b0_offsets = {"0.8B": (-2, 8), "4B": (-10, 8), "9B": (-26, -6), "27B": (-26, -6)}
    b4k_offsets = {"0.8B": (4, -12), "4B": (6, 4), "9B": (-24, -12), "27B": (6, -8)}
    for mk in models:
        c = PALETTE[mk]
        accs = [res["exp3"][mk]["en"][str(b)]["acc_marg"] * 100 for b in budgets]
        sz_m = [res["exp3"][mk]["en"][str(b)]["by_alpha"]["0.10"]["marg_nll"]["mean_set_size"] for b in budgets]
        ax.plot(accs, sz_m, marker=markers[mk], ls="-", color=c, lw=2.1, ms=5.8, label=f"Qwen3.5-{mk} (B=0→4096)")
        ax.annotate("B=0", (accs[0], sz_m[0]), textcoords="offset points", xytext=b0_offsets[mk], fontsize=7.0, color=c, fontweight="bold")
        ax.annotate("4k", (accs[-1], sz_m[-1]), textcoords="offset points", xytext=b4k_offsets[mk], fontsize=7.2, color=c, fontweight="bold")

    acc_27s = res["exp3"]["27B"]["en"]["4096"]["acc_single"] * 100
    sz_27s = res["exp3"]["27B"]["en"]["4096"]["by_alpha"]["0.10"]["single_nll"]["mean_set_size"]
    ax.scatter([acc_27s], [sz_27s], marker="*", s=140, color="black", zorder=6, label="27B Single-Pass (B=4096: 1.52)")
    ax.annotate("9B Marg (1.42)\nbeats 27B Single (1.52)", xy=(82.0, 1.42), xytext=(44.0, 1.30),
                arrowprops=dict(arrowstyle="->", color=PALETTE["9B"], lw=1.1),
                fontsize=7.6, color=PALETTE["navy"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#EEF6FC", ec=PALETTE["9B"], lw=0.75))

    ax.set_xlabel("Top-1 Accuracy (%)")
    ax.set_ylabel(r"Mean Conformal Set Size $\mathbb{E}[|C(X)|]$ ($\alpha=0.10$)")
    ax.set_xlim(20, 92)
    ax.set_ylim(0.5, 8.3)
    ax.set_title("(b) Accuracy vs. Conformal Set-Size Pareto Frontier\n(Bottom-Right is Optimal)")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.94)

    fig.suptitle("Experiment 3: Parameter Scaling vs. Test-Time Reasoning Scaling on 10-Choice MMLU-Pro", y=1.02)
    save_fig(fig, "fig3_exp3_scaling_pareto")


def make_fig4(res: dict) -> None:
    """Exp 4: Per-discipline & completion-status conditional coverage + Mondrian CP."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [1.38, 1.0]})
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): 14 disciplines on balanced en_eval_nonpaired_2800 (Qwen3.5-9B Marg)
    ax = axes[0]
    pg = res["exp4"]["disciplines_balanced_2800_b4096_alpha10"]["9B"]["marg_nll"]["per_group"]
    items = sorted(pg.items(), key=lambda kv: kv[1]["global_cov"])
    names = [k.title() for k, _ in items]
    g_cov = [v["global_cov"] * 100 for _, v in items]
    m_cov = [v["mondrian_cov"] * 100 for _, v in items]
    g_sz = [v["global_size"] for _, v in items]
    m_sz = [v["mondrian_size"] for _, v in items]
    y = np.arange(len(names))

    ax.axvline(90.0, color="black", ls="--", lw=1.1, zorder=1, label=r"Target $1-\alpha=90\%$")
    ax.axvspan(88.5, 91.5, color="#E8F5E9", alpha=0.55, zorder=0)
    for yi, gc, mc in zip(y, g_cov, m_cov):
        ax.plot([gc, mc], [yi, yi], color="#AAAAAA", lw=1.4, zorder=2)
    ax.scatter(g_cov, y, color=PALETTE["red"], s=48, zorder=4, label="Global Split CP (|C|=1.45)")
    ax.scatter(m_cov, y, color=PALETTE["27B"], marker="D", s=42, zorder=5, label="Mondrian CP (|C|=1.84)")

    for yi, gs, ms in zip(y, g_sz, m_sz):
        ax.text(100.3, yi, f"{gs:.2f}→{ms:.2f}", va="center", ha="left", fontsize=7.1, color="#333333")
    ax.text(100.3, len(names) - 0.15, "|C|: G→M", va="bottom", ha="left", fontsize=7.3, fontweight="bold", color="#222222")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.set_xlim(74, 108.8)
    ax.set_ylim(-0.75, len(names) + 0.45)
    ax.set_xlabel("Empirical Subgroup Coverage (%)")
    ax.set_title("(a) 14-Discipline Coverage Disparity & Mondrian Repair\n(Qwen3.5-9B, Balanced 2,800 EN, B=4096)")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.95)

    # Panel (b): Completion-status 3-stratum Mondrian CP across 4B, 9B, 27B
    ax = axes[1]
    strata = ["all_finished", "mixed_truncated", "all_truncated"]
    x = np.arange(len(strata))
    w = 0.20

    for idx_m, mk in enumerate(["4B", "9B", "27B"]):
        pg_c = res["exp4"]["completion_status_b4096_alpha10"][mk]["en"]["marg_mondrian_3group"]["per_group"]
        gc = [pg_c[s]["global_cov"] * 100 for s in strata]
        mc = [pg_c[s]["mondrian_cov"] * 100 for s in strata]
        offset = (idx_m - 1) * (w + 0.04)
        ax.bar(x + offset, gc, w, color=PALETTE[mk], alpha=0.88, edgecolor="#222222", lw=0.6, label=f"{mk} Global CP")
        ax.scatter(x + offset, mc, color="black", marker="D", s=26, zorder=6, label="Mondrian CP (~90%)" if idx_m == 0 else None)
        for j, (xi, gv) in enumerate(zip(x + offset, gc)):
            # Place '89' cleanly inside bar so it never collides with Mondrian diamond at 90%
            if 88.2 <= gv <= 91.5:
                ax.text(xi, gv - 1.3, f"{gv:.0f}", ha="center", va="top", fontsize=6.9, color="#111111", fontweight="bold")
            else:
                ax.text(xi, gv + 0.55, f"{gv:.0f}", ha="center", va="bottom", fontsize=6.9, color="#222222")

    ax.axhline(90.0, color=PALETTE["red"], ls="--", lw=1.1)
    acc9 = res["exp4"]["completion_status_b4096_alpha10"]["9B"]["en"]["acc_marg_by_3status"]
    s_labels_acc = [
        f"All Finished\n(9B acc {acc9['all_finished']['acc']*100:.1f}%)",
        f"Mixed Trunc.\n(9B acc {acc9['mixed_truncated']['acc']*100:.1f}%)",
        f"All Truncated\n(9B acc {acc9['all_truncated']['acc']*100:.1f}%)",
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(s_labels_acc, fontsize=7.9)
    ax.set_ylim(75, 105.0)
    ax.set_ylabel("Subgroup Coverage (%)")
    ax.set_title("(b) Completion-Status Stratification\n(Bars: Global CP, Diamonds: Mondrian CP)")
    ax.legend(loc="upper right", fontsize=7.0, ncol=2, frameon=True, framealpha=0.95)

    fig.suptitle("Experiment 4: Marginal ≠ Conditional Coverage & Subgroup-Valid Mondrian CP", y=1.01)
    save_fig(fig, "fig4_exp4_mondrian")


def make_fig5(res: dict) -> None:
    """Exp 5a/5b/5c: Exchangeability shifts (Domain, Budget, Language)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0))
    plt.subplots_adjust(wspace=0.26)
    models = ["0.8B", "4B", "9B", "27B"]
    x = np.arange(len(models))
    w = 0.34
    w3 = 0.26

    # (a) Domain shift: STEM <-> Humanities
    ax = axes[0]
    s2h = [res["exp5_shifts"]["domain_shift"][m]["marg_nll"]["stem_to_humanities"]["coverage"] * 100 for m in models]
    h2s = [res["exp5_shifts"]["domain_shift"][m]["marg_nll"]["humanities_to_stem"]["coverage"] * 100 for m in models]
    b1 = ax.bar(x - w / 2, s2h, w, color=PALETTE["red"], label="Cal STEM → Test Hum.")
    b2 = ax.bar(x + w / 2, h2s, w, color=PALETTE["9B"], label="Cal Hum. → Test STEM")
    ax.axhline(90.0, color="black", ls="--", lw=1.1)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(60, 105)
    ax.set_ylabel("Test Coverage (%)")
    ax.set_title("(a) Domain Shift (B=4096, Marg.)\nSTEM ↔ Humanities")
    ax.legend(loc="lower right", fontsize=7.2, frameon=True)

    # (b) Budget shift: B=0 <-> B=4096
    ax = axes[1]
    s_0to4 = [res["exp5_shifts"]["budget_shift"][m]["single_nll"]["b0_to_b4096"]["coverage"] * 100 for m in models]
    m_0to4 = [res["exp5_shifts"]["budget_shift"][m]["marg_nll"]["b0_to_b4096"]["coverage"] * 100 for m in models]
    m_4to0 = [res["exp5_shifts"]["budget_shift"][m]["marg_nll"]["b4096_to_b0"]["coverage"] * 100 for m in models]
    b1 = ax.bar(x - w3, s_0to4, w3, color=PALETTE["red"], label="Single: B=0 → 4096")
    b2 = ax.bar(x, m_0to4, w3, color=PALETTE["27B"], label="Marg.: B=0 → 4096")
    b3 = ax.bar(x + w3, m_4to0, w3, color=PALETTE["4B"], label="Marg.: 4096 → B=0")
    ax.axhline(90.0, color="black", ls="--", lw=1.1)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.0f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(60, 105)
    ax.set_title("(b) Budget Shift (EN, N=3,794)\nNo-Think ↔ Think")
    ax.legend(loc="lower right", fontsize=6.9, frameon=True)

    # (c) Leakage-free Language shift: EN non-paired 2,800 -> HY 994
    ax = axes[2]
    e2h_0 = [res["exp5_shifts"]["language_shift"][m]["0"]["marg_nll"]["en_to_hy"]["coverage"] * 100 for m in models]
    e2h_4 = [res["exp5_shifts"]["language_shift"][m]["4096"]["marg_nll"]["en_to_hy"]["coverage"] * 100 for m in models]
    h2e_4 = [res["exp5_shifts"]["language_shift"][m]["4096"]["marg_nll"]["hy_to_en"]["coverage"] * 100 for m in models]
    b1 = ax.bar(x - w3, e2h_0, w3, color="#9DB2CE", label="EN→HY (B=0)")
    b2 = ax.bar(x, e2h_4, w3, color=PALETTE["red"], label="EN→HY (B=4096)")
    b3 = ax.bar(x + w3, h2e_4, w3, color=PALETTE["9B"], label="HY→EN (B=4096)")
    ax.axhline(90.0, color="black", ls="--", lw=1.1)
    for idx_b, bars in enumerate((b1, b2, b3)):
        for j, bar in enumerate(bars):
            h = bar.get_height()
            dx = -0.05 if (j == 3 and idx_b == 0) else (0.04 if (j == 3 and idx_b == 1) else 0.0)
            ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + 0.55, f"{h:.1f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(75, 104)
    ax.set_title("(c) Leakage-Free Language Shift\nEN (2,800 disjoint) ↔ HY (994)")
    ax.legend(loc="lower right", fontsize=6.9, frameon=True)

    fig.suptitle("Experiment 5a–c: Exchangeability Violations Across Domain, Reasoning Budget & Language", y=1.03)
    save_fig(fig, "fig5_exp5_shifts")


def make_fig6(res: dict, cache: np.lib.npyio.NpzFile) -> None:
    """Exp 5d (MUST-HAVE): Matched EN <-> HY Conformal Set Comparison on paired994."""
    fig = plt.figure(figsize=(12.6, 8.5))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.26, height_ratios=[1.05, 1.15])

    models = ["0.8B", "4B", "9B", "27B"]
    budgets = [0, 256, 512, 1024, 2048, 4096]
    b_labels = ["0", "256", "512", "1k", "2k", "4k"]
    markers = {"0.8B": "^", "4B": "s", "9B": "o", "27B": "D"}
    pb = res["exp5_paired_en_hy"]["by_model_budget"]

    # Panel (a): Armenian Uncertainty Tax across models & budgets with 95% bootstrap CIs
    ax = fig.add_subplot(gs[0, 0])
    xb = np.arange(len(budgets))
    y_offsets = {"0.8B": -9, "4B": -2, "9B": +4, "27B": -2}
    for mk in models:
        c = PALETTE[mk]
        tax = [pb[mk][str(b)]["oof_10fold"]["tax_mean"] for b in budgets]
        lo = [pb[mk][str(b)]["oof_10fold"]["tax_ci95"][0] for b in budgets]
        hi = [pb[mk][str(b)]["oof_10fold"]["tax_ci95"][1] for b in budgets]
        ax.plot(xb, tax, marker=markers[mk], lw=2.1, ms=5.5, color=c, label=f"Qwen3.5-{mk}")
        ax.fill_between(xb, lo, hi, color=c, alpha=0.14)
        ax.annotate(f"{tax[-1]:+.2f}", (xb[-1], tax[-1]), textcoords="offset points", xytext=(6, y_offsets[mk]),
                    fontsize=7.6, fontweight="bold", color=c)
    ax.axhline(0.0, color="black", ls="--", lw=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels)
    ax.set_xlim(-0.2, 5.75)
    ax.set_ylim(-0.05, 2.08)
    ax.set_xlabel("Reasoning Token Budget Cap $B$")
    ax.set_ylabel(r"Armenian Uncertainty Tax $\mathbb{E}[|C_{\mathrm{HY}}| - |C_{\mathrm{EN}}|]$")
    ax.set_title("(a) Paired Armenian Uncertainty Tax vs. Scale & Budget\n(Shaded: 95% Bootstrap CI, All $p < 10^{-17}$)")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel (b): Item-level Δ_i breakdown & Set-Inclusion Geometry at B=4096
    ax = fig.add_subplot(gs[0, 1])
    xm = np.arange(len(models))
    wider = [pb[m]["4096"]["oof_10fold"]["frac_hy_wider"] * 100 for m in models]
    equal = [pb[m]["4096"]["oof_10fold"]["frac_equal_size"] * 100 for m in models]
    tighter = [pb[m]["4096"]["oof_10fold"]["frac_hy_tighter"] * 100 for m in models]
    jacc = [pb[m]["4096"]["oof_10fold"]["geometry"]["mean_jaccard"] * 100 for m in models]
    sub = [pb[m]["4096"]["oof_10fold"]["geometry"]["frac_en_subset_hy"] * 100 for m in models]

    ax.bar(xm, wider, 0.50, color=PALETTE["red"], alpha=0.84, label=r"HY Wider ($|C_{\mathrm{HY}}| > |C_{\mathrm{EN}}|$)")
    ax.bar(xm, equal, 0.50, bottom=wider, color="#DCE4EC", edgecolor="#7A8B9A", lw=0.5, label=r"Equal ($|C_{\mathrm{HY}}| = |C_{\mathrm{EN}}|$)")
    ax.bar(xm, tighter, 0.50, bottom=np.array(wider) + np.array(equal), color=PALETTE["27B"], alpha=0.84, label=r"HY Tighter ($|C_{\mathrm{HY}}| < |C_{\mathrm{EN}}|$)")

    ax.plot(xm, sub, "D-", color=PALETTE["navy"], lw=2.0, ms=5.8, zorder=6, label=r"Containment $\mathbb{P}(C_{\mathrm{EN}} \subseteq C_{\mathrm{HY}})$")
    ax.plot(xm, jacc, "o--", color="#111111", lw=1.6, ms=4.8, zorder=6, label=r"Mean Jaccard $J \times 100$")

    for i in range(len(models)):
        ax.text(xm[i], wider[i] / 2, f"{wider[i]:.0f}%", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
        sub_y = sub[i] + 2.8 if i == 0 else sub[i] - 7.5
        ax.text(xm[i], sub_y, f"{sub[i]:.1f}%", ha="center", va="bottom", fontsize=7.4, color=PALETTE["navy"], fontweight="bold")

    ax.set_xticks(xm)
    ax.set_xticklabels([f"Qwen3.5-{m}" for m in models])
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percentage of Matched Items (%)")
    ax.set_title("(b) Item-Level Set Breakdown & Containment Geometry\n(paired994, B=4096, Marginalized Softmax)")
    ax.legend(loc="upper center", ncol=2, fontsize=6.7, frameon=True, framealpha=0.95)

    # Panel (c): Per-discipline Armenian Uncertainty Tax (9B & 27B at B=4096)
    ax = fig.add_subplot(gs[1, 0])
    d9 = res["exp5_paired_en_hy"]["by_discipline_9b_27b"]["9B"]["4096"]
    d27 = res["exp5_paired_en_hy"]["by_discipline_9b_27b"]["27B"]["4096"]
    disc_sorted = sorted(d9.items(), key=lambda kv: kv[1]["tax_mean"])
    dnames = [f"{k.title()} (n={v['n']}{'*' if v['low_n_flag'] else ''})" for k, v in disc_sorted]
    y = np.arange(len(dnames))
    t9 = [v["tax_mean"] for _, v in disc_sorted]
    e9_lo = [v["tax_mean"] - v["tax_ci95"][0] for _, v in disc_sorted]
    e9_hi = [v["tax_ci95"][1] - v["tax_mean"] for _, v in disc_sorted]
    t27 = [d27[k]["tax_mean"] for k, _ in disc_sorted]

    h = 0.36
    ax.barh(y + h / 2, t9, h, xerr=[e9_lo, e9_hi], color=PALETTE["9B"], alpha=0.88,
            error_kw=dict(ecolor="#222222", lw=0.8, capsize=2), label="Qwen3.5-9B (95% CI)")
    ax.barh(y - h / 2, t27, h, color=PALETTE["27B"], alpha=0.88, label="Qwen3.5-27B")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(dnames, fontsize=7.8)
    ax.set_xlabel(r"Per-Discipline Armenian Uncertainty Tax $\bar{\Delta}_g$ (options)")
    ax.set_title("(c) Discipline Heterogeneity of Armenian Tax (B=4096)\n(* marks $n_g < 40$ low-sample disciplines)")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel (d): Histogram of item-level Δ_i = |C_HY| - |C_EN|
    ax = fig.add_subplot(gs[1, 1])
    del9 = cache["paired_delta_9B_b4096"]
    del27 = cache["paired_delta_27B_b4096"]
    vals_disp = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]

    def binned_pct(arr):
        out = []
        for v in vals_disp:
            if v == -3:
                out.append(np.mean(arr <= -3) * 100)
            elif v == 7:
                out.append(np.mean(arr >= 7) * 100)
            else:
                out.append(np.mean(arr == v) * 100)
        return out

    p9 = binned_pct(del9)
    p27 = binned_pct(del27)
    xd = np.arange(len(vals_disp))
    w_d = 0.38
    ax.bar(xd - w_d / 2, p9, w_d, color=PALETTE["9B"], alpha=0.88, label=f"9B (mean {np.mean(del9):+.2f})")
    ax.bar(xd + w_d / 2, p27, w_d, color=PALETTE["27B"], alpha=0.88, label=f"27B (mean {np.mean(del27):+.2f})")
    ax.axvline(3, color="black", ls="--", lw=0.9, alpha=0.6)
    ax.set_xticks(xd)
    ax.set_xticklabels(["≤-3", "-2", "-1", "0", "+1", "+2", "+3", "+4", "+5", "+6", "≥+7"], fontsize=7.9)
    ax.set_xlabel(r"Paired Item-Level Set Difference $\Delta_i = |C_{\mathrm{HY}}(X_i)| - |C_{\mathrm{EN}}(X_i)|$")
    ax.set_ylabel("Share of Matched Questions (%)")
    ax.set_title("(d) Distribution of Item-Level Paired Differences (B=4096)\n(Right-Skewed Expansion Tail Shrinks with Scale)")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.suptitle("Experiment 5d (Matched paired994 Study): Quantifying the Armenian Conformal Uncertainty Tax", y=0.99)
    save_fig(fig, "fig6_paired_en_hy")


def make_fig7(res: dict) -> None:
    """Extra Group-Project Discoveries A (U-Turn), B (English-Pivot Tax), C (Selective Singletons)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Discovery A — Mechanism of Single-Pass U-Turn on Qwen3.5-9B EN
    ax = axes[0]
    budgets = [0, 256, 512, 1024, 2048, 4096]
    xb = np.arange(len(budgets))
    da = res["discoveries"]["A_uturn_mechanism"]["9B"]
    q_s = [da[str(b)]["q90_single_nll"] for b in budgets]
    q_m = [da[str(b)]["q90_marg_nll"] for b in budgets]
    em_s = [da[str(b)]["median_nll_on_errors_single"] for b in budgets]
    em_m = [da[str(b)]["median_nll_on_errors_marg"] for b in budgets]

    ax.plot(xb, q_s, "o-", color=PALETTE["red"], lw=2.1, ms=5.5, label=r"Single-Pass $\hat{q}_{0.90}$ ($-\log\hat{p}$)")
    ax.plot(xb, em_s, "s--", color=PALETTE["4B"], lw=1.5, ms=4.5, label="Single-Pass Median Error NLL")
    ax.plot(xb, q_m, "D-", color=PALETTE["9B"], lw=2.1, ms=5.5, label=r"Marginalized $\hat{q}_{0.90}$ ($-\log\hat{p}$)")
    ax.plot(xb, em_m, "^--", color=PALETTE["27B"], lw=1.5, ms=4.5, label="Marginalized Median Error NLL")
    ax.annotate("p̂ cutoff drops 100×\n(0.028 → 0.00028)!", xy=(5, 8.19), xytext=(0.45, 5.25),
                arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.1, connectionstyle="arc3,rad=-0.12"),
                fontsize=7.3, color="#8B2500", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.24", fc="#FFF5F0", ec=PALETTE["red"], lw=0.75))
    ax.set_xticks(xb)
    ax.set_xticklabels(["0", "256", "512", "1k", "2k", "4k"])
    ax.set_xlabel("Reasoning Budget Cap $B$ (Qwen3.5-9B EN)")
    ax.set_ylabel(r"NLL Score $-\log\hat{p}(Y\mid X)$")
    ax.set_ylim(1.5, 9.5)
    ax.set_title("(a) Discovery A: Why Single-Pass\nSets U-Turn at B=4096")
    ax.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.95)

    # Panel (b): Discovery B — English-Pivot Translation Tax
    ax = axes[1]
    models = ["0.8B", "4B", "9B", "27B"]
    xm = np.arange(len(models))
    db = res["discoveries"]["B_english_pivot_tax"]
    en_tok = [db[m]["paired_mean_tok_en"] for m in models]
    hy_tok = [db[m]["paired_mean_tok_hy"] for m in models]
    pct_ov = [db[m]["paired_tok_overhead_pct"] for m in models]
    en_pivot = [db[m]["by_trace_lang"].get("en", {}).get("rollout_frac", 0) * 100 for m in models]

    w = 0.35
    ax.bar(xm - w / 2, en_tok, w, color=PALETTE["9B"], label="EN Prompt Tokens")
    ax.bar(xm + w / 2, hy_tok, w, color=PALETTE["red"], label="HY Prompt Tokens")
    for i in range(len(models)):
        ax.text(xm[i] + w / 2, hy_tok[i] + 65, f"+{pct_ov[i]:.1f}%", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=PALETTE["red"])
        ax.text(xm[i], 380, f"{en_pivot[i]:.0f}% EN\npivot", ha="center", va="bottom",
                fontsize=6.7, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#1B365D", alpha=0.84, lw=0))
    ax.set_xticks(xm)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 4700)
    ax.set_ylabel("Mean Realized Think Tokens (paired994)")
    ax.set_xlabel("Model Scale")
    ax.set_title("(b) Discovery B: English-Pivot\nTranslation Tax (paired994)")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    # Panel (c): Discovery C — Selective Singleton Abstention Utility
    ax = axes[2]
    dc = res["discoveries"]["C_selective_abstention"]
    s_rate_en = [dc[m]["en"]["marg_singleton_rate"] * 100 for m in models]
    s_acc_en = [dc[m]["en"]["marg_singleton_acc"] * 100 for m in models]
    ns_acc_en = [dc[m]["en"]["marg_nonsingleton_acc"] * 100 for m in models]
    s_rate_hy = [dc[m]["hy"]["marg_singleton_rate"] * 100 for m in models]
    s_acc_hy = [dc[m]["hy"]["marg_singleton_acc"] * 100 for m in models]

    ax.bar(xm - w / 2, s_rate_en, w, color=PALETTE["light_blue"], alpha=0.65, edgecolor=PALETTE["9B"], lw=0.7, label="EN Singleton Rate (%)")
    ax.bar(xm + w / 2, s_rate_hy, w, color="#F4B69C", alpha=0.72, edgecolor=PALETTE["red"], lw=0.7, label="HY Singleton Rate (%)")
    ax.plot(xm, s_acc_en, "o-", color=PALETTE["9B"], lw=2.0, ms=5.5, label="EN Singleton Acc. (%)")
    ax.plot(xm, s_acc_hy, "s-", color=PALETTE["red"], lw=1.8, ms=5.0, label="HY Singleton Acc. (%)")
    ax.plot(xm, ns_acc_en, "^:", color="#555555", lw=1.5, ms=5.0, label="EN Non-Singleton Acc. (%)")

    for i in range(len(models)):
        if i >= 1:
            ax.text(xm[i] - w / 2, s_rate_en[i] - 7, f"{s_rate_en[i]:.0f}%", ha="center", va="top", fontsize=7.0, color=PALETTE["navy"], fontweight="bold")
            ax.text(xm[i], s_acc_en[i] + 2.2, f"{s_acc_en[i]:.1f}%", ha="center", va="bottom", fontsize=7.0, color=PALETTE["9B"], fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("Model Scale")
    ax.set_title("(c) Discovery C: Singleton Selective-\nAbstention Gate (B=4096)")
    ax.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.95)

    fig.suptitle("Additional Scientific Discoveries: Overconfidence Mechanics, Translation Tax & Selective Abstention", y=1.03)
    save_fig(fig, "fig7_discoveries")


def make_fig8(res: dict) -> None:
    """Blockbuster Discovery: Quantile Contagion decomposition & 2-Group Mondrian STEM cure."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.35), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]})
    plt.subplots_adjust(wspace=0.30)
    qc = res["quantile_contagion"]["by_model"]

    # Panel (a): Counterfactual decomposition across capable scales (4B, 9B, 27B)
    ax = axes[0]
    models_cap = ["4B", "9B", "27B"]
    x = np.arange(len(models_cap))
    w = 0.56
    loc = [qc[m]["local_sharpness_shift"] for m in models_cap]
    cnt = [qc[m]["quantile_contagion"] for m in models_cap]
    tot = [qc[m]["total_tax"] for m in models_cap]
    cnt_pct = [qc[m]["quantile_contagion_pct"] for m in models_cap]
    ratios = [qc[m]["cutoff_ratio_en_over_hy"] for m in models_cap]

    ax.bar(x, loc, w, color=PALETTE["9B"], edgecolor="#10385A", lw=0.7, label="Local Sharpness Shift (at fixed $\\hat{q}_{\\mathrm{EN}}$)")
    ax.bar(x, cnt, w, bottom=loc, color=PALETTE["red"], alpha=0.88, edgecolor="#7B2D00", lw=0.7, label="Global Quantile Contagion ($\\hat{q}_{\\mathrm{EN}} \\to \\hat{q}_{\\mathrm{HY}}$)")

    for i in range(len(models_cap)):
        mid_y = loc[i] + cnt[i] / 2.0
        if cnt[i] >= 0.45:
            ax.text(x[i], mid_y, f"{cnt_pct[i]:.1f}%\ncontagion", ha="center", va="center",
                    fontsize=6.8, color="white", fontweight="bold")
        else:
            ax.text(x[i], mid_y, f"{cnt_pct[i]:.1f}%", ha="center", va="center",
                    fontsize=7.0, color="white", fontweight="bold")
        ax.text(x[i], tot[i] + 0.04, f"+{tot[i]:.2f}\n({ratios[i]:.0f}× cutoff)", ha="center", va="bottom",
                fontsize=7.1, color="#222222", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Qwen3.5-{m}" for m in models_cap])
    ax.set_ylim(0, 1.82)
    ax.set_ylabel(r"Armenian Uncertainty Tax $\bar{\Delta}$ (options)")
    ax.set_title("(a) Counterfactual Tax Decomposition\n(83%–97% is Global Quantile Contagion)")
    ax.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.95)

    # Panel (b): Per-discipline decomposition on Qwen3.5-9B (Core STEM vs. Hard Cultural Domains)
    ax = axes[1]
    bd = qc["9B"]["by_discipline"]
    show_discs = ["law", "engineering", "philosophy", "chemistry", "physics", "math", "biology", "economics"]
    show_discs = sorted(show_discs, key=lambda k: bd[k]["total_tax"])
    y = np.arange(len(show_discs))
    loc_d = [bd[k]["local_sharpness"] for k in show_discs]
    cnt_d = [bd[k]["quantile_contagion"] for k in show_discs]
    dlabels = [f"{k.title()}{'*' if bd[k]['is_core_stem'] else ''}" for k in show_discs]

    # Plot local and contagion cleanly side-by-side
    h = 0.36
    ax.barh(y + h / 2, loc_d, h, color=PALETTE["9B"], alpha=0.90, label="Local Sharpness Shift")
    ax.barh(y - h / 2, cnt_d, h, color=PALETTE["red"], alpha=0.88, label="Quantile Contagion")
    ax.axvline(0.0, color="black", lw=0.85)
    for yi, ld, cd in zip(y, loc_d, cnt_d):
        ax.text(cd + 0.04, yi - h / 2, f"+{cd:.2f}", va="center", ha="left", fontsize=7.0, color="#8B2500", fontweight="bold")
        dx = 0.04 if ld >= 0 else -0.04
        ha = "left" if ld >= 0 else "right"
        ax.text(ld + dx, yi + h / 2, f"{ld:+.2f}", va="center", ha=ha, fontsize=6.8, color=PALETTE["navy"])

    ax.set_yticks(y)
    ax.set_yticklabels(dlabels, fontsize=8.0)
    ax.set_xlim(-0.44, 2.25)
    ax.set_xlabel("Contribution to Armenian Tax (options)")
    ax.set_title("(b) Contagion Spillover on Qwen3.5-9B\n(* Core STEM: Near-Zero Local Shift)")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.95)

    # Panel (c): 2-Group Mondrian Cure on Core STEM (n=375) across 4B, 9B, 27B
    ax = axes[2]
    g_tax = [qc[m]["mondrian_2group"]["CoreSTEM"]["global_tax"] for m in models_cap]
    g_lo = [qc[m]["mondrian_2group"]["CoreSTEM"]["global_tax"] - qc[m]["mondrian_2group"]["CoreSTEM"]["global_tax_ci95"][0] for m in models_cap]
    g_hi = [qc[m]["mondrian_2group"]["CoreSTEM"]["global_tax_ci95"][1] - qc[m]["mondrian_2group"]["CoreSTEM"]["global_tax"] for m in models_cap]

    m_tax = [qc[m]["mondrian_2group"]["CoreSTEM"]["mondrian_tax"] for m in models_cap]
    m_lo = [qc[m]["mondrian_2group"]["CoreSTEM"]["mondrian_tax"] - qc[m]["mondrian_2group"]["CoreSTEM"]["mondrian_tax_ci95"][0] for m in models_cap]
    m_hi = [qc[m]["mondrian_2group"]["CoreSTEM"]["mondrian_tax_ci95"][1] - qc[m]["mondrian_2group"]["CoreSTEM"]["mondrian_tax"] for m in models_cap]
    reds = [qc[m]["mondrian_2group"]["CoreSTEM"]["tax_reduction_pct"] for m in models_cap]

    w2 = 0.34
    ax.bar(x - w2 / 2, g_tax, w2, yerr=[g_lo, g_hi], color=PALETTE["red"], alpha=0.86,
           error_kw=dict(ecolor="#222222", lw=0.9, capsize=2.5), label="Global Split CP (95% CI)")
    ax.bar(x + w2 / 2, m_tax, w2, yerr=[m_lo, m_hi], color=PALETTE["27B"], alpha=0.92,
           error_kw=dict(ecolor="#222222", lw=0.9, capsize=2.5), label="2-Group Mondrian CP (95% CI)")
    ax.axhline(0.0, color="black", lw=0.85)

    for i in range(len(models_cap)):
        ax.text(x[i] - w2 / 2, g_tax[i] + g_hi[i] + 0.03, f"+{g_tax[i]:.2f}", ha="center", va="bottom",
                fontsize=7.4, color="#8B2500", fontweight="bold")
        ax.text(x[i] + w2 / 2 + 0.04, m_tax[i] + m_hi[i] + 0.03, f"+{m_tax[i]:.2f}\n(-{reds[i]:.0f}%)", ha="center", va="bottom",
                fontsize=7.0, color="#00664B", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Qwen3.5-{m}" for m in models_cap])
    ax.set_ylim(-0.08, 1.42)
    ax.set_ylabel(r"Core STEM Tax $\bar{\Delta}_{\mathrm{STEM}}$ (options)")
    ax.set_title("(c) 2-Group Mondrian Cure on Core STEM\n(n=375: Eliminates 96%–98% of Tax!)")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.95)

    fig.suptitle("Quantile Contagion in Multilingual Conformal Prediction & Its Zero-Compute Mondrian Cure (paired994, B=4096)", y=1.03)
    save_fig(fig, "fig8_quantile_contagion")


def main() -> None:
    setup_style()
    res = json.loads((REPORT_DIR / "analysis_results.json").read_text())
    cache = np.load(REPORT_DIR / "plot_cache.npz")

    make_fig1(res, cache)
    make_fig2(res, cache)
    make_fig3(res)
    make_fig4(res)
    make_fig5(res)
    make_fig6(res, cache)
    make_fig7(res)
    make_fig8(res)
    print("All 8 polished figures generated cleanly.")


if __name__ == "__main__":
    main()
