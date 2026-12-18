#!/usr/bin/env python3
"""Generate clean, editorial-grade figures for the team report (Section 4.1-4.3).

Reads verified metrics from analysis/analysis_results.json and analysis/plot_cache.npz
and outputs vector PDFs + PNG previews into writing/team_draft/figures/.
"""

from pathlib import Path
import json
import numpy as np
from scipy.stats import betabinom
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_JSON = REPO_ROOT / "analysis" / "analysis_results.json"
CACHE_NPZ = REPO_ROOT / "analysis" / "plot_cache.npz"
OUT_DIR = REPO_ROOT / "writing" / "team_draft" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Harmonious, print-safe editorial palette
NAVY = "#1D3557"
TEAL = "#247B7B"
CORAL = "#C85A32"
AMBER = "#D49A3A"
SLATE = "#7A869A"
LIGHT_NAVY = "#7A95B5"
LIGHT_CORAL = "#DF977C"
INK = "#1F2937"
MUTED = "#4B5563"
GRID = "#E5E7EB"
SOFT_TINT = "#FDF3EE"
SOFT_BLUE = "#F0F4F8"


def apply_editorial_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.labelsize": 9.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.75,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "legend.frameon": False,
        "legend.fontsize": 8.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#6B7280")
    ax.spines["bottom"].set_color("#6B7280")
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.55, color=GRID, alpha=0.9)


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def make_fig2_validity(data: dict, cache: np.lib.npyio.NpzFile) -> None:
    """Fig 2: (a) Naive vs. conformal coverage across budgets; (b) Beta-Binomial split coverage."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    # --- Panel (a): Naive APS vs Split CP across reasoning budgets ---
    budgets = ["0", "256", "512", "1024", "2048", "4096"]
    x = np.arange(len(budgets))
    x_labels = ["0", "256", "512", "1,024", "2,048", "4,096"]

    model_styles = [
        ("27B", TEAL, "o", "Qwen3.5-27B"),
        ("9B", CORAL, "o", "Qwen3.5-9B"),
        ("4B", AMBER, "o", "Qwen3.5-4B"),
        ("0.8B", SLATE, "o", "Qwen3.5-0.8B"),
    ]

    # Target line
    ax1.axhline(90.0, color="#9CA3AF", linestyle=":", linewidth=1.0, zorder=1)

    # Split CP line (9B EN across all budgets — verified ~90.1%)
    cp_covs = [
        data["exp3"]["9B"]["en"][b]["by_alpha"]["0.10"]["marg_nll"]["mean_coverage"] * 100.0
        for b in budgets
    ]
    ax1.plot(
        x, cp_covs, color=NAVY, linewidth=2.2, marker="s", markersize=5.2,
        markeredgecolor="white", markeredgewidth=0.9, zorder=5, label="Split CP (9B)"
    )

    end_offsets = {"27B": 0.4, "9B": -0.4, "4B": -0.6, "0.8B": 0.0}
    for m, col, mk, label in model_styles:
        vals = [
            data["exp1"]["naive_collapse"][m]["en"][b]["naive_aps_single"]["coverage"] * 100.0
            for b in budgets
        ]
        ax1.plot(
            x, vals, color=col, linewidth=1.9, marker=mk, markersize=5.4,
            markeredgecolor="white", markeredgewidth=0.9, zorder=4
        )
        ax1.text(
            x[-1] + 0.14, vals[-1] + end_offsets[m], m,
            color=col, fontsize=8.5, fontweight="semibold", va="center", ha="left"
        )

    ax1.text(
        x[-1] + 0.14, cp_covs[-1] + 0.5, "Split CP",
        color=NAVY, fontsize=8.5, fontweight="semibold", va="center", ha="left"
    )
    ax1.text(
        0.05, 91.2, "Target 90% coverage",
        color="#6B7280", fontsize=7.9, va="bottom", ha="left"
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlim(-0.22, 5.98)
    ax1.set_ylim(51, 95.5)
    ax1.set_xlabel("Reasoning token budget $B$")
    ax1.set_ylabel("Empirical coverage (%)")
    ax1.set_title("(a) Naive 90% thresholding vs. split CP (English)", loc="left", pad=10)
    clean_axes(ax1, "y")

    # --- Panel (b): Empirical split coverage vs exact Beta-Binomial theory ---
    ncals = [
        ("50", CORAL, "$n_{\\mathrm{cal}} = 50$"),
        ("200", TEAL, "$n_{\\mathrm{cal}} = 200$"),
        ("1000", NAVY, "$n_{\\mathrm{cal}} = 1{,}000$"),
    ]
    ax2.axvline(90.0, color="#9CA3AF", linestyle=":", linewidth=1.0, zorder=1)

    for nc_str, col, lbl in ncals:
        arr = cache[f"exp1_cov_marg_ncal{nc_str}"] * 100.0
        info = data["exp1"]["ncal_sweep_qwen35_9b_en_b4096_alpha10"][nc_str]["marg_nll"]
        a = info["beta_params"]["a"]
        b = info["beta_params"]["b"]
        n_test = info["n_test"]

        # Histogram
        bins = np.linspace(75, 100, 51) if nc_str == "50" else np.linspace(81, 98, 52)
        ax2.hist(
            arr, bins=bins, density=True, color=col, alpha=0.20,
            edgecolor="none", zorder=2
        )

        # Exact Beta-Binomial density over percentage grid
        k_grid = np.arange(int(0.74 * n_test), n_test + 1)
        p_pct = 100.0 * k_grid / n_test
        # Convert PMF on k to density on percentage axis (dx = 100 / n_test)
        dens = betabinom.pmf(k_grid, n_test, a, b) * (n_test / 100.0)
        mask = dens > 1e-4
        ax2.plot(
            p_pct[mask], dens[mask], color=col, linewidth=2.0, zorder=4, label=lbl
        )

    ax2.set_xlim(76.5, 99.5)
    ax2.set_ylim(0, 0.42)
    ax2.set_xlabel("Test-set coverage across 2,000 splits (%)")
    ax2.set_ylabel("Probability density")
    ax2.set_title("(b) Finite-sample coverage vs. Beta-Binomial theory", loc="left", pad=10)
    ax2.legend(loc="upper left", handlelength=1.6, borderaxespad=0.4)
    ax2.text(
        77.1, 0.275, "Shaded: empirical\nLines: exact theory",
        color=MUTED, fontsize=7.8, va="top", ha="left", linespacing=1.35
    )
    clean_axes(ax2, "y")

    save_fig(fig, "fig2_validity")


def make_fig3_scores(data: dict) -> None:
    """Fig 3: (a) Horizontal paired bar chart of score functions; (b) Rollout scaling M."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    # --- Panel (a): Horizontal grouped bars on 9B (EN & HY) ---
    score_specs = [
        ("marg_softmax_nll", "Marginalized Softmax"),
        ("rand_hard_vote", "Rand. Hard Voting"),
        ("single_lac_nll", "Single-Pass LAC"),
        ("rand_aps", "Randomized APS"),
        ("det_aps", "Deterministic APS"),
        ("det_hard_vote", "Det. Hard Voting"),
    ]
    y = np.arange(len(score_specs))[::-1]
    en_vals = [data["exp2"]["score_comparison_b4096_alpha10"]["9B"]["en"][k]["mean_set_size"] for k, _ in score_specs]
    hy_vals = [data["exp2"]["score_comparison_b4096_alpha10"]["9B"]["hy"][k]["mean_set_size"] for k, _ in score_specs]
    labels = [lbl for _, lbl in score_specs]

    h = 0.34
    bars_en = ax1.barh(y + h / 2, en_vals, height=h, color=NAVY, alpha=0.92, label="English (EN)", zorder=3)
    bars_hy = ax1.barh(y - h / 2, hy_vals, height=h, color=CORAL, alpha=0.90, label="Armenian (HY)", zorder=3)

    for idx, (ve, vh) in enumerate(zip(en_vals, hy_vals)):
        ax1.text(ve + 0.14, y[idx] + h / 2, f"{ve:.2f}", va="center", ha="left", fontsize=8.0, color=NAVY, fontweight="semibold")
        suffix = "  (99.8% cov.)" if score_specs[idx][0] == "det_hard_vote" else ""
        ax1.text(vh + 0.14, y[idx] - h / 2, f"{vh:.2f}{suffix}", va="center", ha="left", fontsize=8.0, color=CORAL, fontweight="semibold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 12.8)
    ax1.set_xlabel("Mean prediction set size $|C(X)|$")
    ax1.set_title("(a) Nonconformity score comparison\n(Qwen3.5-9B)", loc="left", pad=10)
    ax1.legend(loc="upper right", borderaxespad=0.3, handlelength=1.2)
    clean_axes(ax1, "x")

    # --- Panel (b): Marginalized Softmax set size vs M rollouts ---
    ms = ["1", "2", "4", "8", "16"]
    xm = np.arange(len(ms))
    sat = data["exp2"]["rollout_saturation_qwen35_9b_b4096_alpha10"]

    en_marg = [sat["en"][m]["marg_softmax_nll"]["mean_set_size"] for m in ms]
    hy_marg = [sat["hy"][m]["marg_softmax_nll"]["mean_set_size"] for m in ms]

    ax2.axvline(3.0, color="#D1D5DB", linestyle=":", linewidth=1.0, zorder=1)

    ax2.plot(xm, hy_marg, color=CORAL, linestyle="-", linewidth=2.3, marker="o", markersize=6.0,
             markeredgecolor="white", markeredgewidth=1.0, label="Armenian (HY)", zorder=5)
    ax2.plot(xm, en_marg, color=NAVY, linestyle="-", linewidth=2.3, marker="o", markersize=6.0,
             markeredgecolor="white", markeredgewidth=1.0, label="English (EN)", zorder=5)

    for i, (ve, vh) in enumerate(zip(en_marg, hy_marg)):
        ax2.annotate(f"{vh:.2f}", (xm[i], vh), xytext=(0, 8), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.2, color=CORAL, fontweight="bold")
        ax2.annotate(f"{ve:.2f}", (xm[i], ve), xytext=(0, -14), textcoords="offset points",
                     ha="center", va="top", fontsize=8.2, color=NAVY, fontweight="bold")

    ax2.set_xticks(xm)
    ax2.set_xticklabels(ms)
    ax2.set_xlim(-0.35, 4.45)
    ax2.set_ylim(0.95, 4.15)
    ax2.set_xlabel("Number of independent rollouts $M$")
    ax2.set_ylabel("Mean prediction set size $|C(X)|$")
    ax2.set_title("(b) Marginalized Softmax vs. rollouts $M$\n(Qwen3.5-9B)", loc="left", pad=10)
    ax2.legend(loc="upper right", borderaxespad=0.3, handlelength=1.6, labelspacing=0.35)
    clean_axes(ax2, "y")

    save_fig(fig, "fig3_scores")


def make_fig4_scaling(data: dict) -> None:
    """Fig 4: (a) Parameter vs reasoning budget scaling (EN); (b) Calibration quantile q90 mechanism."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    budgets = ["0", "256", "512", "1024", "2048", "4096"]
    x = np.arange(len(budgets))
    x_labels = ["0", "256", "512", "1,024", "2,048", "4,096"]

    # --- Panel (a): Mean |C(X)| vs budget B across all 4 models (Marginalized Softmax, EN) ---
    ref_27b_b0 = data["exp3"]["27B"]["en"]["0"]["by_alpha"]["0.10"]["single_nll"]["mean_set_size"]
    ax1.axhline(ref_27b_b0, color="#9CA3AF", linestyle=":", linewidth=1.05, zorder=1)
    ax1.text(3.35, ref_27b_b0 + 0.16, f"27B non-thinking ({ref_27b_b0:.2f})",
             color="#6B7280", fontsize=7.9, va="bottom", ha="left")

    specs = [
        ("0.8B", SLATE, 0.0),
        ("4B", AMBER, 0.08),
        ("9B", CORAL, 0.0),
        ("27B", NAVY, -0.08),
    ]
    for m, col, dy in specs:
        vals = []
        for b in budgets:
            entry = data["exp3"][m]["en"][b]
            if m == "9B" and b != "0":
                metrics = entry["marg_nll_m8"]["by_alpha"]["0.10"]
            else:
                metrics = entry["by_alpha"]["0.10"]["marg_nll"]
            vals.append(metrics["mean_set_size"])
        ax1.plot(
            x, vals, color=col, linewidth=2.1, marker="o", markersize=5.5,
            markeredgecolor="white", markeredgewidth=0.9, zorder=4
        )
        ax1.text(
            x[-1] + 0.14, vals[-1] + dy, f"{m} ({vals[-1]:.2f})",
            color=col, fontsize=8.3, fontweight="semibold", va="center", ha="left"
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlim(-0.22, 6.22)
    ax1.set_ylim(0.7, 8.2)
    ax1.set_xlabel("Reasoning token budget $B$")
    ax1.set_ylabel("Mean prediction set size $|C(X)|$")
    ax1.set_title("(a) Model scale vs. reasoning budget (English)", loc="left", pad=10)
    clean_axes(ax1, "y")

    # --- Panel (b): Calibration quantile q_{0.90} across B (9B EN), clean Fig 3(b) style ---
    uturn = data["discoveries"]["A_uturn_mechanism"]["9B"]
    q_single = [uturn[b]["q90_single_nll"] for b in budgets]
    q_marg = [uturn["0"]["q90_marg_nll"]] + [
        data["exp3"]["9B"]["en"][b]["marg_nll_m8"]["q90"] for b in budgets[1:]
    ]

    ax2.plot(
        x, q_single, color=CORAL, linewidth=2.3, marker="o", markersize=6.0,
        markeredgecolor="white", markeredgewidth=1.0, label="Single-Pass LAC", zorder=4
    )
    ax2.plot(
        x, q_marg, color=NAVY, linewidth=2.3, marker="o", markersize=6.0,
        markeredgecolor="white", markeredgewidth=1.0, label="Marginalized Softmax", zorder=5
    )

    for i, (qs, qm) in enumerate(zip(q_single, q_marg)):
        if i == 0:
            ax2.annotate(f"{qs:.2f}", (x[i], qs), xytext=(0, 9), textcoords="offset points",
                         ha="center", va="bottom", fontsize=8.2, color=INK, fontweight="bold")
        else:
            dx_s = -10 if i == 4 else 0
            ax2.annotate(f"{qs:.2f}", (x[i], qs), xytext=(dx_s, 9), textcoords="offset points",
                         ha="center", va="bottom", fontsize=8.2, color=CORAL, fontweight="bold")
            ax2.annotate(f"{qm:.2f}", (x[i], qm), xytext=(0, -14), textcoords="offset points",
                         ha="center", va="top", fontsize=8.2, color=NAVY, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlim(-0.35, 5.45)
    ax2.set_ylim(1.2, 9.6)
    ax2.set_xlabel("Reasoning token budget $B$")
    ax2.set_ylabel("90% calibration quantile $\\hat q_{0.90}$")
    ax2.set_title("(b) Calibration quantile $\\hat q_{0.90}$ vs. budget (9B)", loc="left", pad=10)
    ax2.legend(loc="upper left", borderaxespad=0.35, handlelength=1.6, labelspacing=0.35)
    clean_axes(ax2, "y")

    save_fig(fig, "fig4_scaling")


def make_fig5_mondrian(data: dict) -> None:
    """Fig 5: (a) 14-discipline coverage dumbbell (9B); (b) Completion-status coverage (27B)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 4.25), gridspec_kw={"width_ratios": [1.24, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    # --- Panel (a): Horizontal dumbbell across 14 disciplines on 9B EN ---
    per_g = data["exp4"]["disciplines_balanced_2800_b4096_alpha10"]["9B"]["marg_nll"]["per_group"]
    order = sorted(per_g.keys(), key=lambda k: per_g[k]["global_cov"])
    y = np.arange(len(order))

    pretty = {
        "computer science": "Computer sci.",
        "biology": "Biology",
        "business": "Business",
        "chemistry": "Chemistry",
        "economics": "Economics",
        "engineering": "Engineering",
        "health": "Health",
        "history": "History",
        "law": "Law",
        "math": "Mathematics",
        "other": "Other",
        "philosophy": "Philosophy",
        "physics": "Physics",
        "psychology": "Psychology",
    }

    g_covs = [per_g[k]["global_cov"] * 100.0 for k in order]
    m_covs = [per_g[k]["mondrian_cov"] * 100.0 for k in order]

    ax1.axvline(90.0, color="#9CA3AF", linestyle=":", linewidth=1.0, zorder=1)

    for i, (gc, mc) in enumerate(zip(g_covs, m_covs)):
        ax1.plot([gc, mc], [i, i], color="#CBD5E1", linewidth=1.6, zorder=2)

    ax1.scatter(g_covs, y, color=CORAL, s=44, edgecolor="white", linewidth=0.8,
                label="Global split CP", zorder=4)
    ax1.scatter(m_covs, y, color=NAVY, s=44, edgecolor="white", linewidth=0.8,
                label="Mondrian CP", zorder=5)

    # Clean non-overlapping labels on global dots
    for i, gc in enumerate(g_covs):
        if gc < 89.5:
            ax1.text(gc - 0.85, i, f"{gc:.1f}%", va="center", ha="right",
                     fontsize=7.6, color=CORAL, fontweight="bold")
        elif gc >= 90.5:
            ax1.text(gc + 0.85, i, f"{gc:.1f}%", va="center", ha="left",
                     fontsize=7.6, color=CORAL, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels([pretty.get(k, k.title()) for k in order], fontsize=8.4)
    ax1.set_xlim(71.5, 104.0)
    ax1.set_ylim(-0.7, len(order) - 0.3)
    ax1.set_xlabel("Empirical coverage (%)")
    ax1.set_title("(a) Discipline coverage (Qwen3.5-9B, English)", loc="left", pad=10)
    ax1.legend(loc="lower right", borderaxespad=0.35, handletextpad=0.35, markerscale=0.95)
    clean_axes(ax1, "x")

    # --- Panel (b): Completion status coverage on 27B EN ---
    c27 = data["exp4"]["completion_status_b4096_alpha10"]["27B"]["en"]["marg_mondrian_3group"]["per_group"]
    strata = ["all_finished", "mixed_truncated", "all_truncated"]
    s_labels = ["All finished\n($n = 2{,}154$)", "Mixed\n($n = 998$)", "All truncated\n($n = 642$)"]
    x2 = np.arange(len(strata))
    g2 = [c27[s]["global_cov"] * 100.0 for s in strata]
    m2 = [c27[s]["mondrian_cov"] * 100.0 for s in strata]

    ax2.axhline(90.0, color="#9CA3AF", linestyle=":", linewidth=1.0, zorder=1)
    w = 0.34
    ax2.bar(x2 - w / 2, g2, width=w, color=CORAL, alpha=0.90, label="Global split CP", zorder=3)
    ax2.bar(x2 + w / 2, m2, width=w, color=NAVY, alpha=0.92, label="Mondrian CP", zorder=3)

    for i, (gv, mv) in enumerate(zip(g2, m2)):
        ax2.text(x2[i] - w / 2, gv + 0.65, f"{gv:.1f}%", ha="center", va="bottom",
                 fontsize=8.2, color=CORAL, fontweight="bold")
        ax2.text(x2[i] + w / 2, mv + 0.65, f"{mv:.1f}%", ha="center", va="bottom",
                 fontsize=8.2, color=NAVY, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_labels, fontsize=8.4)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(72, 102.5)
    ax2.set_ylabel("Empirical coverage (%)")
    ax2.set_title("(b) Trace completion status (Qwen3.5-27B)", loc="left", pad=10)
    ax2.legend(loc="upper right", borderaxespad=0.35, handlelength=1.2)
    clean_axes(ax2, "y")

    save_fig(fig, "fig5_mondrian")


def make_fig6_contagion(data: dict) -> None:
    """Fig 6: (a) Paired Armenian tax decomposition; (b) Core STEM tax before/after 2-group Mondrian."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.0, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28)

    models = ["4B", "9B", "27B"]
    m_labels = ["Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.5-27B"]
    x = np.arange(len(models))
    qc = data["quantile_contagion"]["by_model"]

    # --- Panel (a): Stacked decomposition of paired Armenian tax ---
    local_vals = [qc[m]["local_sharpness_shift"] for m in models]
    contag_vals = [qc[m]["quantile_contagion"] for m in models]
    total_vals = [qc[m]["total_tax"] for m in models]
    pcts = [qc[m]["quantile_contagion_pct"] for m in models]

    w1 = 0.48
    ax1.bar(x, local_vals, width=w1, color=TEAL, alpha=0.92, label="Local sharpness shift", zorder=3)
    ax1.bar(x, contag_vals, width=w1, bottom=local_vals, color=CORAL, alpha=0.90,
            label="Global quantile contagion", zorder=3)

    for i, (lv, cv, tv, pct) in enumerate(zip(local_vals, contag_vals, total_vals, pcts)):
        ax1.text(x[i], tv + 0.04, f"+{tv:.2f} ({pct:.0f}%)", ha="center", va="bottom",
                 fontsize=8.4, color=INK, fontweight="bold")
        if cv >= 0.25:
            ax1.text(x[i], lv + cv / 2, f"+{cv:.2f}", ha="center", va="center",
                     fontsize=8.1, color="white", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(m_labels)
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(0, 1.72)
    ax1.set_ylabel("Paired set-size gap $\\bar\\Delta$ (options)")
    ax1.set_title("(a) Decomposition of English\u2013Armenian gap", loc="left", pad=10)
    ax1.legend(loc="upper right", borderaxespad=0.35, handlelength=1.2)
    clean_axes(ax1, "y")

    # --- Panel (b): Core STEM set-size gap before vs after 2-group Mondrian ---
    glob_stem = [qc[m]["mondrian_2group"]["CoreSTEM"]["global_tax"] for m in models]
    mond_stem = [qc[m]["mondrian_2group"]["CoreSTEM"]["mondrian_tax"] for m in models]

    w2 = 0.34
    ax2.bar(x - w2 / 2, glob_stem, width=w2, color=CORAL, alpha=0.90, label="Global split CP", zorder=3)
    ax2.bar(x + w2 / 2, mond_stem, width=w2, color=NAVY, alpha=0.92, label="2-group Mondrian CP", zorder=3)

    for i, (gv, mv) in enumerate(zip(glob_stem, mond_stem)):
        ax2.text(x[i] - w2 / 2, gv + 0.025, f"+{gv:.2f}", ha="center", va="bottom",
                 fontsize=8.3, color=CORAL, fontweight="bold")
        ax2.text(x[i] + w2 / 2, mv + 0.025, f"+{mv:.2f}", ha="center", va="bottom",
                 fontsize=8.3, color=NAVY, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel("Core STEM set-size gap $\\bar\\Delta$ (options)")
    ax2.set_title("(b) Core STEM gap: global vs. Mondrian ($n = 375$)", loc="left", pad=10)
    ax2.legend(loc="upper right", borderaxespad=0.35, handlelength=1.2)
    clean_axes(ax2, "y")

    save_fig(fig, "fig6_contagion")


def main() -> None:
    apply_editorial_style()
    with open(RESULTS_JSON, encoding="utf-8") as f:
        data = json.load(f)
    cache = np.load(CACHE_NPZ, allow_pickle=True)
    make_fig2_validity(data, cache)
    make_fig3_scores(data)
    make_fig4_scaling(data)
    make_fig5_mondrian(data)
    make_fig6_contagion(data)


if __name__ == "__main__":
    main()
