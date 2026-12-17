# Analysis, Plot Cache & Report Reproduction Guide (`analysis/`)

This directory contains the **self-contained, portable CPU codebase** that produces every single number, table, and figure in [`writing/full_experimental_report/conformal_reasoning_report.pdf`](../writing/full_experimental_report/conformal_reasoning_report.pdf) and [`presentation.pdf`](../writing/full_experimental_report/presentation.pdf).

All scripts use repository-relative paths (`Path(__file__).resolve().parent.parent`)—no GPU and no cluster paths are required.

---

## 1. Quick Reproduction (CPU, ~1 minute total)

### Dependencies
Python $\ge 3.10$ with:
```bash
pip install numpy scipy pyarrow pandas matplotlib
```

### Commands
```bash
# 1. Recompute all 5 experiments + Quantile Contagion from data/parquets/ (~65s on CPU)
#    Writes: analysis/analysis_results.json and analysis/plot_cache.npz
python analysis/run_full_analysis.py

#    (Optional fast mode: recompute only Quantile Contagion in ~11s)
python analysis/run_full_analysis.py --only-contagion

# 2. Regenerate all 8 publication figures (vector PDF + 220-DPI PNG, ~15s)
#    Writes: writing/full_experimental_report/figures/fig1..fig8.{pdf,png}
python analysis/make_report_figures.py
```

---

## 2. Code Modules

| File | Role |
| :--- | :--- |
| `conformal.py` | Core conformal prediction primitives: valid-option masked `softmax_over_valid` / `log_softmax_over_valid`, underflow-safe `scores_lac_nll` ($-\log \hat{p}$) and `scores_marginalized_nll` ($-\operatorname{logsumexp}_m(\log \hat{p}^{(m)}) + \log M$), deterministic & randomized `scores_aps`, `probs_hard_voting`, exact finite-sample `split_cp_quantile`, `predict_sets`, `evaluate_naive_thresholding`, `monte_carlo_split_cp`, `mondrian_split_cp`, and `theoretical_beta_pdf`. |
| `run_full_analysis.py` | Loads all 8 Parquets from `data/parquets/` and `data/splits_manifest.json`, runs 1,000-split Monte Carlo Split CP / Mondrian CP, 10-fold paired EN $\leftrightarrow$ HY cross-conformal analysis (`paired994` + `clean992`), bootstrap 95% CIs, Wilcoxon signed-rank tests, and Quantile Contagion decomposition. Saves `analysis_results.json` and `plot_cache.npz`. |
| `make_report_figures.py` | Generates all 8 publication figures (`fig1`–`fig8`) in both vector `.pdf` (for LaTeX) and 220-DPI `.png` (for quick inspection/GitHub) using an Okabe-Ito colorblind-safe palette. |

---

## 3. Exact Traceability: Report Tables & Figures $\leftrightarrow$ Data Keys

Every numerical value cited in `conformal_reasoning_report.pdf` maps verbatim to `analysis/analysis_results.json` and `analysis/plot_cache.npz`:

| Report Element | Script Function | Exact `analysis_results.json` Key / `plot_cache.npz` Array |
| :--- | :--- | :--- |
| **Table 1** (Extraction Health & Underflow Audit) | `run_full_analysis.py` §0 | `health_audit[model][lang]` |
| **Figure 1** & **Table 2** (Exp. 1: Beta/Beta-Binomial Bounds & Naive Collapse) | `make_fig1()` | `exp1.ncal_sweep_qwen35_9b_en_b4096_alpha10`, `exp1.naive_collapse`; NPZ: `exp1_cov_marg_ncal{50,200,1000,3000}` |
| **Figure 2** & **Table 3** (Exp. 2: Score Degeneracy, Ties & $M=1\to 16$ Saturation) | `make_fig2()` | `exp2.score_comparison_b4096_alpha10`, `exp2.rollout_saturation_qwen35_9b_b4096_alpha10`; NPZ: `exp2_9b_{en,hy}_*` |
| **Figure 3** & **Table 4** (Exp. 3: Parameter vs. Reasoning Scaling, $\alpha \in \{0.05, 0.10, 0.20\}$) | `make_fig3()` | `exp3[model][lang][budget]` |
| **Figure 4** & **Table 5** (Exp. 4: 14-Discipline & 3-Stratum Completion Mondrian CP) | `make_fig4()` | `exp4.disciplines_balanced_2800_b4096_alpha10`, `exp4.completion_status_b4096_alpha10` |
| **Figure 5** & **Table 6** (Exp. 5a–c: Domain, Budget & Leakage-Free Language Shifts) | `make_fig5()` | `exp5_shifts.{domain_shift, budget_shift, language_shift}` |
| **Figure 6**, **Table 7** & **Table 8** (Matched `paired994` EN $\leftrightarrow$ HY Tax, Geometry & Disciplines) | `make_fig6()` | `exp5_paired_en_hy.{by_model_budget, by_discipline_9b_27b, clean992_sensitivity}`; NPZ: `paired_{delta,szen,szhy,jaccard,tokdiff}_{model}_b4096` |
| **Figure 7** (`fig8_quantile_contagion`) & **Table 9** (Quantile Contagion & 2-Group Mondrian Cure) | `make_fig8()` | `quantile_contagion.by_model[model]` |
| **Figure 8** (`fig7_discoveries`) (Discoveries A: U-Turn, B: English-Pivot Tax, C: Singleton Gate) | `make_fig7()` | `discoveries.{A_uturn_mechanism, B_english_pivot_tax, C_selective_abstention}`; NPZ: `disca_9b_*` |
| **Table 10** (Appendix Provenance) | `data/full_sweep_manifest.json` | Exact Slurm job IDs, seeds, penalties & manifest SHA-256 |

---

## 4. Contents of `plot_cache.npz` (84 Arrays, 464 KB)

`analysis/plot_cache.npz` caches the raw 1,000-split Monte Carlo vectors and 994-item paired vectors needed for histogram/density plots without re-running MC loops:

- `exp1_{cov,sz}_{marg,single}_ncal{50,200,1000,3000}` (`float64[1000]`): 1,000 empirical split coverages and mean set sizes on `Qwen3.5-9B` EN ($B=4096$, $\alpha=0.10$).
- `exp2_9b_{en,hy}_{score_name}_{cov,sz}` (`float64[1000]`): 1,000-split distributions across all 8 score variants on `Qwen3.5-9B` EN & HY.
- `paired_{delta,szen,szhy}_{0.8B,4B,9B,27B}_b4096` (`int64[994]`): Exact item-level out-of-fold conformal set sizes $|C_{\mathrm{EN}}(X_i)|$, $|C_{\mathrm{HY}}(X_i)|$, and paired differences $\Delta_i = |C_{\mathrm{HY}}| - |C_{\mathrm{EN}}|$ on `paired994`.
- `paired_{jaccard,tokdiff}_{0.8B,4B,9B,27B}_b4096` (`float64[994]`): Item-level Jaccard overlap $J(C_{\mathrm{EN}}, C_{\mathrm{HY}})$ and thinking-token overhead $L_{\mathrm{HY}} - L_{\mathrm{EN}}$.
- `disca_9b_{s,m}nll_{all,err}_b{0,1024,2048,4096}` (`float64`): Per-item NLL score distributions (overall and restricted to errors) used to verify the Single-Pass U-Turn tail mechanism.

---

## 5. Upstream GPU Inference Pipeline (`pipeline/`)

For complete end-to-end provenance, [`pipeline/`](../pipeline/) includes the exact scripts used on H100 GPUs to prepare the splits, extract raw log-probabilities via `vLLM 0.26.0`, and validate/export the Parquets:

- `data_prep.py` & `build_splits_manifest.py` — Downloads `TIGER-Lab/MMLU-Pro` and `Metric-AI/mmlu-pro-hy-test`, reconciles option order, tags errata IDs, and freezes `splits_manifest.json`.
- `prompts.py` — Exact EN/HY prompt templates, BPE-safe `answer_cue = "Answer:"`, and soft-closing cue text.
- `extract_vllm.py` — Generates $M$ independent $B_{\max}=4096$ thinking traces and extracts forced-prefix option log-probs across all 6 budgets via batched prefills (asserting `repetition_penalty = 1.0` during scoring).
- `export_parquet.py` & `merge_and_validate.py` — Exports `zstd` Parquets, merges sharded `27B` runs, and asserts exact `question_id` set equality, zero NaNs, and high option probability mass.
