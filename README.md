# Conformal Prediction & Uncertainty Quantification in Reasoning LLMs

**Yerevan State University · M.Sc. in Applied Statistics and Data Science**  
*Authors:* Boris Martirosyan, Artashes Mkrtchyan, Anahit Yeghiazaryan  
*Instructor:* Dr. Michael Poghosyan

This repository hosts the validated multi-rollout LLM inference datasets (Parquet), leakage-locked split manifests, CPU conformal analysis code, and LaTeX writing for our Applied Statistics group project studying **Parameter Scaling vs. Test-Time Reasoning Scaling** on 10-choice MMLU-Pro (English) and ArmBench-LLM (Armenian).

---

## Repository Structure

```text
CP-Project/
├── README.md                              # Project overview (this file)
├── data/
│   ├── DATA_README.md                     # Complete data dictionary, schema, splits & Python quickstart
│   ├── splits_manifest.json               # Frozen SHA-256 leakage-locked question_id manifest
│   ├── full_sweep_manifest.json           # Model, hyperparameter & compute provenance manifest
│   └── parquets/                          # 8 validated inference Parquets (~39 MB total, 976,752 rows)
├── analysis/
│   ├── conformal.py                       # Split CP, Mondrian CP, LAC/NLL, APS, Hard Vote, Marginalized Softmax
│   ├── run_full_analysis.py               # Reproducible 5-part + Quantile Contagion statistical pipeline
│   ├── make_report_figures.py             # Generates all 8 publication vector figures
│   └── analysis_results.json              # Machine-readable archive of all reported numbers
└── writing/
    ├── team_draft/                        # Overleaf-ready main submission LaTeX (main.tex, references.bib, media/)
    └── full_experimental_report/          # Full 19-page experimental report, 13-slide 16:9 deck, speaker notes & figures
```

---

## Quick Overview of the Inference Data

All 8 inference Parquets under `data/parquets/` store **raw per-rollout, per-budget next-token log-probabilities** across all 10 option letters (`A`–`J`) for four scales of `Qwen/Qwen3.5` (`0.8B`, `4B`, `9B`, `27B`) across six thinking budgets $B \in \{0, 256, 512, 1024, 2048, 4096\}$:

- **English (`en`, $N = 3{,}794$):** Disjoint union of `en_eval_nonpaired_2800` (exact 200 items per discipline × 14 MMLU-Pro disciplines) and `en_paired_994` (1-to-1 option-aligned English counterparts of Armenian).
- **Armenian (`hy`, $N = 994$):** All 994 clean 10-choice items from `Metric-AI/mmlu-pro-hy-test`.
- **Zero GPU re-runs required:** Because every rollout's raw `float64[10]` log-probability vector is saved, every conformal score (`LAC`, `-log p`, deterministic/randomized `APS`, deterministic/randomized `Hard M-Voting`, `Marginalized Softmax`, and $M$-rollout ablations) runs on CPU in seconds.

See [`data/DATA_README.md`](data/DATA_README.md) for the full column schema, option-masking rules, leakage locks, and ready-to-run Python loading examples.

---

## Writing Artifacts

- **Team Overleaf Draft (`writing/team_draft/`):** Ready to upload directly to Overleaf (`main.tex`, `references.bib`, `media/figure1.png`). Includes Sections 1–2.2 plus the style-matched theory additions (Sections 2.3–2.5: Beta coverage law, Mondrian CP, and score functions).
- **Full Experimental Report (`writing/full_experimental_report/conformal_reasoning_report.pdf`):** Complete 19-page experimental report with all 8 vector PDF figures and 10 tables covering Experiments 1–5, the matched `paired994` EN ↔ HY study, the **Quantile Contagion** decomposition & 2-group Mondrian cure, and operational discoveries.
- **Presentation (`writing/full_experimental_report/presentation.pdf` + `speaker_notes.md`):** 13-slide widescreen (16:9) deck with a timed ~17-minute script and Q&A cheat sheet.
