# Conformal Prediction & Uncertainty Quantification in Reasoning LLMs

**Yerevan State University · M.Sc. in Applied Statistics and Data Science**  
*Authors:* Boris Martirosyan, Artashes Mkrtchyan, Anahit Yeghiazaryan  
*Instructor:* Dr. Michael Poghosyan

This repository hosts the complete, reproducible data, code, figures, and LaTeX writing underlying our Applied Statistics group project and experimental report ([`conformal_reasoning_report.pdf`](writing/full_experimental_report/conformal_reasoning_report.pdf)), studying **Parameter Scaling vs. Test-Time Reasoning Scaling** on 10-choice MMLU-Pro (English) and ArmBench-LLM (Armenian).

---

## Course submission

Read the [final project manuscript](writing/team_draft/main.pdf). Its [LaTeX source](writing/team_draft/main.tex), bibliography, and figures are in the same directory. To rebuild the manuscript, run `latexmk -pdf main.tex` from `writing/team_draft/` with pdfLaTeX and Biber installed.

## Repository Structure

```text
CP-Project/
├── README.md                                  # Project overview & quickstart (this file)
├── data/
│   ├── DATA_README.md                         # Complete data dictionary (Parquets + JSONL splits + Python quickstart)
│   ├── splits_manifest.json                   # Frozen SHA-256 leakage-locked question_id manifest
│   ├── full_sweep_manifest.json               # Model, Slurm job & hyperparameter provenance manifest
│   ├── splits/                                # Underlying frozen JSONL question datasets (EN 3,794, HY 994, dev50)
│   └── parquets/                              # 8 validated inference Parquets (~39 MB total, 976,752 scored rows)
├── analysis/
│   ├── ANALYSIS_README.md                     # Exact Table/Figure -> JSON/NPZ traceability & reproduction guide
│   ├── conformal.py                           # Split CP, Mondrian CP, LAC/NLL, APS, Hard Vote, Marginalized Softmax
│   ├── run_full_analysis.py                   # Portable CPU script regenerating analysis_results.json + plot_cache.npz
│   ├── make_report_figures.py                 # Portable script regenerating all 8 figures (PDF + PNG)
│   ├── analysis_results.json                  # Machine-readable archive of every reported metric
│   └── plot_cache.npz                         # Cached 1,000-split MC & paired994 arrays for instant plotting
├── pipeline/                                  # Upstream H100 GPU vLLM inference, data prep & validation scripts
│   ├── data_prep.py
│   ├── build_splits_manifest.py
│   ├── prompts.py
│   ├── extract_vllm.py
│   ├── export_parquet.py
│   └── merge_and_validate.py
└── writing/
    ├── team_draft/                            # Overleaf-ready main submission LaTeX (main.tex, references.bib, media/)
    └── full_experimental_report/              # 19-page report (.tex/.pdf), 13-slide deck (.tex/.pdf), speaker notes & figures
        ├── FIGURES_README.md                  # Inline visual preview gallery of all 8 plots
        ├── conformal_reasoning_report.pdf
        ├── conformal_reasoning_report.tex
        ├── presentation.pdf
        ├── presentation.tex
        ├── speaker_notes.md
        └── figures/                           # All 8 figures in both vector .pdf and 220-DPI .png
```

---

## Reproduce Every Metric & Figure Locally (CPU Only, ~1 Min)

All analysis and plotting scripts under `analysis/` use portable repository-relative paths—no GPU is needed:

```bash
pip install numpy scipy pyarrow pandas matplotlib

# Regenerate analysis/analysis_results.json and analysis/plot_cache.npz from data/parquets/ (~65s)
python analysis/run_full_analysis.py

# Regenerate all 8 vector PDF + high-DPI PNG plots into writing/full_experimental_report/figures/ (~15s)
python analysis/make_report_figures.py
```

---

## Documentation Links

- **Inference Parquets & Question Splits:** [`data/DATA_README.md`](data/DATA_README.md)
- **Analysis Code, `analysis_results.json` & `plot_cache.npz` Map:** [`analysis/ANALYSIS_README.md`](analysis/ANALYSIS_README.md)
- **Inline Visual Gallery of All 8 Plots:** [`writing/full_experimental_report/FIGURES_README.md`](writing/full_experimental_report/FIGURES_README.md)
- **Full 19-Page Experimental Report:** [`writing/full_experimental_report/conformal_reasoning_report.pdf`](writing/full_experimental_report/conformal_reasoning_report.pdf)
- **13-Slide Presentation & 17-Min Speaker Guide:** [`presentation.pdf`](writing/full_experimental_report/presentation.pdf) & [`speaker_notes.md`](writing/full_experimental_report/speaker_notes.md)
- **Final manuscript:** [PDF](writing/team_draft/main.pdf) and [LaTeX source](writing/team_draft/main.tex)
