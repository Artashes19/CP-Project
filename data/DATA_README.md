# Inference Data Documentation (`data/`)

This document describes the exact structure, column semantics, split definitions, extraction protocol, and numerical conventions for all inference datasets in `data/parquets/`.

---

## 1. File Inventory

All 8 Parquet files (`zstd`-compressed, zero NaNs) are verified against the frozen split manifest (`data/splits_manifest.json`, SHA-256 `bc8d03ac7388ee3658b4820f900448ea18c26a62af187ab596a4ded98bc38547`).

Each item has:
- **1 deterministic row** at $B = 0$ (`enable_thinking=False`, `rollout_idx = 0`), plus
- **$M$ independent rollout rows** at each of the 5 thinking budgets $B \in \{256, 512, 1024, 2048, 4096\}$ (`enable_thinking=True`, `rollout_idx = 0..M-1`), sliced from the same $B_{\max} = 4096$ reasoning trajectories via batched prefills.

Thus, each file contains exactly $N \times (1 + 5M)$ rows:

| File (`data/parquets/`) | HF Model ID | Lang | Items ($N$) | Rollouts ($M$) | Total Rows | Size | Gen. / Score `rep_pen` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `predictions_Qwen3p5-0p8B_en.parquet` | `Qwen/Qwen3.5-0.8B` | `en` | 3,794 | 8 | 155,554 | 6.91 MB | `1.05` / `1.00` |
| `predictions_Qwen3p5-0p8B_hy.parquet` | `Qwen/Qwen3.5-0.8B` | `hy` | 994 | 8 | 40,754 | 2.01 MB | `1.05` / `1.00` |
| `predictions_Qwen3p5-4B_en.parquet` | `Qwen/Qwen3.5-4B` | `en` | 3,794 | 8 | 155,554 | 6.05 MB | `1.00` / `1.00` |
| `predictions_Qwen3p5-4B_hy.parquet` | `Qwen/Qwen3.5-4B` | `hy` | 994 | 8 | 40,754 | 1.94 MB | `1.00` / `1.00` |
| `predictions_Qwen3p5-9B_en.parquet` | `Qwen/Qwen3.5-9B` | `en` | 3,794 | 16 | 307,314 | 11.84 MB | `1.00` / `1.00` |
| `predictions_Qwen3p5-9B_hy.parquet` | `Qwen/Qwen3.5-9B` | `hy` | 994 | 16 | 80,514 | 3.50 MB | `1.00` / `1.00` |
| `predictions_Qwen3p5-27B_en.parquet` | `Qwen/Qwen3.5-27B` | `en` | 3,794 | 8 | 155,554 | 5.74 MB | `1.00` / `1.00` |
| `predictions_Qwen3p5-27B_hy.parquet` | `Qwen/Qwen3.5-27B` | `hy` | 994 | 8 | 40,754 | 1.90 MB | `1.00` / `1.00` |

**Total:** 976,752 scored `(item, budget, rollout)` rows (~39.9 MB on disk).

---

## 2. Exact Parquet Schema (21 Columns)

Every Parquet file shares the exact same Arrow schema:

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `question_id` | `int64` | Canonical MMLU-Pro integer question ID. **Primary join key** between English and Armenian paired items (`en_paired_994` $\leftrightarrow$ `hy_eval_994`). |
| `item_id` | `string` | String identifier (`en_<question_id>` or `hy_<question_id>`). |
| `lang` | `string` | Prompt language: `"en"` or `"hy"`. |
| `discipline` | `string` | One of the 14 MMLU-Pro academic disciplines (`biology`, `business`, `chemistry`, `computer science`, `economics`, `engineering`, `health`, `history`, `law`, `math`, `other`, `philosophy`, `physics`, `psychology`). |
| `num_options` | `int32` | Number of valid multiple-choice options $K_i \in [4, 10]$ for this question (mean $\approx 9.44$). **Always mask indices `>= num_options` before normalizing!** |
| `true_label` | `int32` | Ground-truth option index in `0..num_options-1` (`0 = A, 1 = B, ..., 9 = J`). |
| `model_id` | `string` | Hugging Face model identifier (e.g. `"Qwen/Qwen3.5-9B"`). |
| `seed` | `int32` | Deterministic per-`(base_seed, question_id, rollout_idx)` SHA-256 derived seed (makes sharded runs order-invariant). |
| `budget` | `int32` | Reasoning token cap $B \in \{0, 256, 512, 1024, 2048, 4096\}$. |
| `rollout_idx` | `int32` | Rollout index `0` at $B = 0$, or `0..M-1` at $B > 0$. |
| `thinking_tokens` | `int32` | Total generated tokens inside `<think>...</think>` for the full $B_{\max} = 4096$ trace (`0` at $B = 0$). |
| `effective_thinking_tokens` | `int32` | Realized thinking tokens at this budget: $\min(\texttt{thinking\_tokens}, B)$. |
| `hit_cap_bmax` | `bool` | Whether the full trace hit $B_{\max} = 4096$ without naturally emitting `</think>`. |
| `hit_cap_4096` | `bool` | Alias for hitting the 4,096 token cap without natural termination. |
| `truncated_at_budget` | `bool` | Whether the trace was truncated at this specific budget $B$ (i.e., `thinking_tokens >= B` without natural close before $B$), triggering the soft-closing cue. |
| `loop_flag` | `bool` | Degenerate repetition-loop detector on the full trace (`unique_4gram_ratio_last200 < 0.20` while hitting cap). |
| `unique_4gram_ratio_last200` | `float32` | Ratio of unique 4-grams in the last 200 thinking tokens (lower = more repetitive). |
| `freeform_pred` | `int32` | Parsed answer letter (`0..9`) from the model's unforced post-`</think>` completion (`-1` if unparsed). Used for forced-prefix extraction sanity checks (`94.3–99.8%` agreement). |
| `trace_lang` | `string` | Heuristic script classifier of the `<think>` trace: `"en"` (Latin-dominant), `"hy"` (Armenian-dominant), `"mixed"` (Latin + inline Armenian script), `"other"`, or `"none"` (at $B=0$). |
| `option_logprobs` | `fixed_size_list<double>[10]` | Raw next-token log-probabilities for the 10 space-prefixed option tokens (`" A"` through `" J"`) immediately following `"Answer:"`. Stored in `float64` to avoid underflow. |
| `option_mass_total` | `float32` | Total raw softmax probability mass summed across the valid option tokens (`0..num_options-1`) before renormalization. Median is `0.9927–1.0000` across all 8 files. |

---

## 3. Splits, Leakage Locks & EN $\leftrightarrow$ HY Reconciliation (`splits_manifest.json`)

The frozen manifest `data/splits_manifest.json` enforces strict non-overlapping sets of `question_id`:

1. **`dev50` ($N = 50$):** Used exclusively during pre-sweep prompt & tokenizer verification (locking `answer_cue = "Answer:"`, space-prefixed option tokens `" A".." J"`, and `0.8B` generation `repetition_penalty = 1.05`). **Permanently excluded** from all Parquets.
2. **`en_eval_nonpaired_2800` ($N = 2{,}800$):** Exactly **200 questions per discipline** across all 14 MMLU-Pro disciplines. Strictly **100% disjoint** from `hy_eval_994` (`en_paired_994`).
   - Use this split for **balanced 14-discipline Mondrian CP** (Exp. 4) and **leakage-free EN $\to$ HY language-shift calibration** (Exp. 5c).
3. **`en_paired_994` & `hy_eval_994` ($N = 994$):** Exact 1-to-1 matched English and Armenian versions of the same 994 questions from `Metric-AI/mmlu-pro-hy-test`.
   - **Option-order reconciliation:** During data auditing, 11 items (`question_ids` listed in `splits_manifest.json`) were found to have permuted option order relative to `TIGER-Lab/MMLU-Pro`. `en_paired_994` uses the exact English columns from `Metric-AI/mmlu-pro-hy-test` so all 994 pairs share identical `(question_id, discipline, num_options, true_label)`.
   - **Upstream label errata (`clean992` sensitivity check):** Two items (`question_id` `6252` and `6491`) have upstream label discrepancies vs. `TIGER-Lab/MMLU-Pro`. They are tagged under `paired_en_hy_reconciliation.upstream_label_errata_qids` so every paired statistic can be verified on both all 994 items and the clean 992 subset.
   - **Low-sample HY disciplines:** `history` ($n = 29$) and `computer science` ($n = 33$) have $n_g < 40$ in Armenian; report bootstrap CIs when slicing HY by discipline.
4. **`en_eval_combined_3794` ($N = 3{,}794$):** Disjoint union `en_eval_nonpaired_2800` $\cup$ `en_paired_994` (what is stored inside every `*_en.parquet` file).

---

## 4. Important Implementation Rules When Analyzing These Files

1. **Always mask invalid options before normalizing:** MMLU-Pro questions have $K_i \in [4, 10]$ valid options. Indices $k \ge \texttt{num\_options}$ must be set to $-\infty$ (in log-space) or $0$ (in probability space) prior to softmax/log-softmax normalization and conformal set inclusion.
2. **Score in log-probability space (`-log p`), not `1 - p`:** On larger thinking models (`Qwen3.5-27B`), post-CoT wrong-answer probabilities reach $\log \hat{p}_y = -20.3$ ($p_y \approx 1.5 \times 10^{-9}$). Computing:
   - Single-Pass LAC as $-\log \hat{p}(y \mid x)$, and
   - Marginalized Softmax as $-\operatorname{logsumexp}_m(\log \hat{p}(y \mid x, Z^{(m)})) + \log M$
   is monotonically equivalent to $1 - \hat{p}$ while avoiding IEEE-754 `float64` saturation.
3. **Closed inequality for conformal sets:** Always use `score <= q_hat` (never `<`) with finite-sample order statistic $k = \lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$.
4. **Generation vs. Scoring Setup:** All thinking traces were sampled at $T = 0.6$, $\mathrm{top\_p} = 0.95$, $\mathrm{top\_k} = 20$ in `bfloat16` (`vLLM 0.26.0`, `--language-model-only`, `--enable-prefix-caching`). Only `Qwen3.5-0.8B` used `repetition_penalty = 1.05` during trace generation to prevent degenerate loops; **every forced-prefix scoring pass asserted `repetition_penalty = 1.0` and `presence_penalty = 0.0`**.

---

## 5. Python Quickstart

```python
import json
import numpy as np
import pyarrow.parquet as pq

# 1. Load a Parquet file (e.g., Qwen3.5-9B Armenian, N=994, M=16)
table = pq.read_table("data/parquets/predictions_Qwen3p5-9B_hy.parquet")
df = table.to_pandas()

# 2. Extract B=4096 rows and reshape raw log-probs to (N, M, 10)
sub = df[df["budget"] == 4096].sort_values(["question_id", "rollout_idx"])
n_items = sub["question_id"].nunique()
m_rollouts = sub["rollout_idx"].nunique()

logprobs = np.vstack(sub["option_logprobs"].to_numpy()).reshape(n_items, m_rollouts, 10)
meta = sub[sub["rollout_idx"] == 0].reset_index(drop=True)
num_options = meta["num_options"].to_numpy()
y_true = meta["true_label"].to_numpy()

# 3. Mask invalid option slots (>= num_options) and compute normalized probabilities
valid = np.arange(10)[None, None, :] < num_options[:, None, None]
masked_lp = np.where(valid, logprobs, -np.inf)
shifted = masked_lp - np.max(masked_lp, axis=-1, keepdims=True)
probs = np.where(valid, np.exp(shifted), 0.0)
probs /= probs.sum(axis=-1, keepdims=True)

# 4. Marginalized Softmax probabilities across M rollouts & top-1 accuracy
probs_marg = probs.mean(axis=1)  # shape (N, 10)
acc = (probs_marg.argmax(axis=1) == y_true).mean()
print(f"Qwen3.5-9B HY (B=4096, M={m_rollouts}) Marginalized Accuracy: {acc:.2%}")

# 5. Filter English Parquet into disjoint 2,800 vs. paired 994 splits
manifest = json.loads(open("data/splits_manifest.json").read())
nonpaired_ids = set(manifest["question_ids"]["en_eval_nonpaired_2800"])
paired_ids = set(manifest["question_ids"]["en_paired_994"])
errata_ids = set(manifest["paired_en_hy_reconciliation"]["upstream_label_errata_qids"])
```

For full Split CP, Mondrian CP, randomized APS, tie-broken voting, and underflow-safe log-space scoring helpers, import directly from [`analysis/conformal.py`](../analysis/conformal.py).

---

## 6. Underlying Question Datasets (`data/splits/`)

In addition to the 8 inference Parquets in `data/parquets/`, `data/splits/` includes the exact frozen JSONL question files fed into `vLLM` (with full question text, all option strings, ground-truth labels, and disciplines):

| File (`data/splits/`) | Items | Role | Size |
| :--- | :---: | :--- | :---: |
| `mmlu_pro_en_dev50.jsonl` | 50 | Prompt & tokenizer development slice (**permanently excluded** from all Parquets and evaluations). | 47 KB |
| `en_eval_nonpaired_2800.jsonl` | 2,800 | Balanced English evaluation pool (exact 200 items/discipline $\times$ 14 disciplines), 100% disjoint from Armenian. | 2.6 MB |
| `en_paired_994.jsonl` | 994 | Exact option-aligned English counterparts of `hy_eval_994.jsonl` (11 option-permuted items reconciled; 2 errata IDs tagged via `upstream_label_errata`). | 921 KB |
| `en_eval_combined_3794.jsonl` | 3,794 | Disjoint union `en_eval_nonpaired_2800` $\cup$ `en_paired_994` (evaluated in every `*_en.parquet`). | 3.5 MB |
| `hy_eval_994.jsonl` | 994 | All 994 clean 10-choice Armenian MMLU-Pro items from `Metric-AI/mmlu-pro-hy-test` (evaluated in every `*_hy.parquet`). | 1.4 MB |

### JSONL Record Schema
Each line is a JSON object with:
- `question_id` (`int`): Canonical join key matching `question_id` in all Parquets (exact 1-to-1 match between `en_paired_994.jsonl` and `hy_eval_994.jsonl`).
- `item_id` (`str`), `dataset` (`str`), `language` (`"en"`/`"hy"`), `category` (`str`, MMLU-Pro discipline), `src` (`str`, original benchmark source).
- `question` (`str`): Full question prompt text.
- `options` (`list[str]`): Ordered list of $K_i \in [4, 10]$ answer choices.
- `num_options` (`int`), `answer_index` (`int`, `0..num_options-1`), `answer_letter` (`"A".."J"`).
- `split_role` (`str`, EN splits only) and `upstream_label_errata` (`bool`, `en_paired_994.jsonl` only).

See [`analysis/ANALYSIS_README.md`](../analysis/ANALYSIS_README.md) for the exact mapping from these splits and Parquets to every table and figure in `conformal_reasoning_report.pdf`.

