# 15–20 Minute Presentation Guide & Speaker Notes

**Deck:** `report/presentation.pdf` (13 widescreen 16:9 slides)  
**Target Talk Length:** ~17 minutes (+ 3 minutes Q&A)  
**Core Story Track:** *From Post-CoT Overconfidence → Marginalized Softmax & Scaling Laws → The Matched Armenian Study & "Quantile Contagion" Climax*

*(Tip for group presentation: this naturally splits cleanly across **2 presenters** [Presenter 1: Slides 1–7, ~9.5 min; Presenter 2: Slides 8–13, ~8 min] or **3 presenters** [Act I: Slides 1–4, ~5 min; Act II: Slides 5–7, ~5 min; Acts III–IV: Slides 8–13, ~7.5 min].)*

---

## Slide-by-Slide Pacing & Talking Points

### Slide 1 — Title Slide *(0:30)*
- Hook the room immediately with the title question: *"Modern reasoning LLMs think for thousands of tokens before answering—does all that thinking actually make them less uncertain, or just more confidently wrong?"*
- Briefly anchor scale: 4 `Qwen3.5` sizes (`0.8B–27B`), `300k+` scored trajectories up to `4,096` thinking tokens, 10-choice MMLU-Pro English (`3,794`) + `994` exact 1-to-1 matched Armenian pairs.

### Slide 2 — The Post-CoT Overconfidence Paradox *(1:15)*
- Walk through the empirical surprise on the right table: when you turn thinking **on** (`B=0 → 4096`), naive 90% probability sets get **worse** on *every* model (`86.1% → 83.7%` on `9B`, `66.7% → 55.5%` on `0.8B`).
- Point to the orange cards: on `27B`, wrong answers with `>99%` softmax confidence explode from `6.4%` to **`72.9%`** (nearly 3 in 4 mistakes!).
- Transition: *"To compare uncertainty fairly when raw probabilities lie, we need distribution-free Conformal Prediction at fixed 90% coverage—using 10-choice questions so set size $|C(X)| \in [0, 10]$ gives us a crisp efficiency ruler."*

### Slide 3 — Split CP & Exact Finite-Sample Verification (Exp. 1) *(1:30)*
- Remind the audience of **Theorem 1**: assuming *only exchangeability*, Split CP guarantees $1-\alpha$ coverage from below, $1-\alpha+\frac{1}{n+1}$ from above (when tie-free), and conditional $\mathrm{Beta}(n+1-l, l)$ coverage.
- Point to the 4 histograms on the left (`1,000` random splits on `9B`): our empirical data matches theory to **0.06 pp**! Bonus statistics nuance: at `n_cal=3000` (`n_test=794`), the wider orange **Beta-Binomial** curve explains why empirical test spread is wider than the asymptotic Beta curve.
- Point right: Split CP restores exact `90.0%` coverage across every model where naive thresholding failed.

### Slide 4 — Score Design: Why Ties Break Theorem 1 & Marginalized Softmax (Exp. 2) *(1:45)*
- Contrast two multi-rollout score designs on the exact same `M=16` traces:
  - **Hard Voting (red box):** only $M+1 = 17$ discrete values. On Armenian (`9B` HY), $>10\%$ of true answers get 0 votes, so $\hat{q}$ lands at `1.0` → **99.8% coverage** (shattering Theorem 1's upper bound!) and useless **9.38-option** sets!
  - **Our Proposed Score (green box):** average the continuous softmax vectors across $M$ independent rollouts in log-space (`-logsumexp + log M`). **Proposition 1:** strictly exchangeable under a fixed policy, zero ties, underflow-safe even at $\log \hat{p} < -20$.
- Point to Panel (b) & (c): Even after randomized tie-breaking fixes hard voting's coverage, Marginalized Softmax still beats it by a **full option on Armenian** (`2.32` vs `3.32`), and $M=8$ captures ~92% of the $M=16$ gain.

### Slide 5 — Parameter Scaling vs. Test-Time Reasoning (Exp. 3) *(1:45)*
- Highlight the two scaling headlines on the Pareto frontier (Panel b):
  1. **Compute beats ~7× parameters:** `4B + CoT` (`|C|=1.96`, `78.9%` acc) decisively beats non-thinking `27B` (`2.53`, `67.7%` acc).
  2. **Marginalization beats 3× parameters:** `9B` Marginalized (`1.42`) beats `27B` Single-Pass (`1.52`).
- **Set up the Plot Twist (Panel a):** Look at the dashed lines (`Single-Pass LAC`) going from `2048 → 4096`—on `0.8B`, `4B`, `9B`, and `27B` HY, **sets actually get WORSE** even though accuracy went UP! Why?!

### Slide 6 — Inside the Single-Pass Overconfidence U-Turn *(1:30)*
- Walk through the mechanism in 3 crisp steps using Panel (a):
  1. Single-pass accuracy is `<90%`, so the 90th-percentile threshold $\hat{q}_{0.90}$ sits inside the **error tail**.
  2. Longer single traces that go wrong *rationalize their mistake* with exponentially higher confidence: median error NLL jumps `2.40 → 8.13`, dragging $\hat{q}_{0.90}$ from `3.56 → 8.19`—a **100× plunge** in implied probability cutoff (`0.028 → 0.00028`)!
  3. Marginalized Softmax keeps $\hat{q}_{0.90}$ flat at **`2.77`** because peer rollouts disagree on errors (`32%` disagreement on `9B`).
- Punchline: *Thinking only reduces conformal uncertainty monotonically when paired with multi-rollout marginalization.*

### Slide 7 — Marginal ≠ Conditional: Disciplines & Truncation (Exp. 4) *(1:30)*
- *"Now we set up Act III."* Global 90% coverage hides massive conditional failures:
  - **Left panel (balanced 2,800 EN):** `Math` gets `98.9%` coverage while `History` plunges to **`77.1%`** and `Law` to **`79.7%`** (`21.8 pp` spread!). Mondrian CP pulls every single discipline to `90%`.
  - **Right panel:** Trace truncation is a zero-label difficulty signal (`All Finished`: `95.5%` acc vs `All Truncated`: `62.8%` acc on `9B`). Completion-aware Mondrian fixes `27B` truncated under-coverage (`80.7% → 90.0%`) while *tightening* finished sets (`1.02 → 0.94`).

### Slide 8 — Leakage-Free Armenian Setup & Exchangeability Shifts (Exp. 5a–c) *(1:15)*
- Emphasize statistical hygiene: frozen SHA-256 `splits_manifest.json` ensures `dev50 ⊥ en_nonpaired_2800 ⊥ paired994` (zero hyperparameter or calibration leakage, plus option-order reconciliation on 11 permuted items and `clean992` errata check).
- Quickly scan the 3 shift panels: calibrating on STEM collapses Humanities to `67.5–78.4%`; transferring disjoint EN $\hat{q}_{\mathrm{EN}}$ straight to Armenian drops coverage to `85.4–88.1%` on `4B–27B`. You *must* calibrate in Armenian.

### Slide 9 — Matched EN ↔ HY Armenian Uncertainty Tax (`paired994`) *(1:45)*
- Walk the 4-panel figure clockwise:
  - **(a)** Universal Armenian Uncertainty Tax $\mathbb{E}[|C_{\mathrm{HY}}| - |C_{\mathrm{EN}}|]$ ($p < 10^{-17}$ everywhere): `9B` drops 45% (`+1.73 → +0.94`), `27B` drops 62% (`+0.94 → +0.35`).
  - **(b)** **Additive Containment Geometry:** On `93.0%` (`9B`) and `95.3%` (`27B`) of identical prompts, $C_{\mathrm{EN}} \subseteq C_{\mathrm{HY}}$ (`78%` exact set equality on `27B`, `<2%` disjoint). Armenian rarely points to a disjoint answer—it widens the ring around English.
  - **(c) Build suspense for Slide 10:** Look at `Physics` and `Chemistry` on `9B`—Armenian accuracy already *equals* English (`ΔAcc ≈ -1 pp`), yet they STILL pay a **`+0.70` to `+0.88` option tax**! Why?!

### Slide 10 — THE CLIMAX: The "Quantile Contagion" Illusion *(2:00)*
- Pause and let Equation (8) land—**zero tuned hyperparameters**, pure algebra:
  - Evaluate Armenian scores at the *English* quantile $\hat{q}_{\mathrm{EN}}$ to split the tax into **Local Sharpness Shift** + **Global Quantile Contagion**.
- Point to Panel (a): On `4B`, `9B`, and `27B`, **`83.3%`, `84.9%`, and `96.6%`** of the ENTIRE Armenian tax is **Global Quantile Contagion**! On `27B`, the local shift is statistically zero (`+0.012`, CI `[-0.008, +0.033]`), while $\hat{q}_{\mathrm{EN}} \to \hat{q}_{\mathrm{HY}}$ plunges the cutoff **54×** (`0.170 → 0.0031`).
- Point to Panel (b): On `9B`, `Physics` (`-0.04`) and `Chemistry` (`-0.06`) have *slightly negative* local shifts—100% of their Armenian tax is spillover from `Law` and `Engineering` error tails!

### Slide 11 — Zero-Compute Cure: 2-Group Mondrian Erases 96%–98% of STEM Tax *(1:30)*
- Deliver the payoff! Just decouple `Core STEM` (`Math, Physics, Chemistry, Biology`, $n=375$) from `Non-STEM` ($n=619$) via 2-group Mondrian CP:
  - `4B`: `+0.97 → +0.02` (**98.1% eliminated**, $p = 0.194$ n.s.)
  - `9B`: `+0.69 → +0.02` (**96.9% eliminated**, and overall 994-item tax drops 41%!)
  - `27B`: `+0.27 → +0.01` (**96.0% eliminated**, $p = 0.248$ n.s.)
- Point to the 3 big KPI cards: **96%–98% erased, 0 extra GPUs, and simultaneously repairs Non-STEM under-coverage (`86–87% → 90%`)!**
- Point to `0.8B` row as a clean sanity contrast: `0.8B` genuinely fails locally (`+1.75`), proving Quantile Contagion is an *emergent phenomenon of capable reasoning models*.

### Slide 12 — Two Quick Operational Payoffs *(1:15)*
- **Left (English-Pivot Tax):** `87–88%` of Armenian traces in `4B–27B` think entirely in English (`0.0%` pure Armenian!), costing `+7–17%` extra tokens; the `12–13%` *mixed* traces quoting Armenian terms inline score `+6–12 pp` higher (and `+2.44 pp` even *within the same question*, $p = 0.0042$).
- **Right (Selective Abstention Gate):** Singleton sets (`|C|=1`) let `27B` auto-answer **`87.5%`** of EN (`78.5%` HY) questions at **`91.4%`** (`90.6%`) accuracy while isolating the hard `12.5%` (`45.7%` acc) for human review.

### Slide 13 — Takeaways, `Ayb-0.5` Next Step & Q&A *(1:00)*
- Summarize the 4 takeaways cleanly (left) and be transparently upfront about `Metric-AI/Ayb-0.5` pending HF approval (`HTTP 403`) + how our frozen manifest enables a `<10`-minute $B=0$ specialization vs. test-time compute drop-in once approved. Open for Q&A!

---

## Anticipated Q&A Cheat Sheet
1. **"Does your `M`-rollout marginalization break exchangeability?"**  
   No—Proposition 1 proves exact exchangeability as long as every calibration and test prompt draws its $M$ traces independently from the *same frozen policy, budget cap, and soft-closing rule*, with zero label peeking.
2. **"Why didn't you test `Ayb-0.5` yet?"**  
   All three `Metric-AI/Ayb-0.5-{0.8B, 4B, 9B}` repos are manually gated on Hugging Face (`HTTP 403` awaiting author review). Since `Ayb-0.5` is non-thinking ($B=0$), running all three takes `<10` GPU-minutes and plugs directly into `splits_manifest.json` the moment access is granted.
3. **"Does 2-group Mondrian hurt `Non-STEM` set size on Armenian?"**  
   On `Non-STEM`, global CP was *cheating* by under-covering at `86.1–87.2%` instead of `90%`. Mondrian honestly restores `90.0%` coverage on `Non-STEM` (`4B` overall HY set size actually *shrinks* `3.40 → 3.31`; `9B` stays nearly flat `2.33 → 2.38` while cutting overall paired tax by 41%).
4. **"What about the 2 label-errata items in `paired994`?"**  
   We audited all 994 pairs against `TIGER-Lab/MMLU-Pro`, aligned all 11 option-permuted items, and ran a `clean992` sensitivity check excluding `6252, 6491`: every Core STEM Mondrian tax is identical to 3 decimal places (`+0.019`, `+0.021`, `+0.011`).
