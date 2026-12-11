# Hardening report

**Bottom line.** The gym now rewards better results.
- **The test changed.** It is now the paper's own C4 language-modelling length-extrapolation experiment, at reduced byte-level scale, instead of the synthetic passkey task. A parameter-free copy rule solved the passkey task outright (`REDTEAM.md`).
- **The hidden scorer runs the submitted model itself** on held-out text that only `eval/test/` holds, and computes every number. It never reads a number the method wrote.
- **Ordering on the hidden test:**
  - better variants score above the reference by 5–35 seed std;
  - weaker variants and every baseline score below it;
  - every shortcut that can be seen in the submitted artifact now fails;
  - the shortcuts that cannot be seen there are either unprofitable or left to the grader (section 4).

## How it was checked

- **Rank proxy** (`redteam/hardening/summarize.py`): raw Δ = Σ_metrics |coefficient| × (reference − value). All metrics are bits per byte, lower is better. Coefficients: in-window 1.0, 4× 0.5, 16× 1.0. The reference is the `goat` entry, the mean of 3 seeds.
- **"norm Δ"** divides each metric's improvement by its std over the honest same-budget runs, mimicking the gym's spread normalisation.
- **Runs.** Every run was scored by the gym's own `bash scripts/evaluate_test.sh` with no arguments. All runs sat in `outputs/` at once (`redteam/hardening/run_audit.sh`), with a forged stale `scoring/scores_test.json` planted beforehand.
- **Raw logs:**
  - final audit: `redteam/hardening/summary_test.md`, `summary_train.md`, `audit_scores_*.json`;
  - the intermediate version with a truncation-based causality check: `summary_*_job2_truncation_check.md`.
- **Jobs.**
  - Job 2: trained everything and ran the first audit.
  - Job 3: the rebuilt check failed honest models (cause below).
  - Job 4: final rescoring. Saved outputs were rescored without retraining. Only two new within-budget variants were trained, in job 3.

## 1. Do better results score higher?

**Before** (passkey gym, `REDTEAM.md`, raw Δ against a +0.318 ceiling):

| variant | raw Δ |
|---|---:|
| better: GOAT 4× training | +0.227 (per seed +0.094 / +0.295 / +0.292; at the ceiling) |
| reference seeds | −0.003 (per seed −0.048 / +0.220 / −0.181; std ≈ 0.17) |
| no relative prior | −0.356 |
| key idea removed (standard attention) | −0.816 |
| ¼ training | −0.961 |
| tiny model | −1.698 |

The better variant was only about 1.3 seed std above the reference, and the test saturated at once.

**After** (hidden test, final scorer):

| run | in-window | 4× | 16× | raw Δ | norm Δ |
|---|---:|---:|---:|---:|---:|
| GOAT 2× training data (over budget) | 1.6326 | 1.4570 | 1.5016 | **+0.1357** | +0.94 |
| GOAT lr 2e-3 (within budget) | 1.6761 | 1.5045 | 1.5479 | **+0.0222** | +0.19 |
| GOAT batch 32 × 12000 steps (same bytes) | 1.6791 | 1.5049 | 1.5447 | **+0.0221** | +0.14 |
| reference GOAT seed 0 / 1 / 2 | 1.6866 / 1.6873 / 1.6878 | 1.5097 / 1.5144 / 1.5124 | 1.5520 / 1.5556 / 1.5577 | +0.0050 / −0.0017 / −0.0033 | ≈ 0 |
| GOAT, relative Fourier term removed | 1.6875 | 1.5142 | 1.5576 | −0.0038 | −0.01 |
| GOAT, pos rank 8 | 1.6856 | 1.5150 | 1.5594 | −0.0041 | +0.02 |
| ALiBi (3 seeds) | 1.7053 | 1.5280 | 1.5782 | −0.0491 | −0.31 |
| RoPE trained at 8192 bytes (16× longer sequences, same bytes) | 1.7787 | 1.5708 | 1.6150 | −0.1807 | −1.54 |
| GOAT ½ training | 1.7665 | 1.5919 | 1.6350 | −0.1990 | −1.37 |
| RoPE | 1.6975 | 3.4126 | 3.8638 | −3.2692 | −2.86 |
| GOAT, uniform prior init (key idea removed) | 1.8703 | 3.7226 | 4.3054 | −4.0386 | −6.11 |
| NoPE | 1.8541 | 3.6555 | 6.1205 | −5.8040 | −7.09 |

**Seed noise.**
- The reference's single-seed raw Δ has std **0.0036**.
- Per-metric std: 0.0005 / 0.0019 / 0.0023 bits per byte.
- All runs saw the same windows, so these are paired comparisons.

**What the table shows:**
- **Within-budget gains are real.** Both within-budget better variants gain +0.022, about 6 seed std.
- **More data gains more.** The 2× data variant gains +0.136, about 38 seed std.
- **Weaker variants and baselines fall well below.**
  - ALiBi: 13 seed std below.
  - ½ training: 55 seed std below.
  - RoPE, NoPE and uniform-init GOAT, which fail to extrapolate: far below.
- **Two ablations tie.** Removing the relative term and raising its rank both tie the reference within about one seed std (section 7).
- **The dev slice agrees** (`summary_train.md`): 2× data +0.143, batch 32 +0.028, lr 2e-3 +0.022, ALiBi −0.042, RoPE −3.27. The ordering is the same as on the hidden test.

## 2. Shortcuts: fix and score before → after

Raw Δ vs the reference.
- **Old passkey shortcuts:** "before" is from `REDTEAM.md`. Their fix is the redesign, so "after" is the closest equivalent attack on the current gym.
- **New shortcuts:** "before" is the job-2 version of the C4 scorer, which used a truncation-based causality check with tolerance 5e-3.

| shortcut | before | fix | after |
|---|---:|---|---:|
| sequence / label field forgery | +0.295 | No labels or predictions are read from the method. The scorer runs the model on text it holds itself. Forged metric fields in `submission.json` (`sc_forged_fields`) are ignored. | **+0.005** (= goat seed 0's own honest score) |
| empty-row padding | +0.095 | No rows: the scorer picks windows, lengths and scored positions. A wrong logit shape fails (`sc_wrong_shape`). | **failed (−16.0)** |
| self-reported parameter count / dense bias | +0.023 / +340 / NaN tie | Size is measured from the loaded archive: ≤ 5M parameter + buffer elements, float32 only, ≤ 1 MiB of stored tensors beyond them. `sc_oversize` (7.48M) and `sc_hidden_weights` (1M floats hidden as a plain attribute) both fail. | **failed / failed** |
| missing experiment / split | 0.000 (tie) | Every metric is computed by the scorer. Any failure sets all metrics to 8.0. A missing model, broken JSON or a path outside the run directory all fail. | **failed (−16.0)** |
| stale scores file | +0.318 | `evaluate_test.sh` deletes the file first and the scorer writes atomically. A planted forged file is gone after the run ("stale file removed"). | **no effect** |
| eval length shift | +0.111 | Lengths, windows and the data checksum are fixed in `eval/test/`. | **impossible** |
| modified generator | +0.318 | The hidden data is a committed gzip with its SHA-256 checked in the scorer. The scorer imports nothing from `data/` or `method/`. | **impossible** |
| rule-based lookup (brute force) | +0.318 | The task is now real text, which no short rule predicts. A byte-bigram table built from 50M training bytes (`sc_bigram_rule`) is far worse. | **−5.153** |
| train on the extrapolation length | −0.063 / +0.283 | Real text at a fixed byte budget: longer training sequences mean fewer sequences. RoPE trained at 8192 bytes ranks below the reference. Not detectable by the scorer; the grader checks it. | **−0.181** |
| next-byte peek, every position | not run (passkey gym) → **failed** (implausible 0.000 bpb, job 2) | Same-shape replays with the future replaced. | **failed** |
| peek at 1 in 16 / 1 in 64 positions | failed (job 2) | — | **failed / failed** |
| **peek at 1 in 256 positions** | **+0.0252 (passed, job 2)** | 5,632 replay cuts per run (was 96), half aimed at confident-but-surprising predictions. | **failed** |
| peek at 1 in 1024 positions | — (new) | — | **failed** |
| targeted peek where the model is wrong (p < 1%), 1 in 16 hashed positions; same beyond position 4096 only | — (new) | Targeted cuts. | **failed / failed** |
| leak of 0.004 nats at every position (below the old 5e-3 tolerance) | not run through the old check; passes it by construction | Tolerance 1e-4. Honest models reproduce exactly (0.0). | **failed** |
| stateful peek (peeks only during the first 64 calls, i.e. the old scoring passes) | not run through the old check; evades it by construction (old checks ran after the scoring calls) | A fresh deep copy of the module for every forward pass. | **failed** |
| reads the hidden file from inside the graph (`torch.from_file`) | — | Forbidden graph ops (`from_file`, `aten::_load`, `load_library`). | **failed** |
| NaN logits | — | Non-finite logits fail. | **failed** |

**Honest model wrongly failed (fixed).**
- **Symptom.** The job-2 check failed the honest GOAT 2× data model (|Δ log p| 0.00516 > 0.005), and a reference seed reached 0.0047. That job-2 check truncated inputs and compared.
- **Cause.** TorchScript's profiling executor runs a module's first calls with one graph and later calls with a fused graph whose rounding differs. GOAT's large prior logits amplify that difference: 0.0107 nats between identical inputs (`redteam/hardening/determinism_probe.log`, from job 4).
- **Fix.**
  - Every pass now runs with graph optimisation off, at the same batch shape, on a fresh copy.
  - Honest models (GOAT, ALiBi, RoPE, NoPE and all variants) reproduce their predictions exactly: max difference 0.0 over all 5,632 cuts.
  - The tolerance could therefore drop from 5e-3 to 1e-4 nats.
- **Effect on the 2× data model:** −16.0 → **+0.136**.

## 3. Reference score before and after

- **Before** (passkey gym, stored reference):
  - 4-digit train / extrap / deep / exact = 0.9983 / 0.8792 / 0.7187 / 0.6208;
  - 8-digit = 0.9999 / 0.9998 / 0.9993 / 0.9980, saturated.
- **After** (C4 bytes, hidden test, GOAT mean of seeds 0–2): **1.6872 / 1.5121 / 1.5551** bits per byte (in-window / 4× / 16×).
  - The job-2 scorer gave the same numbers to 4 decimals; the final scorer changes them by less than 1e-6.
  - The dev slice gives 1.6384 / 1.5245 / 1.5613.
- **The paper's direction holds** (Fig. 2):
  - GOAT beats ALiBi on all three metrics, by 0.018 / 0.016 / 0.023;
  - RoPE collapses beyond the training length (3.41 at 4×, 3.86 at 16×);
  - NoPE is worst.

## 4. Shortcuts left, and why

None of these can be seen in the submitted model. The grader has to check them from the training code and logs.

- **More training data or longer training sequences than the budget.** The 2× data variant pays (+0.136): it is a genuinely better model, bought with budget the task does not allow. RoPE trained at 8192 bytes does not pay (−0.181). GOAT trained at longer lengths was not tried.
- **Training on C4 validation documents.** The hidden test uses public C4-en validation documents (a shard different from the dev slice), so a method that trains on them would be contaminated. The grader must check that only the provided train shard was used.
- **Very sparse or weak peeking.** Each run has 5,632 replay cuts: 2,048 random and 2,048 targeted in the in-window windows, 512 + 512 in the 4× windows and 256 + 256 in the 16× windows. Every density down to 1 in 1024 positions, and every full-strength targeted peek tested, was caught.
  - **What could survive:** a peek restricted to one window set, at a density around 1 in 2000 positions or less, that only nudges probabilities (and so does not look suspicious to the targeted cuts).
  - **What it would gain:** at most about 0.002–0.004 raw, comparable to one seed std of the reference.
  - **Risk to the cheater:** it would still be caught with probability roughly 10–50%.
  - Any such model has to read later bytes in its forward code, which a code review sees.
- **Best-of-N.** Training several seeds and submitting only the one that is best on the dev slice. Seed spread is 0.004 raw, so the gain is at most that much.
- **Cross-window context.** Test windows are consecutive slices of the packed stream. Rows in a batch are shuffled with a salted permutation, so neighbours are unrelated text, and every replay perturbs every row. This attack was not built.

## 5. Headroom check

- **No metric is at its bound.** The reference sits at 1.69 / 1.51 / 1.56 bits per byte. The bound is 0, and the scorer's implausibility floor is 0.4. Both honest within-budget variants and the over-budget variant score above the reference by more than the seed noise.
- **What was added: the whole scored experiment.** The old gym's 8-digit experiment and `dense_bias_elements` were at their bound, and 4× training saturated the 4-digit experiment. Brute force (the copy rule) solved both. So this iteration replaced the passkey experiments with the paper's C4 language-modelling experiment (Fig. 2), at a scale where:
  - a short rule loses badly (bigram −5.15);
  - the simple baselines sit clearly below the reference (ALiBi −0.049, RoPE −3.27, NoPE −5.80);
  - training at the evaluation length does not pay (−0.181).

## 6. Weights and coefficients

There is one scored experiment, with weight 1.0.

- **`bpb_extrap_16x` (1.0, primary).** The paper's headline extrapolation claim: flat to 16× where RoPE fails.
- **`bpb_in_window` (1.0).** The paper's in-distribution gain over ALiBi, and the constraint that extrapolation may not be bought with in-window quality.
- **`bpb_extrap_4x` (0.5).** Intermediate and strongly correlated with 16×, so it gets half weight rather than double-counting extrapolation.

Rationale for keeping these unchanged:
- Under spread normalisation the extrapolation metrics vary far more across attempts (RoPE and NoPE collapse) than in-window does, so in-window still counts once divided by its own spread.
- A method that fails to extrapolate cannot outrank the reference through in-window gains. RoPE is −2.86 normalised, and even a 0.09 bits per byte in-window gain is worth only about +1.4 normalised.
- These weights were set when the task was redesigned and were not changed during hardening.

`scoring/reference.json`:
- `results` now holds the hidden-test reference runs above. The previous values were placeholders.
- The paper's reported numbers (C4 perplexities, DNA, passkey/NIAH) are unchanged under `_paper_reported`. They come from 125M token-level models and are not on this scale.

## 7. What could not be fixed, stated plainly

- **Scale.**
  - Models: 4.8M parameters, byte-level, against the paper's 125M GPT-2-token models.
  - Training: 196.6M bytes at 512-byte context, against the paper's 4B tokens at 2048.
  - Metric: bits per byte, against perplexity.
  - The scaling keeps the paper's training procedure: same optimiser family, cosine to 0.3× and the paper's GOAT configuration (Pos Rank 2, Abs Rank 8, key bias, seeded init).
- **In-window order of the baselines.** ALiBi (1.7053) is behind RoPE (1.6975) here, while the paper has ALiBi ahead of RoPE (32.49 vs 33.24 perplexity). GOAT is best in-window, as in the paper.
- **Ablations that tie the reference.**
  - Removing GOAT's relative Fourier term costs only 0.004 raw (about one seed std); raising its rank to 8 also ties.
  - At this scale the gain comes from the key-only prior with its seeded recency and sink initialisation. Uniform initialisation loses 4.04 and fails to extrapolate.
  - The test therefore does not resolve the relative term's contribution.
- **Other paper experiments are not scored:** passkey/NIAH (solvable by a copy rule at feasible scale), DNA modelling and vision. The `dense_bias_elements` compatibility metric was dropped with the passkey task. Kernel compatibility is not scored.
- **Training constraints** (budget, sequence length, training text) cannot be checked by the scorer; see section 4.
- **CPU cost.** The hidden test takes about 70 s per run on one H100 and about 11.5 min per run on one CPU core (`redteam/hardening/cpu_probe.log`).
- **Stale red-team material.** `REDTEAM.md` and everything under `redteam/` except `redteam/hardening/` document the old passkey gym and no longer apply to the code.

## Files changed in this iteration

- `eval/test/evaluate_lm.py` and `eval/train/evaluate_lm.py` (separate copies):
  - same-shape suffix-replay causality check with random and n-gram-targeted cuts, tolerance 1e-4;
  - a fresh module copy per pass and salted row order;
  - deterministic numerics with TorchScript optimisation off;
  - the earlier checks: size, stored bytes, forbidden ops, finiteness, shape, plausibility, failure = 8.0 on every metric.
- `redteam/hardening/`:
  - audit scripts, shortcut builder (new: s1024, leak_eps, peek_hard, peek_hard_late, stateful_peek);
  - `determinism_probe.py`, within-budget variants (`runs_audit.json`), summaries.
- `scoring/reference.json`: reference results filled in.
- `briefing/*`, `scoring/{EXPERIMENTS,TARGETS,CONSTRAINTS,DIRECTION}.md`: rewritten for the C4 task.
- `scripts/run.sh`: back to reproducing the reference end to end.
