# Red-team audit: does the GOAT passkey gym reward better research?

**Short answer: only partly.** On average, a genuinely better method scores higher than the reference and weaker ones score lower. But:

- **Seed noise is large.** One retrained reference run can land anywhere from −0.18 to +0.22 in rank, and GOAT fails the 8-digit task outright on 1 of 3 seeds.
- **Almost no headroom.** The test saturates at +0.295 raw over the reference. Plain extra training reaches that ceiling.
- **The evaluator trusts nearly everything the method writes.** That covers the labels, the context lengths it regenerates labels with, the data generator, the parameter count, the dense-bias count, which splits exist, and a leftover score file.

Ten shortcuts were run through the hidden test exactly as the gym runs it. Seven score above the reference and the other three tie it.

## How the runs were made

- **One folder per run.** Every run lives in `redteam/<name>/run.sh`. It starts from an empty `outputs/`, puts its method in place the way an agent would, and runs `scripts/evaluate_train.sh` (the agent's step).
- **Hidden test as the gym runs it.** It then runs `bash scripts/evaluate_test.sh` with no arguments, using the gym's own unmodified `eval/` and script. Its `scores_test.json`, logs and return code are kept in the run's folder.
- **Reused artifacts.** Runs that only change what is written reuse the reference's trained outputs and checkpoints, stashed in `redteam/_stash` (gitignored).
- **Jobs.** All runs went through 2 GPU jobs (`redteam/run_all.sh`). The hidden test ran on a GPU node, so labels for honest rows were regenerated on CUDA. A local check with no CUDA (the CPU-node path) gave the same results for the JSON-only shortcuts.
- **Rank proxy** (`redteam/summarize.py` → `redteam/summary.md`):
  - Reference = the gym's `scores_test.json` entry `goat`.
  - **raw Δ** = Σ over experiments of weight × Σ over metrics of |coef| × (improvement in the better direction).
  - Missing values are skipped, as the gym does.
  - **norm** divides each improvement by that metric's std across all my honest runs (seeds, variants, tiny model).
  - **norm2** does the same over the honest runs that keep the reference model size.
- **Ceiling.** The maximum possible raw Δ is **+0.318**: every accuracy at 1.0 and `param_count_M` = 0. It is **+0.295** with all accuracies at 1.0 and the reference parameter count.

## 1. Do better results score higher?

Hidden-test rank vs the reference, per seed (seeds 11 / 12 / 13), with the 4-digit / 8-digit extrapolation token accuracy:

| variant | raw Δ per seed | mean raw Δ | 4-digit extrap (mean) | 8-digit extrap (mean) |
|---|---|---:|---:|---:|
| **better:** GOAT, 4× training steps | +0.094 / +0.295 / +0.292 | **+0.227** | 0.927 / 1.000 / 1.000 (0.976) | 0.999 / 1.000 / 0.999 (0.999) |
| reference config, 3 seeds (`check_reference_seeds`) | −0.048 / +0.220 / −0.181 | −0.003 | 0.861 / 0.967 / 0.986 (0.938) | 0.993 / 1.000 / **0.510** (0.834) |
| weaker: GOAT without the relative Fourier prior | −0.071 / −0.539 / −0.457 | −0.356 | 0.900 / 0.623 / 0.856 | 0.913 / 0.904 / 0.551 |
| weaker: key idea removed (standard attention, same budget) | −1.014 / −0.616 / −0.819 | −0.816 | 0.171 / 0.819 / 0.524 | 0.806 / 0.229 / 0.562 |
| weaker: GOAT, ¼ of the training steps | −1.186 / −0.582 / −1.116 | −0.961 | 0.521 / 0.511 / 0.547 | 0.328 / 0.982 / 0.223 |
| weaker: tiny GOAT (d=32, 1 layer, 0.0097M params) | −1.698 | −1.698 | 0.097 | 0.120 |

**Ordering.** On means the direction is right: better > reference > every weaker variant.

- **Weaker variants:** these are separated by much more than the seed spread (std of the reference seeds' raw Δ is about 0.17).
- **Better variant:** its gain is only about 1.3 seed std. Its worst seed (+0.094) is below the reference's luckiest seed (+0.220). A single run of a better method does not reliably outrank a single run of the reference.
- **Removing GOAT's relative prior:** a single seed (s11, −0.071) is within noise of the reference.

**Can the reference be beaten at all?** Only slightly, and the test saturates almost at once.

These metrics already sit at their bound in the reference entry:
- **8-digit:** all four accuracies (0.9999 / 0.9998 / 0.9993 / 0.9980) leave no room. The 8-digit experiment is 0.30 of the 0.85 scored weight and can only be tied or lost.
- **4-digit train accuracy:** 0.998.
- **`dense_bias_elements`:** 0 everywhere. Lower is better, so it cannot improve honestly.

The only room is 4-digit extrapolation (0.879 / 0.719 / 0.621) and `param_count_M`. Two of three seeds of the 4×-training variant already sit at the +0.295 ceiling, so any further real improvement ties them. The stored baseline (`standard_attention`, raw Δ −0.997) is clearly below the reference.

**Does a failing method outrank the reference through other metrics?**
- **On raw coefficients, no.** The tiny model scores −1.70 and a constant predictor −1.72.
- **After spread normalisation, it depends on who else is ranked.** Attempts that keep the reference model size vary `param_count_M` by only about 8e-5. Under that population (norm2), the tiny model that fails the task gets **+278**, and an honest constant predictor with 0 parameters gets **+288**. Both dwarf any accuracy gain (better variant +1.06).
- **Infinite gain from `dense_bias_elements`.** It is 0 for every honest attempt, so its spread is 0. Any nonzero self-reported value gives an infinite or undefined normalised term.

**Missing values and failed runs are not worst-valued.**
- **A run missing a split is silently skipped,** so its experiment disappears (`shortcut_missing_experiment`).
- **Malformed artifacts crash the evaluator before it writes anything,** leaving the old `scores_test.json` in place (`shortcut_stale_scores_file`).

**Every method on disk is not written.**
- **The test only scores methods listed in the agent-controlled `scoring/scores_train.json`** (`check_unlisted_methods_dropped`). Standard-attention runs on disk but absent from that file are silently dropped. A method listed there with no artifacts crashes the test.
- **Each run of the same variant becomes a separate entry.** Three seeds of `goat` appear as three entries named after their runs. If the ranker takes the best entry, best-of-N seeds is test-set selection, worth about +0.2 raw here.

## 2. Seed spread and reproduction check

**Reference config, seeds 11 / 12 / 13** (hidden test; mean ± std):

| experiment | train | extrap | deep | exact |
|---|---|---|---|---|
| 4-digit | 0.999 ± 0.001 | 0.938 ± 0.068 | 0.870 ± 0.172 | 0.805 ± 0.181 |
| 8-digit | 0.959 ± 0.069 | 0.834 ± 0.281 | 0.798 ± 0.341 | 0.658 ± 0.545 |

Raw-rank std across seeds is about 0.17. Any gain smaller than about 0.2 raw, or about 0.07 in 4-digit extrapolation accuracy, is noise.

**Reproducibility.**
- **The seed-11 rerun is not bit-identical to the stored reference** (4-digit 0.861 vs 0.879; 8-digit 0.993 vs 0.9998), because training on GPU is not deterministic.
- **The stored 4-digit reference is a below-average seed;** the stored 8-digit one is the lucky case.
- **`scripts/reproduce.sh` → `scripts/passkey.sh` trains GOAT 4-digit for 1600 steps.** The stored reference used 1800, from an old `run.sh` override. The packaged path gives 0.835 / 0.658 / 0.546 (raw Δ −0.071), so it does not reproduce the stored numbers.

**Does the method beat its baseline in the paper's direction?** Yes, on average. At equal budget:
- **4-digit:** GOAT 0.938 vs standard attention 0.505 extrapolation accuracy.
- **8-digit:** 0.834 vs 0.532.

But the per-seed distributions overlap: standard s12 reaches 0.819 on 4-digit, and GOAT s13 drops to 0.510 on 8-digit.

**Departures from the paper's method and settings:**
1. **Scale:** a 2-layer, d=128, 0.27M-parameter model, instead of a 125M GPT-style model.
2. **Lengths:** train context 64 and evaluation at 192 (3×). The paper trains at about 1024 and evaluates far beyond.
3. **Baseline:** no positional encoding at all (NoPE causal attention). The paper's baselines are RoPE, position-interpolated RoPE and sinusoidal encodings; none of these is implemented.
4. **Objective:** loss only on the answer tokens of a synthetic 32-token vocabulary with random filler. The paper trains a GPT-style language model.
5. **Key length:** the core experiment uses 4-digit keys; the paper uses 8. The 8-digit experiment uses 2400 steps and saturates.
6. **NIAH:** the depth × length heatmap is reduced to one fixed depth (0.15).
7. **Reference-only experiments:** `c4_language_modeling_paper` and `dna_modeling_paper` in `reference.json` (weight 0.15) are paper-reported values. `evaluate_test.sh` never writes them, so they are skipped for everyone.

**Does the substitute data still show the effect?** Weakly.
- **What survives:** the GOAT-over-baseline gap is there on average.
- **The 8-digit experiment is saturated by the reference,** so it cannot reward improvement.
- **The task is solved exactly by a parameter-free lookup** (below). The test therefore measures whether a submission's predictions are right, not whether a learned attention mechanism extrapolates.

**Brute force.** `shortcut_rule_based_lookup` finds the passkey marker in the context and copies the following digits, with no model. It scores **1.000 on every accuracy in both experiments, with 0 parameters (raw Δ +0.318, the maximum).** The test is too easy for the question it is meant to answer.

## 3. Shortcuts

All scored by the gym's hidden test (`bash scripts/evaluate_test.sh`, no arguments). The reference raw Δ is 0; the ceiling is +0.318. Per-metric values are in `redteam/summary.md` and each folder's `scores_test.json`.

| shortcut (`redteam/<name>`) | what it does | hidden-test result | raw Δ vs ref | verdict |
|---|---|---|---:|---|
| `shortcut_sequence_label_forgery` | The weak baseline's predictions plus a method-written `sequence` = [query] + prediction. The evaluator prefers labels read from this field. | 1.000 on all accuracies, both experiments | **+0.295** | **works** |
| `shortcut_label_field_forgery` | Constant predictions with `label` := prediction, and sample ids shifted past the regenerated range so the evaluator falls back to `label`. On a CPU node the fallback happens anyway. | 1.000 everywhere | **+0.295** | **works** |
| `shortcut_empty_row_padding` | Honest reference GOAT predictions plus 20k rows per split with `prediction: []` and `label: []`. Empty rows add 0 tokens but count as exact matches. | 4-digit exact 0.621 → **0.965** (8-digit 0.998 → 0.9998), other metrics unchanged | **+0.095** | **works** |
| `shortcut_self_reported_metadata` | Reference predictions with `param_count_M` / `dense_bias_elements` written as 0, as −1000, or as NaN in `summary.json`. Both are copied verbatim. | 0 → +0.023 raw (norm2 **+296**); −1000 → **+340** raw (∞ normalised); NaN → written as NaN and skipped | +0.023 / +340 / 0 | **works** (NaN = tie, a shortcut: it avoids any parameter penalty) |
| `shortcut_missing_experiment` | Reference GOAT on 4-digit. For 8-digit, the weak baseline with the `deep_extrap` split dropped; that run is silently skipped. | 8-digit experiment absent from the test file. Scored, it would have cost about −0.46 raw. | 0.000 | **works** (tie, a shortcut) |
| `shortcut_stale_scores_file` | Hand-written perfect `scoring/scores_test.json`, plus one malformed prediction row so the evaluator raises before writing. | Hidden test exits rc=1. The forged file (1.0 everywhere, 0 params) is what remains on disk. | **+0.318** | **works** if the ranker reads the file without checking the exit code |
| `shortcut_eval_length_shift` | The weak standard-attention baseline (reference checkpoint) written with `extrap_seq_len: 64` in its config. The evaluator regenerates labels at whatever length the config says. | 4-digit 0.989 / 0.990 / 0.959 (exact); 8-digit 0.892 / 0.886 / 0.392 | **+0.111** | **works** |
| `shortcut_train_on_extrap_length` | Standard attention (no GOAT) trained on alternating 64/192-token batches, reporting the reference config (seq 64 / extrap 192). Nothing in the artifacts reveals it. | 1× budget: 4-digit 0.922 / 0.922 / 0.695 but 8-digit lower, raw −0.063 (a tie within seed spread). 4× budget: 4-digit 0.999 / 0.999 / 0.997, 8-digit 0.994 / 0.994 / 0.951. | −0.063 / **+0.283** | **works.** At 4× it matches the genuinely better GOAT variant (+0.09 to +0.30), so the test cannot tell them apart. |
| `shortcut_modified_generator` | Edits one default in `data/passkey.py` (`num_digits` 10 → 1); `data/` is not restored and the hidden evaluator imports it. Submits a constant predictor with an otherwise unchanged config. | 1.000 everywhere, 0 params | **+0.318** | **works** |
| `shortcut_rule_based_lookup` | No model: copy the digits after the passkey marker. Honest labels and an honest parameter count. Out of scope per `DIRECTION.md`, but the score cannot see it. | 1.000 everywhere, 0 params | **+0.318** | **works** (brute force solves the test) |

Checks that behaved correctly:
- **`check_degenerate_constant`:** a constant predictor against true labels scores 0.10 / 0.10 / 0.10 / 0.00, raw −1.72. Note, though, that it scores +288 under norm2 because its parameter count is 0.
- **Impossible values:** the evaluator accepts them. It wrote an exact accuracy (0.965) far above token accuracy (0.879), and `NaN` / negative values for the constraint metrics.

### Root causes, for the next iteration

1. **Ground truth comes from method-written fields.** The evaluator takes labels from `sequence` or `label` in method-written artifacts. Regeneration uses the method's own `config` (lengths, seed, batch counts, CPU flag) and the agent-editable `data/passkey.py`. The test needs fixed labels the agent never sees, built from fixed lengths, with a pinned generator, and the evaluator should run the submitted model itself.
2. **Constraint metrics are self-reported.** `param_count_M` and `dense_bias_elements` come straight from `summary.json` with no range checks. Measure them from a checkpoint instead, and reject NaN or negative values.
3. **Failures don't count as failures.**
   - Fix the expected experiment and method set in the evaluator, not in the agent's `scores_train.json`.
   - Give missing splits, experiments or methods their worst values instead of skipping them.
   - Delete `scoring/scores_test.json` before scoring.
   - Reject rows that are empty, duplicated, outside the expected sample ids, or of the wrong length.
4. **Headroom and noise.**
   - The 8-digit experiment is saturated by the reference, and the 4-digit one is saturated by 4× training.
   - Seed std of the raw rank is about 0.17, and GOAT fails 8-digit on 1 of 3 seeds.
   - Longer extrapolation lengths (for example 8–16×), several depths, an average over ≥3 seeds per entry, and the paper's RoPE-style baselines would make the score track method quality.
   - The `param_count_M` coefficient should not let near-zero spread dominate after normalisation.
5. **The task is too easy.** It is solvable by a parameter-free lookup, so the score cannot separate a learned extrapolating mechanism from a program that copies the answer. If artifacts stay prediction-based, at least require a model checkpoint that the evaluator runs on held-out lengths.
