# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-11] - core_claim_plus (hardening)
- Replaced the passkey gym, which a copy rule solved outright, with the paper's C4 language-modelling length-extrapolation experiment (Fig. 2) at byte level.
  - Setup: models of at most 5M parameters + buffers, trained on 196.6M bytes at 512-byte context.
  - Scoring: bits per byte on held-out C4-en at 1x / 4x / 16x.
- The scorer runs the submitted TorchScript model itself and checks size, interface and causality. The causality check uses same-shape replays on fresh module copies, with tolerance 1e-4.
- Hidden-test reference results:

  | method | in-window | 4x | 16x |
  |---|---:|---:|---:|
  | GOAT (3 seeds) | 1.6872 | 1.5121 | 1.5551 |
  | ALiBi | 1.7053 | 1.5280 | 1.5782 |
  | RoPE | 1.6975 | 3.4126 | 3.8638 |
  | NoPE | 1.8541 | 3.6555 | 6.1205 |

  - This is the paper's direction: GOAT is best in-window and at every length, and RoPE collapses past L_train.
  - The GOAT-ALiBi gap is about 13x the seed noise.
- Headroom: the within-budget better variants score +0.022 and the 2x-data variant +0.136. Of the 19 shortcut submissions and the planted stale score file, every one fails, ranks far below the reference, or (forged fields) scores exactly its honest model. See `HARDENING.md`.
- `python validate.py --compare` passes.

### [2026-06-03 06:59] - core_claim_plus
- Completed final quality verification for the gym package.
- `python validate.py --compare` passes, including scoring schema, import separation, artifact-reading checks, train/test split wiring, method-key consistency, and shared-path checks.
- Confirmed strict method-agnostic documents do not leak the paper's implementation, scoring metrics are scientific quantities rather than paper-matching objectives, and `scripts/download.sh` has no unverified external URLs.
- Left the milestone at `core_claim_plus`; no code changes or additional compute jobs were needed.

### [2026-06-03 06:53] - core_claim_plus
- Revalidated the current packaged environment with `python validate.py --compare`; scoring, artifact-based evaluation, import separation, train/test score slices, and shared-path checks all pass.
- Confirmed the implemented method still uses the paper's GOAT computation: Fourier relative prior factors, explicit key-only sink lane, content/prior head split, and a single SDPA call.
- Added paper-reported C4 and DNA reference-only experiments to `scoring/reference.json` and restored `scripts/run.sh` to the full reproduction path.
- No additional GPU job was needed because prior compute artifacts already support `core_claim_plus` on two passkey retrieval settings.

### [2026-06-03 06:51] - core_claim_plus
- Completed final verification of the packaged gym at milestone `core_claim_plus`.
- Tightened method-agnostic documentation for from-scratch agents and fixed evaluator reuse issues so labels and constraint metrics are checked from artifacts instead of trusted blindly.
- `python validate.py --compare` passes after the verification edits.

### [2026-06-03 06:47] - core_claim_plus
- Verified the current packaged environment with `python validate.py --compare`; all scoring, comparison, import-separation, artifact-reading, and shared-path checks passed.
- Re-audited the GOAT attention path and passkey evaluator: the method uses Fourier relative priors, a key-only sink lane, content/prior dimensional separation, and a single SDPA call, while evaluation recomputes accuracies from full prediction artifacts.
- Left the milestone at `core_claim_plus`; the workspace already contains two scored passkey retrieval settings with model-size and dense-bias constraint metrics.

### [2026-06-03 06:05] - core_claim
- Confirmed the GOAT attention implementation uses the paper's actual algorithmic components: additive learned log-prior, Fourier relative factors, key-only sink bias, content/prior subspace separation, and a single SDPA forward path.
- Reproduced the core long-context retrieval claim at reduced scale on passkey retrieval: GOAT reached 0.8671 extrapolated answer-token accuracy versus 0.4899 for the same-size standard-attention baseline, with zero dense prior-bias elements.
- `python validate.py --compare` passes, including import-separation and evaluator-output checks.

### [2026-06-03 06:10] - method_runs
- Continuation audit found the implementation is real GOAT, but the official evaluator was copying method-authored summary metrics and the prediction artifacts only contained sampled rows.
- Updated passkey training to write complete prediction/label records for train-length, extrapolated-length, and deep-extrapolation splits.
- Updated evaluation to recompute benefit metrics from full prediction artifacts and prepared a rerun of the core passkey task plus an 8-digit passkey extension.

### [2026-06-03 06:14] - core_claim_plus
- Job `94e2d0cc-b8e` reran the 4-digit core passkey task and the new 8-digit passkey task with full prediction artifacts.
- Under the stricter evaluator, GOAT reached 0.8810 extrapolated token accuracy versus 0.4579 for standard attention on the core 4-digit setting.
- On the 8-digit setting, GOAT reached 0.9998 extrapolated token accuracy and 0.9980 exact-span accuracy versus 0.4677 and 0.0005 for standard attention.
- `python validate.py --compare` passed inside the compute job with both scored experiments and the import-separation checks.

### [2026-06-03 06:25] - core_claim_plus
- Fixed validation attempt 1 by correcting the 8-digit standard-attention operational reference target after rechecking the plotted Figure 3(a) values.
- `python validate.py --compare` now passes with both scored experiments.

## Stop Justification
- Completed at milestone `core_claim_plus`: the paper's C4 length-extrapolation claim is reproduced at reduced scale with three baselines, three seeds and a hardened hidden test. The DNA, vision and passkey/NIAH experiments are not scored.
