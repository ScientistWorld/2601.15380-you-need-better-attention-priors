# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-03 06:05] - core_claim
- Confirmed the GOAT attention implementation uses the paper's actual algorithmic components: additive learned log-prior, Fourier relative factors, key-only sink bias, content/prior subspace separation, and a single SDPA forward path.
- Reproduced the core long-context retrieval claim at reduced scale on passkey retrieval: GOAT reached 0.8671 extrapolated answer-token accuracy versus 0.4899 for the same-size standard-attention baseline, with zero dense prior-bias elements.
- `python validate.py --compare` passes, including import-separation and evaluator-output checks.

### [2026-06-03 06:10] - method_runs
- Continuation audit found the implementation is real GOAT, but the official evaluator was copying method-authored summary metrics and the prediction artifacts only contained sampled rows.
- Updated passkey training to write complete prediction/label records for train-length, extrapolated-length, and deep-extrapolation splits.
- Updated evaluation to recompute benefit metrics from full prediction artifacts and prepared a rerun of the core passkey task plus an 8-digit passkey extension.

## Stop Justification
- Not stopped. A compute job is being submitted to regenerate scores under the stricter evaluator.
