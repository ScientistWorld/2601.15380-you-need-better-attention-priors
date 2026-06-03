# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 05:39] - none
- Read the GOAT paper and identified the actual algorithm: additive learned attention log-priors derived from the EOT view, implemented through Fourier relative factors, key-only sink bias, and content/prior subspace separation inside standard SDPA.
- Chose the paper's synthetic copy-mixture diagnostic as an initial faithful implementation target.

### [2026-06-03 05:56] - method_runs
- Vendored the authors' GOAT attention implementation under `method/goat/`.
- Built small causal language models using GOAT attention and a standard SDPA attention baseline.
- Ran GOAT and standard attention end to end on synthetic copy-mixture data and produced checkpoints, predictions, and scores.

### [2026-06-03 06:01] - core_claim
- Added a method-agnostic passkey retrieval benchmark matching the paper's central long-context retrieval claim at reduced scale.
- Completed a compute-node run comparing standard attention and GOAT after training at length 64 and evaluating at length 192.
- GOAT substantially outperformed standard attention on extrapolated retrieval while preserving comparable parameter count and using no dense learned `L x L` bias matrix.

### [2026-06-03 06:08] - core_claim
- Continuation audit confirmed the implementation contains the paper's actual GOAT computational steps and is not a surrogate.
- Verified evaluation separation and reran `python validate.py --compare`; all checks passed.
- Fixed a documentation mismatch so the problem statement no longer lists unscored copy-mixture prior mass as an official success criterion.

## Stop Justification
- Reached `core_claim`: the paper's actual GOAT attention algorithm runs end to end and supports the central long-context retrieval claim on a reduced-scale passkey experiment.
