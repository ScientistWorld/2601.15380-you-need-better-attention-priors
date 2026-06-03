# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 06:05] - core_claim
- Confirmed the GOAT attention implementation uses the paper's actual algorithmic components: additive learned log-prior, Fourier relative factors, key-only sink bias, content/prior subspace separation, and a single SDPA forward path.
- Reproduced the core long-context retrieval claim at reduced scale on passkey retrieval: GOAT reached 0.8671 extrapolated answer-token accuracy versus 0.4899 for the same-size standard-attention baseline, with zero dense prior-bias elements.
- `python validate.py --compare` passes, including import-separation and evaluator-output checks.

## Stop Justification
- Completed at milestone `core_claim`. The workspace is packaged with method, baseline, evaluation, scoring, scripts, and documentation. Higher milestones would require scaling to additional paper settings such as NIAH, C4, genomics, or vision.
