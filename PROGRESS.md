# Progress

## What Works

- Read the GOAT paper and identified the minimum faithful target: the copy-mixture prior-ablation task from Figure 1.
- Vendored the paper authors' released `GoatAttention` implementation into `method/goat/`.
- Added a small causal language model using GOAT attention and a standard SDPA baseline.
- Added a method-agnostic copy-mixture data generator in `data/`.
- Wired `scripts/reproduce.sh`, `scripts/method.sh`, `scripts/baseline.sh`, and `scripts/evaluate.sh`.
- Added `scoring/reference.json` and target/constraint documentation.
- Completed one compute-node run: both GOAT and the baseline train, evaluate, write checkpoints, and produce `scoring/scores.json`.
- Completed a routing-only copy-mixture rerun; it also trained and scored successfully.
- Added a method-agnostic passkey retrieval generator, a GOAT/baseline passkey training script, evaluator support, and scoring targets for long-context retrieval.

## Results

The completed runs have reached `method_runs`, not `core_claim`.

| Experiment | Method | Extrap accuracy | Extrap perplexity | Prior target mass |
| --- | --- | ---: | ---: | ---: |
| copy mixture routing-only | standard_attention | 0.8242 | 2.1840 | 0.0509 |
| copy mixture routing-only | goat | 0.8244 | 2.1639 | 0.0053 |

The prediction metrics show the training/evaluation pipeline works, but the prior metric still does not support Figure 1 prior recovery. The next run pivots to the paper's more direct Figure 3 claim: short-context passkey training followed by longer-context retrieval evaluation.

## Remaining

- Run the passkey retrieval job and inspect `passkey_long_context_retrieval` in `scoring/scores.json`.
- If passkey retrieval supports the claim, package as `core_claim` and optionally expand to NIAH or longer contexts.
- If passkey retrieval fails, inspect training accuracy first, then adjust training length/model scale before changing the benchmark.

## Issues

- The paper reports the copy-mixture result qualitatively in Figure 1, so the reference file uses operational reproduction targets rather than numeric paper table values.
- PyTorch is not installed on the login node environment, so model execution is deferred to the compute container.
- The scheduler-provided log paths from job `669bf4e1-2ff` were not visible inside this container, but the expected artifacts were present in `outputs/`, `checkpoints/`, and `scoring/`.
- The scheduler-provided log paths from job `249b0380-024` were also not visible inside this container; artifacts were again present locally.

## Deviations from Paper

- The paper's main language-model setting uses a 125M GPT-style model trained on 4B C4 tokens at context length 2048. This reproduction first uses a small Transformer on the paper's synthetic copy-mixture task to fit the available budget.
- The implemented copy-mixture benchmark evaluates numeric prior-recovery metrics derived from the Figure 1 task because the paper does not provide a numeric table for that figure.
- The next diagnostic run disables residual/MLP shortcuts for the copy-mixture model so that task success depends on attention routing. This is a diagnostic scaling change for Figure 1, not a change to the GOAT attention algorithm.
- The passkey benchmark uses 4-digit keys, shorter train contexts, and a small Transformer rather than the paper's 8-digit, 125M-scale setup. It preserves the paper's procedure: train a causal LM within a fixed context window and test retrieval beyond that window.
- The GOAT attention algorithm itself is not replaced: it uses additive learned log-priors, Fourier relative factors, key-only sink bias, content/prior subspace separation, and a single SDPA call.
