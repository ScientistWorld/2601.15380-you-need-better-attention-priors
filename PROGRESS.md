# Progress

## What Works

- Read the GOAT paper and identified the minimum faithful target: the copy-mixture prior-ablation task from Figure 1.
- Vendored the paper authors' released `GoatAttention` implementation into `method/goat/`.
- Added a small causal language model using GOAT attention and a standard SDPA baseline.
- Added a method-agnostic copy-mixture data generator in `data/`.
- Wired `scripts/reproduce.sh`, `scripts/method.sh`, `scripts/baseline.sh`, and `scripts/evaluate.sh`.
- Added `scoring/reference.json` and target/constraint documentation.
- Completed one compute-node run: both GOAT and the baseline train, evaluate, write checkpoints, and produce `scoring/scores.json`.

## Results

The first completed run reached `method_runs`, not `core_claim`.

| Experiment | Method | Extrap accuracy | Extrap perplexity | Prior target mass |
| --- | --- | ---: | ---: | ---: |
| copy mixture | standard_attention | 0.8245 | 2.1613 | 0.0509 |
| copy mixture | goat | 0.8243 | 2.1592 | 0.0182 |

The prediction metrics show the training/evaluation pipeline works, but the prior metric shows the model used a shortcut rather than learning the intended structural source routes. I changed the next run to use a routing-only diagnostic configuration that sends attention outputs directly to the prediction head, removing the residual and MLP path that allowed the shortcut.

## Remaining

- Run the routing-only diagnostic job and inspect `scoring/scores.json`.
- If GOAT still does not place substantially more prior mass on the structural targets than the uniform-prior baseline, move the core-claim target to the paper's long-context retrieval benchmark.
- After the copy-mixture claim is supported, consider extending to passkey retrieval or NIAH.

## Issues

- The paper reports the copy-mixture result qualitatively in Figure 1, so the reference file uses operational reproduction targets rather than numeric paper table values.
- PyTorch is not installed on the login node environment, so model execution is deferred to the compute container.
- The scheduler-provided log paths from job `669bf4e1-2ff` were not visible inside this container, but the expected artifacts were present in `outputs/`, `checkpoints/`, and `scoring/`.

## Deviations from Paper

- The paper's main language-model setting uses a 125M GPT-style model trained on 4B C4 tokens at context length 2048. This reproduction first uses a small Transformer on the paper's synthetic copy-mixture task to fit the available budget.
- The implemented copy-mixture benchmark evaluates numeric prior-recovery metrics derived from the Figure 1 task because the paper does not provide a numeric table for that figure.
- The next diagnostic run disables residual/MLP shortcuts for the copy-mixture model so that task success depends on attention routing. This is a diagnostic scaling change for Figure 1, not a change to the GOAT attention algorithm.
- The GOAT attention algorithm itself is not replaced: it uses additive learned log-priors, Fourier relative factors, key-only sink bias, content/prior subspace separation, and a single SDPA call.
