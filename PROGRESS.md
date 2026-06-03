# Progress

## What Works

- Read the GOAT paper and identified the minimum faithful target: the copy-mixture prior-ablation task from Figure 1.
- Vendored the paper authors' released `GoatAttention` implementation into `method/goat/`.
- Added a small causal language model using GOAT attention and a standard SDPA baseline.
- Added a method-agnostic copy-mixture data generator in `data/`.
- Wired `scripts/reproduce.sh`, `scripts/method.sh`, `scripts/baseline.sh`, and `scripts/evaluate.sh`.
- Added `scoring/reference.json` and target/constraint documentation.

## Results

No compute-node result has completed yet. The next submitted job trains the baseline and GOAT model and writes `scoring/scores.json`.

## Remaining

- Run the first compute job and inspect `scoring/scores.json`.
- If GOAT does not place substantially more prior mass on the structural targets than the uniform-prior baseline, adjust training scale or hyperparameters and resubmit.
- After the copy-mixture claim is supported, consider extending to passkey retrieval or NIAH.

## Issues

- The paper reports the copy-mixture result qualitatively in Figure 1, so the reference file uses operational reproduction targets rather than numeric paper table values.
- PyTorch is not installed on the login node environment, so model execution is deferred to the compute container.

## Deviations from Paper

- The paper's main language-model setting uses a 125M GPT-style model trained on 4B C4 tokens at context length 2048. This reproduction first uses a small Transformer on the paper's synthetic copy-mixture task to fit the available budget.
- The implemented copy-mixture benchmark evaluates numeric prior-recovery metrics derived from the Figure 1 task because the paper does not provide a numeric table for that figure.
- The GOAT attention algorithm itself is not replaced: it uses additive learned log-priors, Fourier relative factors, key-only sink bias, content/prior subspace separation, and a single SDPA call.
