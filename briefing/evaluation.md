# Evaluation

## Metrics

The evaluator reads run artifacts from `outputs/<run_name>/summary.json` and writes `scoring/scores.json`.

- `extrap_accuracy`: token accuracy on held-out copy-mixture sequences at a longer context length than training. Higher is better.
- `extrap_perplexity`: next-token perplexity on the same extrapolation split. Lower is better.
- `prior_target_mass`: average prior probability assigned to the structural target set: key `0` plus the current causal key used to predict the next token. Higher is better.
- `prior_sink_mass`: average prior probability assigned to key `0`. Higher is better for this task.
- `prior_previous_mass`: average prior probability assigned to the causal diagonal source for the next token. Higher is better for this task.
- `param_count_M`: trainable parameter count in millions. Lower is a constraint metric.
- `dense_bias_elements`: number of dense prior-bias elements used by the method forward pass. Lower is better; kernel-compatible methods should keep this at zero.

## Baselines and Targets

The implemented baseline is a small causal Transformer using standard scaled dot-product attention with the implicit uniform prior. The proposed run uses the GOAT attention mechanism.

The paper reports the copy-mixture experiment qualitatively in Figure 1 rather than as a numeric table. Therefore `scoring/reference.json` contains operational reproduction targets for the benchmark: GOAT should assign much more prior mass to the ground-truth structural keys than uniform-prior attention, without adding a dense bias matrix.

## Evaluation Protocol

Run:

```bash
bash scripts/reproduce.sh
```

This trains the standard baseline and GOAT model on sequences of length 64, evaluates both at length 192, and then calls:

```bash
bash scripts/evaluate.sh goat_copy_mixture standard_copy_mixture
```

Evaluation code in `eval/` does not import `method/`. It only reads artifacts written by the method or baseline scripts, so future agents can replace the method while preserving the same output contract.
