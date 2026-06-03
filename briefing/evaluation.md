# Evaluation

## Metrics

The evaluator reads run artifacts from `outputs/<run_name>/summary.json` and writes `scoring/scores.json`.

- `extrap_accuracy`: token accuracy on held-out copy-mixture sequences at a longer context length than training. Higher is better.
- `extrap_perplexity`: next-token perplexity on the same extrapolation split. Lower is better.
- `prior_target_mass`: average prior probability assigned to the structural target set: key `0` plus the current causal key used to predict the next token. Higher is better.
- `prior_sink_mass`: average prior probability assigned to key `0`. Higher is better for this task.
- `prior_previous_mass`: average prior probability assigned to the causal diagonal source for the next token. Higher is better for this task.
- `train_token_accuracy`: passkey answer-token accuracy at the training context length. Higher is better.
- `extrap_token_accuracy`: passkey answer-token accuracy at a longer context length. Higher is better.
- `deep_extrap_token_accuracy`: passkey answer-token accuracy when the passkey appears early in the longer context. Higher is better.
- `extrap_exact_accuracy`: passkey exact-span accuracy at the longer context length. Higher is better.
- `param_count_M`: trainable parameter count in millions. Lower is a constraint metric.
- `dense_bias_elements`: number of dense prior-bias elements used by the method forward pass. Lower is better; kernel-compatible methods should keep this at zero.

## Baselines and Targets

The implemented baseline is a small causal Transformer using standard scaled dot-product attention with the implicit uniform prior. The proposed run uses the GOAT attention mechanism.

The paper reports the copy-mixture experiment qualitatively in Figure 1 rather than as a numeric table, and the passkey result as a plotted Figure 3 curve rather than a table. Therefore `scoring/reference.json` contains operational reproduction targets: GOAT should retrieve passkeys much more reliably at extrapolated lengths than standard attention and should avoid dense context-length-specific bias tables.

## Evaluation Protocol

Run:

```bash
bash scripts/reproduce.sh
```

This trains the standard baseline and GOAT model on copy-mixture and passkey tasks, evaluates both at extrapolated lengths, and then calls:

```bash
bash scripts/evaluate.sh goat_copy_mixture standard_copy_mixture goat_passkey standard_passkey
```

Evaluation code in `eval/` does not import `method/`. It only reads artifacts written by the method or baseline scripts, so future agents can replace the method while preserving the same output contract.
