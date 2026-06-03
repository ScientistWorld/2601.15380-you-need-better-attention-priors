# Evaluation

## Metrics

The evaluator reads full prediction artifacts from `outputs/<run_name>/predictions.jsonl`, reads non-benefit metadata from `outputs/<run_name>/summary.json`, and writes `scoring/scores.json`.

- `train_token_accuracy`: passkey answer-token accuracy at the training context length. Higher is better.
- `extrap_token_accuracy`: passkey answer-token accuracy at a longer context length. Higher is better.
- `deep_extrap_token_accuracy`: passkey answer-token accuracy when the passkey appears early in the longer context. Higher is better.
- `extrap_exact_accuracy`: passkey exact-span accuracy at the longer context length. Higher is better.
- `param_count_M`: trainable parameter count in millions. Lower is a constraint metric.
- `dense_bias_elements`: number of dense context-length-specific routing table elements used by the method forward pass. Lower is better; methods that preserve the intended attention interface should keep this at zero.

## Baselines and Targets

The reference baseline is a small causal Transformer with a conventional attention block. The reproduced paper method is recorded in `scoring/scores.json` under its method key; future methods can use any implementation that writes the same prediction artifacts and reports the same metadata fields.

The paper reports the passkey result as a plotted Figure 3 curve rather than a table. Therefore `scoring/reference.json` contains operational reproduction targets for the core claim: the reproduced method should retrieve passkeys much more reliably at extrapolated lengths than the baseline while avoiding dense context-length-specific routing tables.

## Evaluation Protocol

Run:

```bash
bash scripts/reproduce.sh
```

This trains the available reference runs on copy-mixture and passkey tasks, then writes official scores for the passkey retrieval target.

```bash
bash scripts/evaluate.sh
```

Evaluation code in `eval/` does not import `method/`. It recomputes accuracy metrics from saved prediction/label records written by the method or baseline scripts, so future agents can replace the method while preserving the same output contract.
