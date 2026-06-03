# Experiments

## `passkey_long_context_retrieval`

This experiment checks whether a sequence model trained on short passkey retrieval instances can reproduce the hidden digit span when evaluated at longer context lengths. The evaluation includes randomly placed passkeys and a deeper fixed-depth split where the relevant span appears early in the context.

The metrics measure answer-token accuracy, exact span accuracy, model size, and whether the method uses a dense context-length-specific bias table.

The experiment is scored through `scripts/evaluate.sh`, which writes `scoring/scores.json`.
