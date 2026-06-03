# Experiments

## `passkey_long_context_retrieval`

This experiment checks whether a sequence model trained on short passkey retrieval instances can reproduce the hidden digit span when evaluated at longer context lengths. The evaluation includes randomly placed passkeys and a deeper fixed-depth split where the relevant span appears early in the context.

The metrics measure answer-token accuracy, exact span accuracy, model size, and whether the method relies on context-length-specific dense routing artifacts.

The experiment is scored through `scripts/evaluate.sh`, which recomputes accuracies from full prediction/label records and writes `scoring/scores.json`.

## `passkey_8digit_long_context_retrieval`

This experiment repeats the long-context retrieval check with an 8-digit hidden span. The longer answer makes exact retrieval harder and aligns the answer length with the paper's passkey setting while preserving the reduced-scale training and extrapolation protocol.

The metrics are the same as the core passkey experiment: answer-token accuracy, exact span accuracy, model size, and context-length-specific dense-artifact usage.
