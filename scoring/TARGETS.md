# Scoring Targets

## `passkey_long_context_retrieval`

Goal: train on passkey retrieval within the training context length and evaluate span-token retrieval at a longer context length.

Optimize:

- `train_token_accuracy`
- `extrap_token_accuracy`
- `deep_extrap_token_accuracy`
- `extrap_exact_accuracy`

Hold fixed:

- Same tracked passkey generator in `data/passkey.py`.
- Same train and extrapolation context lengths unless reported as a separate experiment.
- Same passkey length and vocabulary.
- No context-length-specific dense routing table in the method forward pass.

## `passkey_8digit_long_context_retrieval`

Goal: repeat the long-context retrieval test with 8 answer digits, matching the answer length used in the paper's passkey figure while keeping the reduced model/context scale.

Optimize:

- `train_token_accuracy`
- `extrap_token_accuracy`
- `deep_extrap_token_accuracy`
- `extrap_exact_accuracy`

Hold fixed:

- Same tracked passkey generator in `data/passkey.py`.
- Same train and extrapolation context lengths as the core passkey experiment unless reported as a separate experiment.
- Passkey length fixed to 8 answer digits.
- No context-length-specific dense routing table in the method forward pass.
