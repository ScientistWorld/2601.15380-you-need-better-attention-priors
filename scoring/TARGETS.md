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
- No dense prior-bias matrix in the method forward pass.
