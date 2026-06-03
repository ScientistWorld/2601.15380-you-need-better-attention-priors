# Scoring Targets

## `copy_mixture_prior_recovery`

Goal: train a causal model on the copy-mixture process and evaluate at a longer context length.

Optimize:

- `extrap_accuracy`
- `extrap_perplexity`
- `prior_target_mass`

Hold fixed:

- Same synthetic generator and mixture probabilities.
- Same train and extrapolation lengths unless explicitly reported as a new experiment.
- No dense prior-bias matrix in the method forward pass.

## `copy_mixture_sink_behavior`

Goal: verify that the learned prior separates the first-token sink from the local causal source.

Optimize:

- `prior_sink_mass`
- `prior_previous_mass`

Constraint:

- `param_count_M` should remain comparable to the provided small Transformer configuration.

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
