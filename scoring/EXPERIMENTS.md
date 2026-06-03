# Experiments

## `copy_mixture_prior_recovery`

This experiment checks whether a model learns the structural routes required by a copy-mixture sequence process. The training split uses shorter sequences, while the evaluation split uses longer sequences to test extrapolation.

The diagnostic configuration restricts direct token-to-output shortcuts so that successful prediction requires routing information from earlier sequence positions. The reported metrics measure next-token quality and the probability mass assigned by the model's learned prior to the two structural source positions. They do not inspect method internals beyond the artifacts written by the run.

## `copy_mixture_sink_behavior`

This experiment isolates the two components of the structural target: the sequence-start default and the local causal source. It is intended to catch methods that improve task accuracy while failing to learn a stable default sink or local routing behavior.

## `passkey_long_context_retrieval`

This experiment checks whether a sequence model trained on short passkey retrieval instances can reproduce the hidden digit span when evaluated at longer context lengths. The evaluation includes randomly placed passkeys and a deeper fixed-depth split where the relevant span appears early in the context.

The metrics measure answer-token accuracy, exact span accuracy, model size, and whether the method uses a dense context-length-specific bias table.

All experiments are scored through `scripts/evaluate.sh`, which writes `scoring/scores.json`.
