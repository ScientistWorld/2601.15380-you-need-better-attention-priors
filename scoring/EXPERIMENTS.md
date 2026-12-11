# Experiments

## `c4_byte_lm_length_extrapolation`

This experiment establishes whether a small causal language model trained on short sequences of real web text stays a good predictor when it is given much longer inputs. Its quality inside the training window should not be paid for along the way.

- **What is measured.** Models are trained on English C4 text as raw bytes with sequences of at most 512 bytes, under a fixed size and data budget. They are then scored on held-out C4 validation text by bits per byte (the average number of bits needed to encode each true next byte):
  - inside 512-byte windows, the training length (`bpb_in_window`);
  - at positions 512..2047 of 2048-byte windows, 4x the training length (`bpb_extrap_4x`);
  - at positions 512..8191 of 8192-byte windows, 16x the training length (`bpb_extrap_16x`, primary).
- **Why two sides.** The in-window metric is the constraint side: a method that extrapolates only by giving up in-window quality loses rank there. The extrapolation metrics are the benefit side: a model that predicts well only up to the training length scores badly there.
- **What is held fixed.**
  - The evaluator owns the data, window layout, scored positions, size limit and causality check, and fails any run that breaks them.
  - The comparison points are a reference method plus three baselines with fixed, explicit positional structure (distance-penalty, rotary, none), all trained with the same budget.
- **Scoring.** The development slice (`scripts/evaluate_train.sh`) and the hidden test slice use different documents of the same distribution with the same layout; an honest model scores alike on both.
