# Constraints

Future agents may improve the method, but comparisons are only meaningful if these constraints are preserved:

- Use the tracked passkey data generator in `data/passkey.py` for long-context retrieval.
- Keep evaluation method-agnostic: `eval/` must not import from `method/`.
- Do not hardcode labels, targets, or scores into method outputs.
- Do not use a dense learned or generated `L x L` prior-bias matrix in the method forward pass for the GOAT-compatible score. The paper's claim is kernel-compatible learned priors.
- Keep model scale, key length, train context, and extrapolation context comparable when reporting against `passkey_long_context_retrieval`.
- For `passkey_8digit_long_context_retrieval`, keep the answer span at 8 digits and otherwise use the same generator and comparable reduced-scale context/model settings.
- Use deterministic or seeded generation for train/eval splits as implemented in `method/train_passkey.py`.

The evaluator may materialize a prior matrix after training for analysis. That is not part of the method forward pass and is recorded only as an evaluation artifact.
