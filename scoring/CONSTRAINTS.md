# Constraints

Future agents may improve the method, but comparisons are only meaningful if these constraints are preserved:

- Use the tracked copy-mixture data generator in `data/copy_mixture.py` for this benchmark.
- Use the tracked passkey data generator in `data/passkey.py` for long-context retrieval.
- Keep evaluation method-agnostic: `eval/` must not import from `method/`.
- Do not hardcode labels, targets, or scores into method outputs.
- Do not use a dense learned or generated `L x L` prior-bias matrix in the method forward pass for the GOAT-compatible score. The paper's claim is kernel-compatible learned priors.
- Keep model scale comparable when reporting against `copy_mixture_*` reference targets. Larger models or longer training may be reported as separate experiments.
- Keep model scale, key length, train context, and extrapolation context comparable when reporting against `passkey_long_context_retrieval`.
- Use deterministic or seeded generation for train/eval splits as implemented in `method/train_copy_mixture.py` and `method/train_passkey.py`.

The evaluator may materialize a prior matrix after training for analysis. That is not part of the method forward pass and is recorded only as an evaluation artifact.
