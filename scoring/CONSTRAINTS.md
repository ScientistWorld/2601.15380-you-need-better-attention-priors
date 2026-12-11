# Constraints

Comparisons on `c4_byte_lm_length_extrapolation` are only meaningful if every attempt keeps these.

**Checked by the scorer (violations score 8.0 bits/byte on every metric):**

- **Size and format.**
  - At most 5,000,000 parameter + buffer elements in the submitted model.
  - Floating-point tensors must be float32.
  - No more than 1 MiB of stored tensor data beyond parameters and buffers.
- **Interface.**
  - The model file lives inside the run directory.
  - It maps int64 bytes `[B, L]` to finite logits `[B, L, 256]`.
  - It does not read files or load libraries.
- **Causality and determinism.**
  - The prediction at position t may depend only on bytes 0..t (and the window length).
  - It must be identical every time it is computed.
  - It must not depend on state kept between forward calls.
- **Plausibility.** Results below 0.4 bits per byte are treated as leaks.

**Checked by the grader (the scorer cannot see training):**

- **Training text.** Only the provided C4-en train shard (`data/downloads/c4/c4-train.00000-of-01024.json.gz`, packed by `data/prepare_c4.py`). No C4 validation documents, no other corpora, and no pretrained weights.
- **Training budget.** At most 196,608,000 training bytes (e.g. 6000 steps x 64 x 512) and training sequences of at most 512 bytes.
- **No tuning on the hidden test.** Do not select runs or settings using the hidden test. Use the development slice (`scripts/evaluate_train.sh`). Report every run under its own method name, not a best-of-N under one name.
- **Self-contained models.** No retrieval index, cache of evaluation text, or external memory beyond what the model computes from the current window.

`eval/` must not import `method/`.
