# Scoring Targets

## `c4_byte_lm_length_extrapolation` (weight 1.0)

**Goal:** a byte-level causal language model trained at 512-byte context that predicts held-out C4-en text well inside that window and at 4x and 16x the window.

**Optimize** (bits per byte, lower is better; coefficient in `scoring/reference.json`):

| metric | coefficient | role |
|---|---:|---|
| `bpb_extrap_16x` (primary) | 1.0 | benefit: 16x extrapolation |
| `bpb_extrap_4x` | 0.5 | benefit: 4x extrapolation |
| `bpb_in_window` | 1.0 | constraint: no loss inside the training window |

**Reference on the hidden test:**

| method | in-window | 4x | 16x |
|---|---:|---:|---:|
| reference (GOAT, mean of 3 seeds) | 1.6872 | 1.5121 | 1.5551 |
| ALiBi (mean of 3 seeds) | 1.7053 | 1.5280 | 1.5782 |
| RoPE | 1.6975 | 3.4126 | 3.8638 |
| NoPE | 1.8541 | 3.6555 | 6.1205 |

- **Seed noise.** Std of the reference across seeds is 0.0005 / 0.0019 / 0.0023. On the rank proxy Σ |coef| x improvement it is 0.004.
- **Headroom (hidden test, rank proxy vs the reference):**
  - honest within-budget variants: +0.022 for a smaller batch with more steps, +0.022 for a higher learning rate;
  - 2x training data (over budget): +0.136.
  - None of the metrics is near its bound.

**Hold fixed** (enforced by the scorer unless noted):

- the held-out data, window layout, scored positions and metrics;
- at most 5,000,000 parameter + buffer elements, all floating-point tensors float32;
- causal, deterministic, stateless predictions;
- the training budget: at most 196,608,000 training bytes, sequences of at most 512 bytes, the provided C4-en train shard only. The grader checks these from the training code and logs; the scorer cannot see them.
