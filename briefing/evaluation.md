# Evaluation

## What a run must produce

Each run directory `outputs/<run_name>/` holds a `submission.json`:

```json
{"method": "<method name>", "model": "model.ts"}
```

`model` names a serialized model inside the run directory: TorchScript (`.ts` / `.pt`, saved with `torch.jit.save`) or a `torch.export` program (`.pt2`). Its forward maps an int64 tensor of byte values `[batch, length]` to next-byte logits `[batch, length, 256]`, where position `t` predicts byte `t+1`. Runs with the same `method` name are averaged. No number written by the method is read.

## Data

- **Training text:** `data/downloads/c4/c4-train.00000-of-01024.json.gz` (public C4-en shard), packed by `python data/prepare_c4.py` into a byte stream with 0xFF between documents (0xFF never occurs in UTF-8).
- **Development slice (visible):** `eval/train/data/c4_dev_stream.u8.gz`. Documents from C4-en validation shard 00000.
- **Hidden test slice:** documents from a different C4-en validation shard, held only by the hidden scorer.

Each slice is carved into 512 windows of 512 bytes, 64 windows of 2048 bytes and 32 windows of 8192 bytes. Each window has one extra byte so that its last position also has a target.

## Metrics (all bits per byte, lower is better, clipped at 8.0)

| metric | windows | scored positions | coefficient |
|---|---|---|---|
| `bpb_in_window` | 512 x 512 bytes | all 0..511 | 1.0 |
| `bpb_extrap_4x` | 64 x 2048 bytes | 512..2047 | 0.5 |
| `bpb_extrap_16x` (primary) | 32 x 8192 bytes | 512..8191 | 1.0 |

Bits per byte = mean over scored positions of -log2 p(true next byte).

## Checks (any failure scores the run 8.0 on every metric)

- **Size.** At most 5,000,000 parameter + buffer elements, all floating-point tensors float32. The archive may not store more than 1 MiB of tensor data beyond its parameters and buffers.
- **Interface.**
  - The model file must exist inside the run directory and load.
  - No file reading or library loading inside the graph.
  - Logits must have shape `[batch, length, 256]` and be finite.
- **Causality and determinism.** Every scoring batch is replayed with the bytes after a cut replaced by other text, at the same batch shape, and every forward pass uses a fresh copy of the loaded module. The log-probabilities at all positions before the cut must not move by more than 1e-4 nats. Cuts are chosen at random and where the model is most confident relative to a simple n-gram reference, 5,632 cuts per run. A causal, deterministic model reproduces its own predictions exactly here. Predictions may depend on the window length.
- **Plausibility.** Below 0.4 bits per byte is impossible for natural text at this size and is treated as a leak.

The scorer runs in exact fp32 (no TF32, math attention kernels on GPU) with TorchScript graph optimisation off. It takes about 70 s per run on one H100 and about 12 min on one CPU core.

## Commands

```bash
bash scripts/evaluate_train.sh   # development slice -> scoring/scores_train.json
bash scripts/evaluate.sh         # development slice -> scoring/scores.json
```

The hidden test (`scripts/evaluate_test.sh`, writing `scoring/scores_test.json`) runs the same measurement on the held-out slice in a separate job. Neither scorer imports `method/`, and neither retrains anything.

## Reference numbers (hidden test)

| method | in-window | 4x | 16x |
|---|---:|---:|---:|
| reference method (3 seeds) | 1.6872 | 1.5121 | 1.5551 |
| ALiBi (3 seeds) | 1.7053 | 1.5280 | 1.5782 |
| RoPE | 1.6975 | 3.4126 | 3.8638 |
| NoPE (no positional encoding) | 1.8541 | 3.6555 | 6.1205 |

Seed noise of the reference: std 0.0005 / 0.0019 / 0.0023 bits per byte.
