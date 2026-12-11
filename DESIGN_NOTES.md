# Train/Test Evaluation Design Notes

- **Two scorers, no shared code.**
  - `eval/train/evaluate_lm.py` (dev slice, `scripts/evaluate_train.sh` → `scoring/scores_train.json`, and `scripts/evaluate.sh` → `scoring/scores.json`).
  - `eval/test/evaluate_lm.py` (hidden slice, `scripts/evaluate_test.sh` → `scoring/scores_test.json`).
  - The two are separate files that differ only in data file, checksum, slice name, causality salt and default output. Neither imports `method/`, `data/` or the other.
- **Data.**
  - Dev: C4-en validation shard 00000. Hidden: shard 00001.
  - Each is a salted document selection packed with 0xFF separators, committed as gzip with a SHA-256 checked at load.
  - Same window layout: 512 x 512, 64 x 2048, 32 x 8192, +1 target byte each.
  - An honest model scores alike on both: GOAT dev 1.638 / 1.525 / 1.561 vs hidden 1.687 / 1.512 / 1.555.
- **Interface.**
  - `outputs/<run>/submission.json` names a TorchScript or `torch.export` model inside the run directory.
  - The scorer runs it and computes everything. It never reads method-written numbers.
  - It never retrains.
  - Runs sharing a method name are averaged.
- **Fail closed.** Any violation gives 8.0 bits/byte on every metric:
  - size above 5M elements, non-float32 tensors, or hidden tensor bytes;
  - forbidden graph ops;
  - shape or finiteness errors;
  - causality or determinism;
  - below 0.4 bpb.

  The scores file is deleted before scoring and written atomically.
- **Causality and determinism.** Each scoring batch is replayed at the same shape with the bytes after a cut replaced. Every pass uses a fresh deep copy of the loaded module, with TorchScript graph optimisation off.
  - Honest models reproduce exactly (0.0), so the tolerance is 1e-4 nats.
  - Cuts are half random and half at the positions where the model is most confident relative to a leave-one-out byte trigram over the slice. The trigram only chooses cuts; it is never scored.
- **Cost.** About 70 s per run on one H100, about 11.5 min on one CPU core. A CUDA failure that is not a submission error is retried on CPU.
