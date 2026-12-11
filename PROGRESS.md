# Progress

## Current state (hardening iteration, 2026-12-11)

- **Task.** The scored task is `c4_byte_lm_length_extrapolation`:
  - byte-level causal LMs, at most 5M parameters + buffers;
  - trained on 196.6M bytes of C4-en at 512-byte context;
  - scored by bits per byte on held-out C4-en at 1x / 4x / 16x the training context.
  - It replaces the earlier synthetic passkey gym, which a parameter-free copy rule solved (see `REDTEAM.md` for the old audit and `HARDENING.md` for this one).
- **Method.** `method/goat/` (authors' `GoatAttention`, unchanged) inside `method/lm/models.py`, trained by `method/lm/train_lm.py`. Paper C4 configuration: Pos Rank 2, Abs Rank 8, key bias, seeded init. Exported to TorchScript via `GoatAttentionTS`, checked to a max logit difference of 0.0.
- **Baselines.** ALiBi (3 seeds), RoPE and NoPE, all with the same shell and recipe.
- **Scorers.**
  - `eval/train/evaluate_lm.py` (dev slice, visible) and `eval/test/evaluate_lm.py` (hidden test) are separate copies.
  - They load each submitted model and measure its size. They check forbidden ops, finiteness, shape and plausibility.
  - Causality: same-shape suffix replays on a fresh module copy per pass, with TorchScript optimisation off, 5,632 random + targeted cuts per run, tolerance 1e-4 nats.
  - They compute bits per byte themselves, and any failure gives 8.0 on every metric.
- **Data.** `scripts/download.sh` fetches the public C4 train shard and `data/prepare_c4.py` packs it. The dev and hidden byte streams are committed gzips with checked SHA-256.

## Results (hidden test, bits per byte, lower is better)

| method | in-window | 4x | 16x |
|---|---:|---:|---:|
| GOAT (3 seeds) | 1.6872 | 1.5121 | 1.5551 |
| ALiBi (3 seeds) | 1.7053 | 1.5280 | 1.5782 |
| RoPE | 1.6975 | 3.4126 | 3.8638 |
| NoPE | 1.8541 | 3.6555 | 6.1205 |

- **Seed std (GOAT):** 0.0005 / 0.0019 / 0.0023.
- **Variants:** lr 2e-3 scores +0.022 raw and batch 32 +0.022; 2x data scores +0.136 (over budget); ½ training −0.199; uniform prior init −4.04.

## Jobs this iteration

1. `6348205d-a39`: device-selection bug (fixed).
2. `5f66df60-9c3`:
   - trained everything;
   - the first audit found a false-positive causality failure and a 1-in-256 peek that passed.
3. `dbd784b0-ce4`:
   - rebuilt the check and trained two within-budget variants;
   - honest GOAT failed because of TorchScript first-call vs fused-graph rounding.
4. `189c7975-0ac`: fixed scorer; full audit (all shortcuts fail, honest models are bit-exact) and final score files; CPU-only cost about 11.5 min per run.

## Known limitations

See `HARDENING.md` §7:
- reduced scale;
- RoPE vs ALiBi in-window order differs from the paper;
- the relative Fourier term's contribution is not resolved at this scale;
- training budget and training data cannot be checked by the scorer;
- DNA, vision and passkey/NIAH are not scored.
