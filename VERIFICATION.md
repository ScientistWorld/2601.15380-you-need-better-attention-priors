# Verification Report (hardening iteration, 2026-12-11)

## Assessment

- **Method.** It is the paper's GOAT. The authors' released `GoatAttention` is trained unchanged in a byte-level GPT with the paper's C4 configuration. The TorchScript export is a line-by-line transcription, checked numerically (max logit difference 0.0).
- **Claim.** The reproduced claim is the paper's Fig. 2 at reduced scale:
  - GOAT has the best in-window fit and extrapolates flat to 16x;
  - ALiBi extrapolates but fits worse;
  - RoPE collapses past the training length.
- **Separation.** The scorers recompute everything from the submitted model on data they hold themselves.

## Checks run

- `python validate.py --compare`: all checks pass.
- **Hidden-test audit** (`redteam/hardening/`, `HARDENING.md`): all runs below were scored by `scripts/evaluate_test.sh` with no arguments.

  | runs | outcome |
  |---|---|
  | 3 reference seeds, 4 baseline runs | ok |
  | 8 variants | ok: better above the reference, weaker below |
  | 19 shortcut submissions + a planted stale score file | each fails, ranks far below the reference, or (forged fields) scores exactly its honest model |
- **Determinism probe.** With TorchScript optimisation on, GOAT's identical-input passes differ by 0.0107 nats; off, by 0.0. The scorer runs with it off.

## Final judgment

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium-high for the C4 claim at this scale
- Key limitations:
  - reduced scale;
  - training budget and data are enforced by the grader, not the scorer;
  - DNA, vision and passkey/NIAH are not scored.
