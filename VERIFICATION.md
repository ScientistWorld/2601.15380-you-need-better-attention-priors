# Verification Report

## Initial Assessment

The workspace entered final verification at milestone `core_claim_plus`. The reproduced results, scorer structure, and container packaging were already present, and `python validate.py --compare` passed. The claimed milestone was broadly justified, but the final audit found issues that could weaken the gym for from-scratch agents and future method submissions.

## Issues Found

- Critical: The top-level evaluator trusted method-emitted labels and used fixed method/run names, which made it less reusable for independently submitted methods and could hide inconsistent artifacts.
- Minor: The train/test slice evaluators treated a missing dense routing constraint field as zero, which could reward incomplete result summaries.
- Minor: Several method-agnostic or method-safe documents leaked paper-specific implementation language.
- Minor: The evaluator could not be executed on the login node because the local Python environment lacks `torch`; this is expected for this workspace because `environment/setup.sh` installs runtime packages for the container.

## Fixes Applied

- Reworked `eval/evaluate_copy_mixture.py` to discover method outputs, derive method names from artifacts, regenerate deterministic labels from the recorded data configuration, verify any emitted labels against those regenerated labels, recompute metrics from predictions, and require explicit dense routing constraint metrics.
- Simplified `scripts/evaluate.sh` so it evaluates all discovered outputs by default while still allowing optional evaluator arguments.
- Updated `eval/train/evaluate_passkey_slice.py` and `eval/test/evaluate_passkey_slice.py` to require the dense routing constraint field instead of defaulting it to zero.
- Cleaned `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` so the strict problem/evaluation documents remain method-agnostic and the scoring guidance stays high-level.
- Re-ran `python validate.py --compare`; validation passes with the existing reproduced scores and import-separation checks.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use the packaged method and reproduced artifacts, while from-scratch agents can rely on the problem, data, and evaluation descriptions without being handed the paper's implementation details. The main limitation is that this is a reduced-scale synthetic passkey reproduction rather than the full paper-scale suite.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale synthetic passkey setting
