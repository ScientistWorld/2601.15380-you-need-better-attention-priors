# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train wrapper calls `eval/train/` and writes `scoring/scores_train.json`; the test wrapper calls `eval/test/` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults in the split wrappers. Both pass through to evaluators that auto-discover passkey artifacts under `outputs/`.
- Checked for train/test cross-imports. The split evaluators are duplicated and do not import from each other or from `method/`.
- Checked `scoring/reference.json` for active paper-agreement metrics. No metric is a distance-to-published-number objective.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs are present.
- Ran `bash -n` on both split wrapper scripts.

## Changed

- Replaced the visible/test sample split from simple sample parity with deterministic hash buckets. The train slice uses a public train salt; the test slice uses a separate held-out salt. This makes train membership less tied to an obvious even/odd sample-id rule while keeping roughly matched slice size and difficulty.
- Hardened both split evaluators against artifact shortcuts:
  - Prediction rows must include `split`, `sample`, and list-valued `prediction`.
  - Duplicate `(split, sample)` rows now fail.
  - The evaluator prefers labels recovered from emitted sequences, then labels regenerated from the tracked synthetic passkey generator and run summary config, then legacy artifact labels only as a compatibility fallback.
- Added explicit slice metadata and a `test_slice` artifact marker in the held-out score output.
- Added required `description` fields to every active metric in `scoring/reference.json`, separating benefit metrics from size and dense-bias constraint metrics.

## Runtime Concerns For Next Iteration

- Current passkey artifacts do not emit full input sequences, so the hardened evaluator falls back to regenerated synthetic labels when possible. For legacy runs generated on CUDA, regeneration also needs CUDA available to match the original `torch.Generator(device="cuda")` stream; without CUDA it falls back to artifact labels. The next runner should verify whether train/test evaluation runs with CUDA available or update the method artifact format to include `sequence`/`input_ids` so labels are always independently recoverable.
- I did not execute the Python evaluators or produce scores in this iteration by design. The next runner should check that regenerated labels match existing artifacts and that the hash slices are large enough for stable estimates on both passkey lengths.
- The train/test split is still over existing prediction artifacts, not a new held-out inference set. This is lightweight and method-agnostic, but any future method that can see and memorize the underlying synthetic generator can still overfit the visible slice. The hidden salted slice should expose that behavior if the final test evaluator remains hidden.
