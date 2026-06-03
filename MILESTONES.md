# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 05:34] - none
- Started reproduction work from a placeholder workspace.
- Read the paper and identified GOAT's required computational components.

### [2026-06-03 05:40] - none
- Implemented the first runnable reproduction target around the paper's copy-mixture prior-ablation task.
- Added the released GOAT attention implementation, a small causal LM, a standard-attention baseline, scripts, scoring targets, and documentation.
- Submitted the first compute job to verify that the method runs and produces scores.

### [2026-06-03 05:45] - method_runs
- The first compute job completed successfully and wrote model checkpoints plus `scoring/scores.json`.
- GOAT and the standard-attention baseline both trained and evaluated end-to-end on the copy-mixture task.
- The result does not yet support the core claim: GOAT matched baseline prediction quality but assigned less prior mass to the structural targets than the uniform diagnostic.
- Added a routing-only diagnostic configuration to remove the residual/MLP shortcut and resubmitted the copy-mixture experiment.

### [2026-06-03 05:52] - method_runs
- The routing-only copy-mixture job completed successfully, but GOAT still failed the prior-recovery metric.
- Added a long-context passkey retrieval benchmark matching the paper's Figure 3 core claim more directly.
- Prepared the next job to train standard attention and GOAT on short-context passkey retrieval and evaluate extrapolated retrieval accuracy.

### [2026-06-03 05:57] - core_claim
- The passkey retrieval job completed successfully and wrote `passkey_long_context_retrieval` scores.
- GOAT achieved 0.867 extrapolated token accuracy versus 0.490 for standard attention at length 192 after training at length 64.
- GOAT also achieved 0.714 token accuracy on the fixed early-depth extrapolation split versus 0.455 for standard attention.
- Both methods used comparable parameter counts and zero dense prior-bias elements, satisfying the kernel-compatible constraint.

## Stop Justification
- Stopping at `core_claim`: the passkey retrieval benchmark reproduces the paper's central long-context retrieval claim at reduced scale, with a same-size standard-attention baseline and constraint metrics recorded.
