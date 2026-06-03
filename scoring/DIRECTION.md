# Research Direction

Work within the problem space of attention-based causal sequence models that extrapolate from short training contexts to longer evaluation contexts.

Allowed directions:

- Improve attention mechanisms, positional structure, initialization, regularization, or training schedules that preserve the benchmark constraints.
- Add faithful baseline families from the paper or other comparable attention-based length-generalization methods.
- Extend the benchmark to the paper's passkey retrieval, NIAH, C4, genomics, or vision settings.

Out of scope:

- Replacing the task with a non-attention shortcut.
- Using retrieval systems, external memory, or non-causal access that changes the problem.
- Materializing dense learned context-length-specific tables as the core method when claiming the scored compatibility metric.
- Scoring by matching paper values directly instead of computing metrics from run artifacts.

The current reproduction is intentionally small. It focuses on the long-context retrieval target while retaining the copy-mixture diagnostic as a secondary check.
