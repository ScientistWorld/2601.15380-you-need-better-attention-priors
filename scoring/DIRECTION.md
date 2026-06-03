# Research Direction

Work within the problem space of learned attention priors for causal sequence models.

Allowed directions:

- Improve parameterizations of additive attention priors that remain compatible with SDPA-style kernels.
- Improve initialization, regularization, or training schedules for such priors.
- Add faithful baselines from the paper such as RoPE, interpolated RoPE, ALiBi, or sinusoidal encodings.
- Extend the benchmark to the paper's passkey retrieval, NIAH, C4, genomics, or vision settings.

Out of scope:

- Replacing the task with a non-attention shortcut.
- Using retrieval systems, external memory, or non-causal access that changes the problem.
- Materializing dense learned attention-bias tables as the core method when claiming GOAT-style kernel compatibility.
- Scoring by matching paper values directly instead of computing metrics from run artifacts.

The current reproduction is intentionally small. It preserves the paper's core computation and now prioritizes the paper's long-context retrieval claim, while retaining the copy-mixture prior diagnostic as a secondary check.
