# Research Direction

Work on causal sequence models that are trained at a short context and must stay accurate on natural text at much longer contexts, under a fixed size and data budget.

**Allowed directions:**

- **Attention and position.** Change attention priors, positional structure or their parameterisation, initialisation and regularisation.
- **Architecture.** Change the architecture within the 5M element budget: depth and width, normalisation, recurrence or state-space layers, hybrid designs.
- **Training.** Change the procedure within the byte budget and 512-byte sequence limit: optimiser, schedule, batch size, curriculum over lengths up to 512, data ordering and filtering of the provided shard.
- **Inference.** Use any inference-time behaviour that stays causal, deterministic and stateless, including behaviour that depends on the window length.
- **Baselines.** Add faithful baselines from the length-extrapolation literature.

**Out of scope:**

- training on more bytes, longer sequences, other text or C4 validation documents;
- any use of bytes after the predicted position, or of state carried across forward calls;
- selecting on the hidden test, or reporting best-of-N runs under one method name;
- matching the paper's reported numbers. Those come from 125M-parameter token-level models and are kept for context only.

**Where the reference leaves room:** a better-tuned schedule already gains about 0.02 bits per byte. The extrapolation regime (positions beyond 512 bytes) is where long-context methods differ most.
