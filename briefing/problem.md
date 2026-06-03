# Problem Definition

## Research Question

Can a causal sequence model learn to retrieve marked information at context lengths longer than those seen during training while keeping the model size and attention interface comparable?

This benchmark focuses on synthetic causal sequence tasks that require structural routing and length extrapolation. The active core target is passkey retrieval: a model is trained to copy a marked digit span within a short context window, then evaluated on longer contexts where the marked span may appear much earlier in the sequence.

A secondary, unscored diagnostic uses a copy-mixture process where the correct next token depends on a mixture of two structural sources: the first token in the sequence and the most recent context token.

## Why It Matters

Long-context models need behavior learned at one context length to remain reliable when the sequence is longer and the relevant information may be far from the query. A method that only fits the training window can fail when context length or relevant-span depth changes.

## Success Criteria

A successful solution should:

- Achieve high passkey answer-token and exact-span accuracy at context lengths longer than training.
- Keep model size comparable to the reference runs and avoid context-length-specific dense lookup artifacts during the method forward pass.

The copy-mixture task remains a secondary diagnostic, but it is not part of the official scored target set in this workspace.
