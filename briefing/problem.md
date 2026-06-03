# Problem Definition

## Research Question

Can an attention mechanism learn structural routing preferences that remain useful outside the training context length, while preserving compatibility with optimized scaled dot-product attention kernels?

This benchmark focuses on synthetic causal sequence tasks that require structural routing and length extrapolation. The active core target is passkey retrieval: a model is trained to copy a marked digit span within a short context window, then evaluated on longer contexts where the marked span may appear much earlier in the sequence.

A secondary diagnostic uses a copy-mixture process where the correct next token depends on a mixture of two structural sources: the first token in the sequence and the most recent context token.

## Why It Matters

Long-context models need stable default attention patterns and robust length extrapolation. If a method only fits the training window or relies on content vectors to create default sinks, it can fail when context length or signal strength changes.

## Success Criteria

A successful solution should:

- Achieve high next-token accuracy and low perplexity on held-out copy-mixture sequences longer than those seen in training.
- Achieve high passkey answer-token and exact-span accuracy at context lengths longer than training.
- Place substantial learned prior mass on the two ground-truth structural sources: sequence start and the causal diagonal source for the next token.
- Preserve a kernel-compatible attention path without requiring a materialized dense positional-bias matrix during the method forward pass.
