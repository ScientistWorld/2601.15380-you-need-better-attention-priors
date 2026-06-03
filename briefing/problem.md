# Problem Definition

## Research Question

Can an attention mechanism learn structural routing preferences that remain useful outside the training context length, while preserving compatibility with optimized scaled dot-product attention kernels?

This benchmark focuses on a synthetic causal sequence task where the correct next token depends on a mixture of two structural sources: the first token in the sequence and the most recent context token. A successful model must learn to route information to these positions and extrapolate that routing to longer sequences.

## Why It Matters

Long-context models need stable default attention patterns and robust length extrapolation. If a method only fits the training window or relies on content vectors to create default sinks, it can fail when context length or signal strength changes.

## Success Criteria

A successful solution should:

- Achieve high next-token accuracy and low perplexity on held-out copy-mixture sequences longer than those seen in training.
- Place substantial learned prior mass on the two ground-truth structural sources: sequence start and the causal diagonal source for the next token.
- Preserve a kernel-compatible attention path without requiring a materialized dense positional-bias matrix during the method forward pass.
