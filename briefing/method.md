# Paper's Method

## Key Contribution

The paper introduces Generalized Optimal transport Attention with Trainable priors (GOAT), an attention mechanism derived from a KL-regularized entropic optimal transport view of attention.

## Approach

Standard attention is interpreted as the solution to an optimal transport problem regularized toward a uniform prior. GOAT replaces that implicit uniform prior with a learnable log-prior added to the content logits:

```text
softmax(content_score + log_prior)
```

The log-prior has two components:

- A relative-position component represented by a truncated Fourier series with learnable symmetric and antisymmetric spectral weights.
- A key-only sink/default component `u(j)` represented as a learned function of key position.

GOAT realizes these additive terms inside one standard scaled dot-product attention call by splitting each head into content and positional subspaces. The content channel is scaled to behave like `1 / sqrt(d_content)`, while the prior channel enters unattenuated. This preserves compatibility with SDPA and FlashAttention-style kernels.

## Main Claims

Primary claims:

- A learned attention prior combines the adaptability of learned positional structure with length extrapolation robustness.
- Explicit key-only priors model attention sinks without entangling structural defaults with semantic content vectors.
- The method remains compatible with optimized attention kernels.

This reproduction now prioritizes the paper's long-context passkey retrieval claim, where a causal language model trained within one context window should continue retrieving marked spans at longer lengths. The copy-mixture prior-ablation experiment remains as a secondary diagnostic for sink and local-prior behavior.
