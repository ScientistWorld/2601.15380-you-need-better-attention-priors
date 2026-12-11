# Paper's Method

## Key Contribution

The paper introduces GOAT (Generalized Optimal transport Attention with Trainable priors). Standard attention is read as the solution of a KL-regularized entropic optimal-transport problem whose prior is implicitly uniform. GOAT makes that prior learnable:

```text
attention = softmax(content_score / sqrt(d_content) + log_prior(i, j))
```

## Approach

The log-prior has two parts:

- **Relative-position term.** A truncated Fourier series in (i - j) with learnable symmetric and antisymmetric spectral weights per head (`lambda_sym`, `lambda_asym`, rank R).
- **Key-only term `u(j)`.** It models attention sinks and defaults separately from content. In the released implementation it is:
  - a small MLP over absolute Fourier features of the key position plus t / L_train and log1p(t) / log1p(L_train);
  - an explicit first-token (BOS) bump;
  - a key-linear recency slope softplus(raw) * j, which under causal masking is equivalent to an ALiBi-style distance penalty.

Both terms are realised inside one standard scaled-dot-product-attention call. Each head is split into a content subspace and a positional subspace; queries and keys are augmented as

```text
q_total = [ q_c / sqrt(d_c), q_pos(i), 1 ]
k_total = [ k_c,             k_pos(j), u(j) ]
```

so the dot product is the content score plus the prior, with no dense L x L bias. That keeps it compatible with fused attention kernels.

## Main Claims

- A learned prior combines learned positional structure with robust length extrapolation. On C4 with 125M GPT-style models, GOAT lowers in-window perplexity by 1.55 points versus ALiBi and stays flat to 16x the training length, where RoPE degrades catastrophically (Fig. 2).
- Explicit key-only priors model attention sinks without entangling them with content.
- The method stays compatible with optimized attention kernels.

## This Reproduction

- **Implementation.** `method/goat/` is the authors' released `GoatAttention`, unchanged. It is trained inside a 6-layer, d_model 256, 4-head byte-level pre-norm GPT (`method/lm/models.py`) with the paper's C4 configuration: Pos Rank 2, Abs Rank 8, key bias on, seeded prior init.
- **Training.** GPT-2 initialisation; AdamW (0.9, 0.95), weight decay 0.1; lr 1e-3 cosine-decayed to 0.3x (the paper's peak-to-floor ratio); 300 warmup steps; grad clip 1.0; 6000 steps x 64 x 512 bytes; exact fp32.
- **Baselines.** ALiBi, RoPE and NoPE use the same shell, initialisation and recipe.
- **Export.** The trained model is exported as TorchScript through `GoatAttentionTS`, a transcription of the same causal forward pass. The export is checked numerically against the trained module (max logit difference 0.0).
- **Run it with:**

```bash
bash scripts/method.sh      # GOAT seeds 0-2
bash scripts/baseline.sh    # ALiBi seeds 0-2, RoPE, NoPE
```
