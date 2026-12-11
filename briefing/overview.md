# Overview

- **Paper ID:** 2601.15380
- **Title:** You Need Better Attention Priors
- **Domain:** Machine Learning / Transformer Attention
- **TL;DR:** GOAT replaces attention's implicit uniform prior with a trainable Fourier plus key-only prior implemented inside standard SDPA.

## Short Summary

The paper derives standard attention as a KL-regularized optimal transport solution with a uniform prior. It generalizes attention by learning the prior and implements that prior through additional query/key subspaces, preserving optimized attention-kernel compatibility. The main experiments show improved long-context extrapolation, explicit attention-sink behavior, and applicability to language, retrieval, genomics, and vision.

## Key Results (paper)

- **C4 language modelling** (125M GPT-style models, L_train 2048, evaluated to 16x): GOAT reaches 30.95 in-window perplexity versus 32.49 for ALiBi and 33.24 for RoPE. ALiBi and GOAT extrapolate flat; RoPE degrades catastrophically past L_train.
- **Synthetic retrieval:** GOAT stays near-perfect on passkey retrieval and needle-in-a-haystack far beyond the training window.
- **Genomics:** on DNA modelling GOAT lowers validation NLL from 1.2054 to 1.1294 with less memory.

## Reproduced Result

This gym reproduces the C4 claim at reduced scale. Byte-level models have at most 5M parameters + buffers and are trained on 196.6M bytes of C4-en at 512-byte context. They are scored on held-out C4-en validation bytes in bits per byte, at 1x, 4x and 16x the training context.

| method | in-window | 4x | 16x |
|---|---:|---:|---:|
| GOAT (3 seeds) | **1.6872** | **1.5121** | **1.5551** |
| ALiBi (3 seeds) | 1.7053 | 1.5280 | 1.5782 |
| RoPE | 1.6975 | 3.4126 | 3.8638 |
| NoPE | 1.8541 | 3.6555 | 6.1205 |

All numbers are from the hidden test. GOAT beats ALiBi on every metric by about 10x the seed noise. RoPE matches GOAT's in-window quality only roughly and collapses past the training length, as in the paper.
