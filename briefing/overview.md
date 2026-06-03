# Overview

- **Paper ID:** 2601.15380
- **Title:** You Need Better Attention Priors
- **Domain:** Machine Learning / Transformer Attention
- **TL;DR:** GOAT replaces attention's implicit uniform prior with a trainable Fourier plus key-only prior implemented inside standard SDPA.

## Short Summary

The paper derives standard attention as a KL-regularized optimal transport solution with a uniform prior. It generalizes attention by learning the prior and implements that prior through additional query/key subspaces, preserving optimized attention-kernel compatibility. The main experiments show improved long-context extrapolation, explicit attention-sink behavior, and applicability to language, retrieval, genomics, and vision.

## Key Results

- On C4 with 125M GPT-style models, the paper reports GOAT improves in-distribution perplexity over ALiBi by 1.55 points while preserving long-context extrapolation.
- On synthetic retrieval tasks, GOAT remains near-perfect at contexts far beyond the training window while RoPE, interpolated RoPE, sinusoidal encodings, and ALiBi degrade.
- On the copy-mixture toy task, GOAT learns a decomposed prior with a first-token sink and a relative local component.

## Reproduced Result

This workspace reproduces the core long-context retrieval claim at reduced scale. A small GOAT causal model trained on 64-token passkey sequences reached 0.867 answer-token accuracy at 192 tokens, compared with 0.490 for a same-size standard-attention baseline, while using no dense prior-bias table.
