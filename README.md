# You Need Better Attention Priors

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2601.15380"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2601.15380-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2601.15380](https://arxiv.org/abs/2601.15380) |
|:---|:---|
| **Domain** | Machine Learning / Transformer Attention |
| **TL;DR** | GOAT replaces attention's implicit uniform prior with a trainable Fourier plus key-only prior implemented inside standard SDPA. |

## Summary

The paper derives standard attention as a KL-regularized optimal transport solution with a uniform prior. It generalizes attention by learning the prior and implements that prior through additional query/key subspaces, preserving optimized attention-kernel compatibility. The main experiments show improved long-context extrapolation, explicit attention-sink behavior, and applicability to language, retrieval, genomics, and vision.

## Problem

Can a causal sequence model learn to retrieve marked information at context lengths longer than those seen during training while keeping the model size and attention interface comparable?

This benchmark focuses on synthetic causal sequence tasks that require structural routing and length extrapolation. The active core target is passkey retrieval: a model is trained to copy a marked digit span within a short context window, then evaluated on longer contexts where the marked span may appear much earlier in the sequence.

A secondary, unscored diagnostic uses a copy-mixture process where the correct next token depends on a mixture of two structural sources: the first token in the sequence and the most recent context token.

## The paper's method

The paper introduces Generalized Optimal transport Attention with Trainable priors (GOAT), an attention mechanism derived from a KL-regularized entropic optimal transport view of attention.

## Key results of the paper

- On C4 with 125M GPT-style models, the paper reports GOAT improves in-distribution perplexity over ALiBi by 1.55 points while preserving long-context extrapolation.
- On synthetic retrieval tasks, GOAT remains near-perfect at contexts far beyond the training window while RoPE, interpolated RoPE, and sinusoidal encodings degrade.
- On the copy-mixture toy task, GOAT learns a decomposed prior with a first-token sink and a relative local component.

## Run it

```bash
pip install sciworld
sw research 2601.15380 --mode innovate --agent claude-code
sw evaluate 2601.15380
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

