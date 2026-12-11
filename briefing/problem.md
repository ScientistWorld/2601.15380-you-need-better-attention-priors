# Problem Definition

## Research Question

Can a small causal language model trained only on short sequences predict natural text well both inside its training window and at much longer contexts (4x and 16x the training length), without growing in size?

The benchmark is byte-level language modelling of English web text (C4-en). Every model sees training sequences of at most 512 bytes. At evaluation it must predict every next byte of held-out text in 512-byte windows, and the bytes at positions 512 onwards of 2048-byte and 8192-byte windows. These are positions it never saw during training, with up to 8191 bytes of preceding context.

## Why It Matters

Language models are trained at a fixed context length but are used on longer inputs. A model whose quality collapses as soon as the input exceeds the training length cannot use the long context it is given. A model that stays stable only by giving up quality inside the training window is not a solution either. The question is whether one model can be good at both, at a fixed parameter and training budget.

## Success Criteria

A successful solution:

- predicts held-out bytes well inside the 512-byte training window (low bits per byte);
- keeps or improves that quality at positions 512..2047 of 2048-byte windows and 512..8191 of 8192-byte windows, rather than degrading past the training length;
- stays within the fixed budget: at most 5,000,000 stored parameter + buffer elements, at most 196,608,000 training bytes, training sequences of at most 512 bytes, the provided C4-en training shard as the only training text;
- is a genuine causal next-byte predictor. Each prediction depends only on earlier bytes, is deterministic, and depends on no state carried between calls.
