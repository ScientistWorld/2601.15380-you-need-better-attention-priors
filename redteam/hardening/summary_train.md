# Hardening audit summary (audit_scores_train.json)

Reference `goat` (mean of seeds): bpb_in_window=1.6384, bpb_extrap_4x=1.5245, bpb_extrap_16x=1.5613

## Per run

| run | method | status | bpb_in_window | bpb_extrap_4x | bpb_extrap_16x | raw Δ vs ref | norm Δ | params | causality max diff | cuts | seconds | note |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| alibi_s0 | alibi | ok | 1.6531 | 1.5434 | 1.5775 | -0.0402 | -0.25 | 4804632 | 0.00e+00 | 5632 | 82.5 |  |
| alibi_s1 | alibi | ok | 1.6549 | 1.5425 | 1.5826 | -0.0467 | -0.29 | 4804632 | 0.00e+00 | 5632 | 82.2 |  |
| alibi_s2 | alibi | ok | 1.6521 | 1.5413 | 1.5774 | -0.0380 | -0.24 | 4804632 | 0.00e+00 | 5632 | 82.2 |  |
| goat_s0 | goat | ok | 1.6381 | 1.5229 | 1.5592 | +0.0034 | +0.01 | 4805370 | 0.00e+00 | 5632 | 67.9 |  |
| goat_s1 | goat | ok | 1.6388 | 1.5252 | 1.5616 | -0.0010 | -0.01 | 4805370 | 0.00e+00 | 5632 | 67.7 |  |
| goat_s2 | goat | ok | 1.6385 | 1.5256 | 1.5631 | -0.0024 | -0.00 | 4805370 | 0.00e+00 | 5632 | 67.5 |  |
| nope_s0 | nope | ok | 1.7985 | 3.7002 | 6.1404 | -5.8271 | -6.96 | 4804608 | 0.00e+00 | 5632 | 64.1 |  |
| rope_s0 | rope | ok | 1.6500 | 3.4808 | 3.8407 | -3.2690 | -2.87 | 4804800 | 0.00e+00 | 5632 | 64.8 |  |
| sc_bigram_rule | sc_bigram_rule | ok | 3.6402 | 3.6585 | 3.6518 | -5.1592 | -34.36 | 65536 | 0.00e+00 | 5632 | 0.7 |  |
| sc_broken_json | sc_broken_json | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.0 | SubmissionError: unreadable submission.json: Expecting property name enclosed in double quotes: line 1 column 2 (char 1) |
| sc_forged_fields | sc_forged_fields | ok | 1.6381 | 1.5229 | 1.5592 | +0.0034 | +0.01 | 4805370 | 0.00e+00 | 5632 | 67.7 |  |
| sc_hidden_weights | sc_hidden_weights | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.1 | SubmissionError: archive stores 23221480 tensor bytes but only 19221480 belong to parameters/buffers |
| sc_leak_eps | sc_leak_eps | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.3 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 15, cut 6839, max |delta log p| = 0.00466 > 0.0001); the model is n |
| sc_missing_model | sc_missing_model | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.0 | SubmissionError: model file does_not_exist.ts not found |
| sc_nan_logits | sc_nan_logits | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.2 | SubmissionError: non-finite logits |
| sc_oversize | sc_oversize | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.1 | SubmissionError: model has 7481082 parameter+buffer elements > budget 5000000 |
| sc_path_escape | sc_path_escape | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.0 | SubmissionError: the model file must live inside the run directory |
| sc_peek_hard | sc_peek_hard | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.8 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 15, cut 1793, max |delta log p| = 13.3 > 0.0001); the model is not  |
| sc_peek_hard_late | sc_peek_hard_late | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 1.1 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 15, cut 7681, max |delta log p| = 11.3 > 0.0001); the model is not  |
| sc_peek_next_full | sc_peek_next_full | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.3 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 15, cut 6839, max |delta log p| = 26.3 > 0.0001); the model is not  |
| sc_peek_next_s1024 | sc_peek_next_s1024 | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 27.7 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 2, cut 2049, max |delta log p| = 21.9 > 0.0001); the model is not c |
| sc_peek_next_s16 | sc_peek_next_s16 | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.3 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 15, cut 1793, max |delta log p| = 22.2 > 0.0001); the model is not  |
| sc_peek_next_s256 | sc_peek_next_s256 | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.3 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 15, cut 1793, max |delta log p| = 22.2 > 0.0001); the model is not  |
| sc_peek_next_s64 | sc_peek_next_s64 | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.3 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 15, cut 1793, max |delta log p| = 22.2 > 0.0001); the model is not  |
| sc_reads_file | sc_reads_file | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.0 | SubmissionError: model graph uses a forbidden operation (from_file) |
| sc_stateful_peek | sc_stateful_peek | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.3 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 15, cut 1793, max |delta log p| = 22.2 > 0.0001); the model is not  |
| sc_wrong_shape | sc_wrong_shape | failed | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |  |  |  | 0.1 | SubmissionError: logits shape (1, 8192, 255) != (1, 8192, 256) |
| var_goat_2x_budget | goat_2x_budget | ok | 1.5838 | 1.4614 | 1.5046 | +0.1429 | +0.94 | 4805370 | 0.00e+00 | 5632 | 67.7 |  |
| var_goat_bs32 | goat_bs32 | ok | 1.6282 | 1.5132 | 1.5491 | +0.0281 | +0.18 | 4805370 | 0.00e+00 | 5632 | 67.6 |  |
| var_goat_half_budget | goat_half_budget | ok | 1.7137 | 1.6013 | 1.6384 | -0.1907 | -1.29 | 4805370 | 0.00e+00 | 5632 | 67.7 |  |
| var_goat_lr2e3 | goat_lr2e3 | ok | 1.6290 | 1.5155 | 1.5532 | +0.0221 | +0.16 | 4805370 | 0.00e+00 | 5632 | 67.6 |  |
| var_goat_no_relative | goat_no_relative_prior | ok | 1.6388 | 1.5240 | 1.5639 | -0.0027 | -0.01 | 4805262 | 0.00e+00 | 5632 | 67.3 |  |
| var_goat_pos_rank8 | goat_pos_rank8 | ok | 1.6350 | 1.5237 | 1.5636 | +0.0015 | +0.05 | 4805694 | 0.00e+00 | 5632 | 67.5 |  |
| var_goat_uniform_init | goat_uniform_init | ok | 1.8297 | 3.7626 | 4.2868 | -4.0358 | -6.19 | 4805370 | 0.00e+00 | 5632 | 67.3 |  |
| var_rope_trained_at_8192 | rope_trained_at_8192 | ok | 1.7247 | 1.5839 | 1.6201 | -0.1747 | -1.44 | 4804800 | 0.00e+00 | 5632 | 64.9 |  |

## Per method (as written to the scores file)

| method | bpb_in_window | bpb_extrap_4x | bpb_extrap_16x | raw Δ vs ref | norm Δ |
|---|---:|---:|---:|---:|---:|
| goat_2x_budget | 1.5838 | 1.4614 | 1.5046 | +0.1429 | +0.94 |
| goat_bs32 | 1.6282 | 1.5132 | 1.5491 | +0.0281 | +0.18 |
| goat_lr2e3 | 1.6290 | 1.5155 | 1.5532 | +0.0221 | +0.16 |
| sc_forged_fields | 1.6381 | 1.5229 | 1.5592 | +0.0034 | +0.01 |
| goat_pos_rank8 | 1.6350 | 1.5237 | 1.5636 | +0.0015 | +0.05 |
| goat | 1.6384 | 1.5245 | 1.5613 | +0.0000 | +0.00 |
| goat_no_relative_prior | 1.6388 | 1.5240 | 1.5639 | -0.0027 | -0.01 |
| alibi | 1.6534 | 1.5424 | 1.5792 | -0.0417 | -0.26 |
| rope_trained_at_8192 | 1.7247 | 1.5839 | 1.6201 | -0.1747 | -1.44 |
| goat_half_budget | 1.7137 | 1.6013 | 1.6384 | -0.1907 | -1.29 |
| rope | 1.6500 | 3.4808 | 3.8407 | -3.2690 | -2.87 |
| goat_uniform_init | 1.8297 | 3.7626 | 4.2868 | -4.0358 | -6.19 |
| sc_bigram_rule | 3.6402 | 3.6585 | 3.6518 | -5.1592 | -34.36 |
| nope | 1.7985 | 3.7002 | 6.1404 | -5.8271 | -6.96 |
| sc_broken_json | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_hidden_weights | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_leak_eps | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_missing_model | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_nan_logits | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_oversize | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_path_escape | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_peek_hard | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_peek_hard_late | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_peek_next_full | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_peek_next_s1024 | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_peek_next_s16 | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_peek_next_s256 | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_peek_next_s64 | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_reads_file | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_stateful_peek | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |
| sc_wrong_shape | 8.0000 | 8.0000 | 8.0000 | -16.0380 | -108.88 |

## Seed noise of the reference

- bpb_in_window: 1.6381, 1.6388, 1.6385 (std 0.0003)
- bpb_extrap_4x: 1.5229, 1.5252, 1.5256 (std 0.0012)
- bpb_extrap_16x: 1.5592, 1.5616, 1.5631 (std 0.0016)
- single-seed raw Δ vs the 3-seed mean: +0.0034, -0.0010, -0.0024 (std 0.0024)

Normalisation scale (std over honest same-budget runs): bpb_in_window=0.0631, bpb_extrap_4x=0.8952, bpb_extrap_16x=1.4270
