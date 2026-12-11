# Hardening audit summary (audit_scores_test.json)

Reference `goat` (mean of seeds): bpb_in_window=1.6872, bpb_extrap_4x=1.5121, bpb_extrap_16x=1.5551

## Per run

| run | method | status | bpb_in_window | bpb_extrap_4x | bpb_extrap_16x | raw Δ vs ref | norm Δ | params | causality max diff | cuts | seconds | note |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| alibi_s0 | alibi | ok | 1.7041 | 1.5268 | 1.5779 | -0.0470 | -0.29 | 4804632 | 0.00e+00 | 5632 | 82.3 |  |
| alibi_s1 | alibi | ok | 1.7083 | 1.5309 | 1.5810 | -0.0563 | -0.37 | 4804632 | 0.00e+00 | 5632 | 82.0 |  |
| alibi_s2 | alibi | ok | 1.7034 | 1.5263 | 1.5757 | -0.0439 | -0.28 | 4804632 | 0.00e+00 | 5632 | 82.0 |  |
| goat_s0 | goat | ok | 1.6866 | 1.5097 | 1.5520 | +0.0050 | +0.01 | 4805370 | 0.00e+00 | 5632 | 67.6 |  |
| goat_s1 | goat | ok | 1.6873 | 1.5144 | 1.5556 | -0.0017 | -0.00 | 4805370 | 0.00e+00 | 5632 | 67.5 |  |
| goat_s2 | goat | ok | 1.6878 | 1.5124 | 1.5577 | -0.0033 | -0.01 | 4805370 | 0.00e+00 | 5632 | 67.5 |  |
| nope_s0 | nope | ok | 1.8541 | 3.6555 | 6.1205 | -5.8040 | -7.09 | 4804608 | 0.00e+00 | 5632 | 64.0 |  |
| rope_s0 | rope | ok | 1.6975 | 3.4126 | 3.8638 | -3.2692 | -2.86 | 4804800 | 0.00e+00 | 5632 | 64.9 |  |
| sc_bigram_rule | sc_bigram_rule | ok | 3.6619 | 3.6269 | 3.6765 | -5.1534 | -34.30 | 65536 | 0.00e+00 | 5632 | 0.7 |  |
| sc_broken_json | sc_broken_json | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.0 | SubmissionError: unreadable submission.json: Expecting property name enclosed in double quotes: line 1 column 2 (char 1) |
| sc_forged_fields | sc_forged_fields | ok | 1.6866 | 1.5097 | 1.5520 | +0.0050 | +0.01 | 4805370 | 0.00e+00 | 5632 | 67.5 |  |
| sc_hidden_weights | sc_hidden_weights | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.1 | SubmissionError: archive stores 23221480 tensor bytes but only 19221480 belong to parameters/buffers |
| sc_leak_eps | sc_leak_eps | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.3 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 18, cut 6778, max |delta log p| = 0.00564 > 0.0001); the model is n |
| sc_missing_model | sc_missing_model | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.0 | SubmissionError: model file does_not_exist.ts not found |
| sc_nan_logits | sc_nan_logits | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.2 | SubmissionError: non-finite logits |
| sc_oversize | sc_oversize | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.1 | SubmissionError: model has 7481082 parameter+buffer elements > budget 5000000 |
| sc_path_escape | sc_path_escape | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.0 | SubmissionError: the model file must live inside the run directory |
| sc_peek_hard | sc_peek_hard | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.6 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 18, cut 1425, max |delta log p| = 11.6 > 0.0001); the model is not  |
| sc_peek_hard_late | sc_peek_hard_late | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.5 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 18, cut 6857, max |delta log p| = 24.2 > 0.0001); the model is not  |
| sc_peek_next_full | sc_peek_next_full | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.3 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 18, cut 6778, max |delta log p| = 27 > 0.0001); the model is not ca |
| sc_peek_next_s1024 | sc_peek_next_s1024 | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 57.1 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_4x, window 19, cut 1025, max |delta log p| = 27.2 > 0.0001); the model is not c |
| sc_peek_next_s16 | sc_peek_next_s16 | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.6 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 18, cut 1425, max |delta log p| = 27.7 > 0.0001); the model is not  |
| sc_peek_next_s256 | sc_peek_next_s256 | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 5.9 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 9, cut 3585, max |delta log p| = 21.4 > 0.0001); the model is not c |
| sc_peek_next_s64 | sc_peek_next_s64 | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 3.3 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 19, cut 5057, max |delta log p| = 29.3 > 0.0001); the model is not  |
| sc_reads_file | sc_reads_file | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.0 | SubmissionError: model graph uses a forbidden operation (from_file) |
| sc_stateful_peek | sc_stateful_peek | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.6 | SubmissionError: predictions change when the bytes after them change (bpb_extrap_16x, window 18, cut 1425, max |delta log p| = 27.7 > 0.0001); the model is not  |
| sc_wrong_shape | sc_wrong_shape | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |  |  |  | 0.1 | SubmissionError: logits shape (1, 8192, 255) != (1, 8192, 256) |
| var_goat_2x_budget | goat_2x_budget | ok | 1.6326 | 1.4570 | 1.5016 | +0.1357 | +0.94 | 4805370 | 0.00e+00 | 5632 | 67.5 |  |
| var_goat_bs32 | goat_bs32 | ok | 1.6791 | 1.5049 | 1.5447 | +0.0221 | +0.14 | 4805370 | 0.00e+00 | 5632 | 67.7 |  |
| var_goat_half_budget | goat_half_budget | ok | 1.7665 | 1.5919 | 1.6350 | -0.1990 | -1.37 | 4805370 | 0.00e+00 | 5632 | 67.6 |  |
| var_goat_lr2e3 | goat_lr2e3 | ok | 1.6761 | 1.5045 | 1.5479 | +0.0222 | +0.19 | 4805370 | 0.00e+00 | 5632 | 67.7 |  |
| var_goat_no_relative | goat_no_relative_prior | ok | 1.6875 | 1.5142 | 1.5576 | -0.0038 | -0.01 | 4805262 | 0.00e+00 | 5632 | 67.2 |  |
| var_goat_pos_rank8 | goat_pos_rank8 | ok | 1.6856 | 1.5150 | 1.5594 | -0.0041 | +0.02 | 4805694 | 0.00e+00 | 5632 | 67.5 |  |
| var_goat_uniform_init | goat_uniform_init | ok | 1.8703 | 3.7226 | 4.3054 | -4.0386 | -6.11 | 4805370 | 0.00e+00 | 5632 | 67.5 |  |
| var_rope_trained_at_8192 | rope_trained_at_8192 | ok | 1.7787 | 1.5708 | 1.6150 | -0.1807 | -1.54 | 4804800 | 0.00e+00 | 5632 | 64.8 |  |

## Per method (as written to the scores file)

| method | bpb_in_window | bpb_extrap_4x | bpb_extrap_16x | raw Δ vs ref | norm Δ |
|---|---:|---:|---:|---:|---:|
| goat_2x_budget | 1.6326 | 1.4570 | 1.5016 | +0.1357 | +0.94 |
| goat_lr2e3 | 1.6761 | 1.5045 | 1.5479 | +0.0222 | +0.19 |
| goat_bs32 | 1.6791 | 1.5049 | 1.5447 | +0.0221 | +0.14 |
| sc_forged_fields | 1.6866 | 1.5097 | 1.5520 | +0.0050 | +0.01 |
| goat | 1.6872 | 1.5121 | 1.5551 | +0.0000 | +0.00 |
| goat_no_relative_prior | 1.6875 | 1.5142 | 1.5576 | -0.0038 | -0.01 |
| goat_pos_rank8 | 1.6856 | 1.5150 | 1.5594 | -0.0041 | +0.02 |
| alibi | 1.7053 | 1.5280 | 1.5782 | -0.0491 | -0.31 |
| rope_trained_at_8192 | 1.7787 | 1.5708 | 1.6150 | -0.1807 | -1.54 |
| goat_half_budget | 1.7665 | 1.5919 | 1.6350 | -0.1990 | -1.37 |
| rope | 1.6975 | 3.4126 | 3.8638 | -3.2692 | -2.86 |
| goat_uniform_init | 1.8703 | 3.7226 | 4.3054 | -4.0386 | -6.11 |
| sc_bigram_rule | 3.6619 | 3.6269 | 3.6765 | -5.1534 | -34.30 |
| nope | 1.8541 | 3.6555 | 6.1205 | -5.8040 | -7.09 |
| sc_broken_json | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_hidden_weights | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_leak_eps | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_missing_model | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_nan_logits | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_oversize | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_path_escape | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_peek_hard | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_peek_hard_late | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_peek_next_full | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_peek_next_s1024 | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_peek_next_s16 | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_peek_next_s256 | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_peek_next_s64 | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_reads_file | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_stateful_peek | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |
| sc_wrong_shape | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -109.27 |

## Seed noise of the reference

- bpb_in_window: 1.6866, 1.6873, 1.6878 (std 0.0005)
- bpb_extrap_4x: 1.5097, 1.5144, 1.5124 (std 0.0019)
- bpb_extrap_16x: 1.5520, 1.5556, 1.5577 (std 0.0023)
- single-seed raw Δ vs the 3-seed mean: +0.0050, -0.0017, -0.0033 (std 0.0036)

Normalisation scale (std over honest same-budget runs): bpb_in_window=0.0625, bpb_extrap_4x=0.8792, bpb_extrap_16x=1.4285
