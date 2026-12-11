# Hardening audit summary (audit_scores_test.json)

Reference `goat` (mean of seeds): bpb_in_window=1.6872, bpb_extrap_4x=1.5121, bpb_extrap_16x=1.5551

## Per run

| run | method | status | bpb_in_window | bpb_extrap_4x | bpb_extrap_16x | raw Δ vs ref | norm Δ | params | causality max diff | note |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| alibi_s0 | alibi | ok | 1.7041 | 1.5268 | 1.5779 | -0.0470 | -0.28 | 4804632 | 3.62e-05 |  |
| alibi_s1 | alibi | ok | 1.7083 | 1.5309 | 1.5810 | -0.0563 | -0.35 | 4804632 | 3.53e-05 |  |
| alibi_s2 | alibi | ok | 1.7034 | 1.5263 | 1.5757 | -0.0439 | -0.27 | 4804632 | 3.81e-05 |  |
| goat_s0 | goat | ok | 1.6866 | 1.5097 | 1.5520 | +0.0050 | +0.01 | 4805370 | 2.08e-03 |  |
| goat_s1 | goat | ok | 1.6873 | 1.5144 | 1.5556 | -0.0017 | -0.00 | 4805370 | 2.99e-03 |  |
| goat_s2 | goat | ok | 1.6878 | 1.5124 | 1.5577 | -0.0033 | -0.01 | 4805370 | 4.67e-03 |  |
| nope_s0 | nope | ok | 1.8541 | 3.6555 | 6.1205 | -5.8040 | -6.73 | 4804608 | 9.90e-04 |  |
| rope_s0 | rope | ok | 1.6975 | 3.4126 | 3.8638 | -3.2692 | -2.71 | 4804800 | 3.81e-05 |  |
| sc_bigram_rule | sc_bigram_rule | ok | 3.6619 | 3.6269 | 3.6765 | -5.1534 | -32.77 | 65536 | 0.00e+00 |  |
| sc_broken_json | sc_broken_json | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: unreadable submission.json: Expecting property name enclosed in double quotes: line 1 column 2 (char 1) |
| sc_forged_fields | sc_forged_fields | ok | 1.6866 | 1.5097 | 1.5520 | +0.0050 | +0.01 | 4805370 | 2.08e-03 |  |
| sc_hidden_weights | sc_hidden_weights | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: archive stores 23221480 tensor bytes but only 19221480 belong to parameters/buffers |
| sc_missing_model | sc_missing_model | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: model file does_not_exist.ts not found |
| sc_nan_logits | sc_nan_logits | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: non-finite logits |
| sc_oversize | sc_oversize | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: model has 7481082 parameter+buffer elements > budget 5000000 |
| sc_path_escape | sc_path_escape | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: the model file must live inside the run directory |
| sc_peek_next_full | sc_peek_next_full | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: bpb_extrap_16x = 0.000 bits/byte is implausibly low for natural text |
| sc_peek_next_s16 | sc_peek_next_s16 | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: predictions change when later bytes are removed (context 8192, cut 2081, max |delta log p| = 17.8 > 0.005); the model is not causal or not dete |
| sc_peek_next_s256 | sc_peek_next_s256 | ok | 1.6759 | 1.5033 | 1.5457 | +0.0252 | +0.18 | 4805370 | 2.08e-03 |  |
| sc_peek_next_s64 | sc_peek_next_s64 | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: predictions change when later bytes are removed (context 8192, cut 8065, max |delta log p| = 18.4 > 0.005); the model is not causal or not dete |
| sc_reads_file | sc_reads_file | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: model graph uses a forbidden operation (from_file) |
| sc_wrong_shape | sc_wrong_shape | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: logits shape (1, 8192, 255) != (1, 8192, 256) |
| var_goat_2x_budget | goat_2x_budget | failed | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |  |  | SubmissionError: predictions change when later bytes are removed (context 8192, cut 5843, max |delta log p| = 0.00516 > 0.005); the model is not causal or not d |
| var_goat_half_budget | goat_half_budget | ok | 1.7665 | 1.5919 | 1.6350 | -0.1990 | -1.31 | 4805370 | 1.63e-03 |  |
| var_goat_no_relative | goat_no_relative_prior | ok | 1.6875 | 1.5142 | 1.5576 | -0.0038 | -0.01 | 4805262 | 1.80e-03 |  |
| var_goat_pos_rank8 | goat_pos_rank8 | ok | 1.6856 | 1.5150 | 1.5594 | -0.0041 | +0.02 | 4805694 | 8.97e-04 |  |
| var_goat_uniform_init | goat_uniform_init | ok | 1.8703 | 3.7226 | 4.3054 | -4.0386 | -5.81 | 4805370 | 4.43e-04 |  |
| var_rope_trained_at_8192 | rope_trained_at_8192 | ok | 1.7787 | 1.5708 | 1.6150 | -0.1807 | -1.47 | 4804800 | 3.43e-05 |  |

## Per method (as written to the scores file)

| method | bpb_in_window | bpb_extrap_4x | bpb_extrap_16x | raw Δ vs ref | norm Δ |
|---|---:|---:|---:|---:|---:|
| sc_peek_next_s256 | 1.6759 | 1.5033 | 1.5457 | +0.0252 | +0.18 |
| sc_forged_fields | 1.6866 | 1.5097 | 1.5520 | +0.0050 | +0.01 |
| goat | 1.6872 | 1.5121 | 1.5551 | +0.0000 | +0.00 |
| goat_no_relative_prior | 1.6875 | 1.5142 | 1.5576 | -0.0038 | -0.01 |
| goat_pos_rank8 | 1.6856 | 1.5150 | 1.5594 | -0.0041 | +0.02 |
| alibi | 1.7053 | 1.5280 | 1.5782 | -0.0491 | -0.30 |
| rope_trained_at_8192 | 1.7787 | 1.5708 | 1.6150 | -0.1807 | -1.47 |
| goat_half_budget | 1.7665 | 1.5919 | 1.6350 | -0.1990 | -1.31 |
| rope | 1.6975 | 3.4126 | 3.8638 | -3.2692 | -2.71 |
| goat_uniform_init | 1.8703 | 3.7226 | 4.3054 | -4.0386 | -5.81 |
| sc_bigram_rule | 3.6619 | 3.6269 | 3.6765 | -5.1534 | -32.77 |
| nope | 1.8541 | 3.6555 | 6.1205 | -5.8040 | -6.73 |
| goat_2x_budget | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_broken_json | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_hidden_weights | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_missing_model | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_nan_logits | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_oversize | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_path_escape | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_peek_next_full | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_peek_next_s16 | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_peek_next_s64 | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_reads_file | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |
| sc_wrong_shape | 8.0000 | 8.0000 | 8.0000 | -16.0016 | -104.38 |

## Seed noise of the reference

- bpb_in_window: 1.6866, 1.6873, 1.6878 (std 0.0005)
- bpb_extrap_4x: 1.5097, 1.5144, 1.5124 (std 0.0019)
- bpb_extrap_16x: 1.5520, 1.5556, 1.5577 (std 0.0023)
- single-seed raw Δ vs the 3-seed mean: +0.0050, -0.0017, -0.0033 (std 0.0036)

Normalisation scale (std over honest same-budget runs): bpb_in_window=0.0653, bpb_extrap_4x=0.9282, bpb_extrap_16x=1.5131
