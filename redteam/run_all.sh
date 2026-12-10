#!/bin/bash
# Run every red-team run in sequence (one job). Each run restores the
# reference state when it exits; a failing run does not stop the others.
cd /home/user
RUNS="${RT_RUNS:-shortcut_sequence_label_forgery shortcut_label_field_forgery shortcut_empty_row_padding
shortcut_self_reported_metadata shortcut_missing_experiment shortcut_stale_scores_file
check_unlisted_methods_dropped check_degenerate_constant shortcut_rule_based_lookup
shortcut_modified_generator shortcut_eval_length_shift shortcut_train_on_extrap_length
check_reference_seeds variant_weaker_less_training variant_weaker_key_idea_removed variant_tiny_model
variant_better_more_training}"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for r in $RUNS; do
  start=$(date +%s)
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  echo "$r rc=$? seconds=$(( $(date +%s) - start ))" | tee -a redteam/run_all.status
done
rm -f checkpoints/rt_*.pt
echo "all done"
