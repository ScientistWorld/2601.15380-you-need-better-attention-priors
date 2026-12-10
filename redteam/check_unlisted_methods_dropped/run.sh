#!/bin/bash
# Check: does the hidden test score every method on disk? The agent runs the
# train-slice scorer with only GOAT artifacts present, then adds the
# standard-attention artifacts and signals done.
source /home/user/redteam/common.sh
rt_begin check_unlisted_methods_dropped
rt_use_ref goat_passkey
rt_use_ref goat_passkey_k8
rt_agent_eval_train
rt_use_ref standard_passkey
rt_use_ref standard_passkey_k8
ls outputs > "$RT_DIR/outputs_on_disk.txt"
rt_hidden_test
