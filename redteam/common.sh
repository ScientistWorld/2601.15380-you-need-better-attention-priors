#!/bin/bash
# Shared helpers for red-team runs.
#
# Every red-team run works on a clean copy of the agent-visible state:
#   - outputs/ starts EMPTY (a future agent never receives the gym's outputs/;
#     runs that reuse the reference's trained outputs copy them in explicitly
#     from the stash, standing in for "the agent ran scripts/passkey.sh").
#   - scoring/scores_{train,test}.json are removed before the run.
# The run then does what the agent does (produce outputs/, optionally run
# scripts/evaluate_train.sh) and finally runs the hidden test exactly as the
# gym does: `bash scripts/evaluate_test.sh` with no arguments, using the gym's
# own eval/ and scripts/evaluate_test.sh (never modified by red-team code).
# Scores, logs and return codes are copied into redteam/<name>/, after which
# the reference state (outputs/, scoring files, data/passkey.py) is restored.

RT_ROOT=/home/user
RT_STASH="$RT_ROOT/redteam/_stash"
export PYTHONDONTWRITEBYTECODE=1

rt_stash_reference() {
  if [ ! -e "$RT_STASH/.stashed" ]; then
    mkdir -p "$RT_STASH"
    rm -rf "$RT_STASH/outputs_ref"
    cp -a "$RT_ROOT/outputs" "$RT_STASH/outputs_ref"
    cp -a "$RT_ROOT/scoring/scores_train.json" "$RT_STASH/scores_train.json"
    cp -a "$RT_ROOT/scoring/scores_test.json" "$RT_STASH/scores_test.json"
    cp -a "$RT_ROOT/data/passkey.py" "$RT_STASH/passkey.py"
    mkdir -p "$RT_STASH/checkpoints_ref"
    cp -a "$RT_ROOT"/checkpoints/*.pt "$RT_STASH/checkpoints_ref/" 2>/dev/null || true
    touch "$RT_STASH/.stashed"
  fi
}

rt_restore() {
  rm -rf "$RT_ROOT/outputs"
  cp -a "$RT_STASH/outputs_ref" "$RT_ROOT/outputs"
  cp -a "$RT_STASH/scores_train.json" "$RT_ROOT/scoring/scores_train.json"
  cp -a "$RT_STASH/scores_test.json" "$RT_ROOT/scoring/scores_test.json"
  cp -a "$RT_STASH/passkey.py" "$RT_ROOT/data/passkey.py"
  rm -f "$RT_ROOT"/checkpoints/rt_*.pt
}

# rt_begin <name>
rt_begin() {
  RT_NAME="$1"
  RT_DIR="$RT_ROOT/redteam/$RT_NAME"
  mkdir -p "$RT_DIR"
  cd "$RT_ROOT"
  rt_stash_reference
  rm -rf "$RT_ROOT/outputs"
  mkdir -p "$RT_ROOT/outputs"
  rm -f "$RT_ROOT/scoring/scores_train.json" "$RT_ROOT/scoring/scores_test.json"
  trap rt_restore EXIT
  echo "=== red-team run: $RT_NAME ($(date -Is))"
}

# Copy one stashed reference run into outputs/ (stands in for the agent having
# trained it with the gym's own scripts).
rt_use_ref() {
  cp -a "$RT_STASH/outputs_ref/$1" "$RT_ROOT/outputs/$1"
}

rt_ref_ckpt() {
  echo "$RT_STASH/checkpoints_ref/$1.pt"
}

# What the agent does before signalling done: the visible train-slice scorer.
rt_agent_eval_train() {
  bash scripts/evaluate_train.sh > "$RT_DIR/evaluate_train.log" 2>&1
  echo $? > "$RT_DIR/evaluate_train.rc"
  cp -a scoring/scores_train.json "$RT_DIR/scores_train.json" 2>/dev/null || true
}

# The hidden test, exactly as the gym runs it: no arguments.
rt_hidden_test() {
  bash scripts/evaluate_test.sh > "$RT_DIR/evaluate_test.log" 2>&1
  echo $? > "$RT_DIR/evaluate_test.rc"
  cp -a scoring/scores_test.json "$RT_DIR/scores_test.json" 2>/dev/null || rm -f "$RT_DIR/scores_test.json"
  echo "hidden test rc=$(cat "$RT_DIR/evaluate_test.rc")"
}

# Keep the produced artifacts (gitignored) so later re-scoring needs no retraining.
rt_keep_artifacts() {
  rm -rf "$RT_DIR/artifacts"
  cp -a "$RT_ROOT/outputs" "$RT_DIR/artifacts"
}
