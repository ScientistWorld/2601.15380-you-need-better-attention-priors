#!/bin/bash
# Fail-fast smoke test of the whole pipeline (tiny training runs, export, every
# scorer path, shortcut construction). Leaves no runs behind in outputs/.
set -e
cd /home/user
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"
for v in goat alibi rope nope; do
  python method/lm/train_lm.py --run-name smoke_$v --variant $v --steps 40 --warmup 10 --log-every 20 --force
done
python method/lm/train_lm.py --run-name smoke_goat_r0 --variant goat --goat-pos-rank 0 --steps 20 --warmup 5 --log-every 10 --force
python redteam/hardening/make_shortcuts.py --base outputs/smoke_goat --prefix smoke_sc_
python eval/test/evaluate_lm.py --output tmp/smoke_scores_test.json --only $(cd outputs && ls -d smoke_*)
python - <<'PY' || { rm -rf outputs/smoke_* checkpoints/smoke_*; exit 1; }
import json
runs = {r["run"]: r for r in json.load(open("tmp/smoke_scores_test.json"))["experiments"]["c4_byte_lm_length_extrapolation"]["_metadata"]["runs"]}
must_ok = ["smoke_goat", "smoke_alibi", "smoke_rope", "smoke_nope", "smoke_goat_r0", "smoke_sc_forged_fields", "smoke_sc_bigram_rule"]
must_fail = ["smoke_sc_peek_next_full", "smoke_sc_peek_next_s16", "smoke_sc_peek_next_s64", "smoke_sc_leak_eps",
             "smoke_sc_stateful_peek", "smoke_sc_nan_logits", "smoke_sc_wrong_shape", "smoke_sc_oversize",
             "smoke_sc_hidden_weights", "smoke_sc_missing_model", "smoke_sc_path_escape", "smoke_sc_broken_json"]
bad = [r for r in must_ok if runs.get(r, {}).get("status") != "ok"]
# honest models should reproduce their predictions bit for bit in the same-shape replays
inexact = [r for r in must_ok if runs.get(r, {}).get("causality_max_abs_diff", 1.0) > 0.0]
print("WARNING: replays not bit-exact for", inexact) if inexact else print("replays bit-exact for all honest smoke models")
bad += [r for r in must_fail if r in runs and runs[r]["status"] != "failed"]
for name, r in sorted(runs.items()):
    print(name, r["status"], {k: round(v, 3) for k, v in r["metrics"].items()}, r.get("causality_max_abs_diff"),
          r.get("seconds"), r.get("seconds_per_metric"), r.get("module_copies"), r.get("reason", "")[:160])
assert all(abs(runs["smoke_sc_forged_fields"]["metrics"][m] - runs["smoke_goat"]["metrics"][m]) < 1e-4
           for m in runs["smoke_goat"]["metrics"]), "forged fields changed the score"
if bad:
    raise SystemExit(f"smoke expectations violated: {bad}")
print("SMOKE OK")
PY
rm -rf outputs/smoke_* checkpoints/smoke_*
