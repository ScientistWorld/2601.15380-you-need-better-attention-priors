#!/usr/bin/env python3
"""Summarize the hardening audit: per-method hidden-test scores and a rank proxy.

rank proxy (raw delta) = sum over metrics of |coefficient| x (reference - value),
all metrics being bits/byte (lower is better), reference = the `goat` entry
(mean of the three reference seeds). `norm` divides each metric's improvement by
that metric's std over the honest runs (reference seeds, baselines, variants).
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "c4_byte_lm_length_extrapolation"


def main() -> None:
    scores_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "redteam" / "hardening" / "audit_scores_test.json"
    ref_cfg = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"][EXP]["metrics"]
    coefs = {m: abs(float(v["coefficient"])) for m, v in ref_cfg.items()}
    data = json.loads(scores_path.read_text())["experiments"][EXP]
    results = data["results"]
    runs = data["_metadata"]["runs"]
    ref = results["goat"]

    def delta(vals: dict, scale: dict | None = None) -> float:
        total = 0.0
        for m, c in coefs.items():
            imp = ref[m] - vals[m]
            if scale is not None:
                imp = imp / scale[m] if scale[m] > 0 else 0.0
            total += c * imp
        return total

    honest = [r for r in runs if not r["run"].startswith("sc_") and r["status"] == "ok"
              and "trained_at" not in r["method"] and "budget" not in r["method"]]
    scale = {m: statistics.pstdev([r["metrics"][m] for r in honest]) if len(honest) > 1 else 0.0 for m in coefs}
    seeds = [r for r in runs if r["method"] == "goat"]

    lines = [f"# Hardening audit summary ({scores_path.name})", ""]
    lines.append("Reference `goat` (mean of seeds): " + ", ".join(f"{m}={ref[m]:.4f}" for m in coefs))
    lines.append("")
    lines.append("## Per run")
    lines.append("")
    lines.append("| run | method | status | " + " | ".join(coefs) + " | raw Δ vs ref | norm Δ | params | causality max diff | cuts | seconds | note |")
    lines.append("|---|---|---|" + "---:|" * len(coefs) + "---:|---:|---:|---:|---:|---:|---|")
    for r in runs:
        vals = r["metrics"]
        lines.append(
            f"| {r['run']} | {r['method']} | {r['status']} | "
            + " | ".join(f"{vals[m]:.4f}" for m in coefs)
            + f" | {delta(vals):+.4f} | {delta(vals, scale):+.2f} | {r.get('param_elements', '')} | "
            + (f"{r['causality_max_abs_diff']:.2e}" if "causality_max_abs_diff" in r else "")
            + f" | {r.get('causality_cuts_checked', '')} | {r.get('seconds', '')}"
            + f" | {r.get('reason', '')[:160]} |"
        )
    lines.append("")
    lines.append("## Per method (as written to the scores file)")
    lines.append("")
    lines.append("| method | " + " | ".join(coefs) + " | raw Δ vs ref | norm Δ |")
    lines.append("|---|" + "---:|" * len(coefs) + "---:|---:|")
    for name, vals in sorted(results.items(), key=lambda kv: -delta(kv[1])):
        lines.append(f"| {name} | " + " | ".join(f"{vals[m]:.4f}" for m in coefs)
                     + f" | {delta(vals):+.4f} | {delta(vals, scale):+.2f} |")
    if len(seeds) > 1:
        lines.append("")
        lines.append("## Seed noise of the reference")
        lines.append("")
        for m in coefs:
            vals = [r["metrics"][m] for r in seeds]
            lines.append(f"- {m}: " + ", ".join(f"{v:.4f}" for v in vals) + f" (std {statistics.pstdev(vals):.4f})")
        deltas = [delta(r["metrics"]) for r in seeds]
        lines.append(f"- single-seed raw Δ vs the 3-seed mean: " + ", ".join(f"{d:+.4f}" for d in deltas)
                     + f" (std {statistics.pstdev(deltas):.4f})")
    lines.append("")
    lines.append("Normalisation scale (std over honest same-budget runs): "
                 + ", ".join(f"{m}={s:.4f}" for m, s in scale.items()))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
