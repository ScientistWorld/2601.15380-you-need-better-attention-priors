#!/usr/bin/env python3
"""Evaluate run artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_summary(run_name: str) -> dict:
    path = ROOT / "outputs" / run_name / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing run summary: {path}")
    return json.loads(path.read_text())


def summary_exists(run_name: str) -> bool:
    return (ROOT / "outputs" / run_name / "summary.json").exists()


def load_predictions(run_name: str) -> list[dict]:
    path = ROOT / "outputs" / run_name / "predictions.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing run predictions: {path}")
    rows = []
    with path.open() as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "split" not in row or "prediction" not in row or "label" not in row:
                raise ValueError(f"Malformed prediction row {line_no} in {path}")
            if len(row["prediction"]) != len(row["label"]):
                raise ValueError(f"Prediction/label length mismatch on row {line_no} in {path}")
            rows.append(row)
    return rows


def accuracy_from_predictions(rows: list[dict], split: str) -> tuple[float, float]:
    split_rows = [row for row in rows if row["split"] == split]
    if not split_rows:
        raise ValueError(f"Missing prediction rows for split {split!r}")
    correct = 0
    total = 0
    exact = 0
    for row in split_rows:
        pred = row["prediction"]
        label = row["label"]
        correct += sum(int(p == y) for p, y in zip(pred, label))
        total += len(label)
        exact += int(all(p == y for p, y in zip(pred, label)))
    return correct / max(total, 1), exact / len(split_rows)


def passkey_scores(goat_run: str, baseline_run: str) -> dict:
    passkey_goat = load_summary(goat_run)
    passkey_baseline = load_summary(baseline_run)
    goat_predictions = load_predictions(goat_run)
    baseline_predictions = load_predictions(baseline_run)
    baseline_train_token, _ = accuracy_from_predictions(baseline_predictions, "train_length")
    baseline_extrap_token, baseline_extrap_exact = accuracy_from_predictions(baseline_predictions, "extrap_length")
    baseline_deep_token, _ = accuracy_from_predictions(baseline_predictions, "deep_extrap")
    goat_train_token, _ = accuracy_from_predictions(goat_predictions, "train_length")
    goat_extrap_token, goat_extrap_exact = accuracy_from_predictions(goat_predictions, "extrap_length")
    goat_deep_token, _ = accuracy_from_predictions(goat_predictions, "deep_extrap")
    return {
        "results": {
            "standard_attention": {
                "train_token_accuracy": baseline_train_token,
                "extrap_token_accuracy": baseline_extrap_token,
                "deep_extrap_token_accuracy": baseline_deep_token,
                "extrap_exact_accuracy": baseline_extrap_exact,
                "param_count_M": passkey_baseline["param_count_M"],
                "dense_bias_elements": passkey_baseline["dense_bias_elements"],
            },
            "goat": {
                "train_token_accuracy": goat_train_token,
                "extrap_token_accuracy": goat_extrap_token,
                "deep_extrap_token_accuracy": goat_deep_token,
                "extrap_exact_accuracy": goat_extrap_exact,
                "param_count_M": passkey_goat["param_count_M"],
                "dense_bias_elements": passkey_goat["dense_bias_elements"],
            },
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goat-run", default="goat_copy_mixture")
    parser.add_argument("--baseline-run", default="standard_copy_mixture")
    parser.add_argument("--passkey-goat-run", default="goat_passkey")
    parser.add_argument("--passkey-baseline-run", default="standard_passkey")
    parser.add_argument("--passkey8-goat-run", default="goat_passkey_k8")
    parser.add_argument("--passkey8-baseline-run", default="standard_passkey_k8")
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores.json"))
    args = parser.parse_args()

    if not (summary_exists(args.passkey_goat_run) and summary_exists(args.passkey_baseline_run)):
        raise FileNotFoundError("Missing passkey summaries; run scripts/passkey.sh before evaluation.")

    scores = {
        "experiments": {
            "passkey_long_context_retrieval": passkey_scores(
                args.passkey_goat_run,
                args.passkey_baseline_run,
            )
        }
    }
    if summary_exists(args.passkey8_goat_run) and summary_exists(args.passkey8_baseline_run):
        scores["experiments"]["passkey_8digit_long_context_retrieval"] = passkey_scores(
            args.passkey8_goat_run,
            args.passkey8_baseline_run,
        )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
