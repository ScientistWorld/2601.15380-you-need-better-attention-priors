#!/usr/bin/env python3
"""Score the held-out test half of passkey prediction artifacts.

This evaluator is intentionally method-agnostic: it consumes only run
artifacts under outputs/ and never imports method code.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
SLICE = "test"
SPLIT_PARITY = 1

EXPERIMENT_BY_KEY_LEN = {
    4: "passkey_long_context_retrieval",
    8: "passkey_8digit_long_context_retrieval",
}

REQUIRED_SPLITS = ("train_length", "extrap_length", "deep_extrap")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def sanitize_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_]+", "_", value.strip().lower()).strip("_")
    return name or "method"


def method_name(summary: dict) -> str:
    variant = sanitize_name(str(summary.get("variant") or summary.get("run_name") or "method"))
    if variant == "standard":
        return "standard_attention"
    return variant


def key_len_from_summary(summary: dict) -> int | None:
    config = summary.get("config")
    if isinstance(config, dict) and "key_len" in config:
        return int(config["key_len"])
    if "key_len" in summary:
        return int(summary["key_len"])
    return None


def load_predictions(path: Path) -> list[dict]:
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
            row["_line_no"] = line_no
            rows.append(row)
    return rows


def row_in_slice(row: dict) -> bool:
    sample = row.get("sample", row["_line_no"] - 1)
    return int(sample) % 2 == SPLIT_PARITY


def accuracy_from_predictions(rows: Iterable[dict], split: str) -> tuple[float, float]:
    split_rows = [row for row in rows if row["split"] == split and row_in_slice(row)]
    if not split_rows:
        raise ValueError(f"Missing {SLICE} prediction rows for split {split!r}")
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


def discover_runs() -> list[dict]:
    if not OUTPUTS.exists():
        raise FileNotFoundError(f"Missing outputs directory: {OUTPUTS}")

    candidates = []
    for summary_path in sorted(OUTPUTS.glob("*/summary.json")):
        run_dir = summary_path.parent
        predictions_path = run_dir / "predictions.jsonl"
        if not predictions_path.exists():
            continue
        summary = load_json(summary_path)
        key_len = key_len_from_summary(summary)
        if key_len not in EXPERIMENT_BY_KEY_LEN:
            continue
        predictions = load_predictions(predictions_path)
        present_splits = {row["split"] for row in predictions}
        if not set(REQUIRED_SPLITS).issubset(present_splits):
            continue
        candidates.append(
            {
                "run_name": str(summary.get("run_name") or run_dir.name),
                "method_name": method_name(summary),
                "experiment": EXPERIMENT_BY_KEY_LEN[key_len],
                "summary": summary,
                "predictions": predictions,
            }
        )

    if not candidates:
        raise FileNotFoundError("No passkey prediction artifacts found under outputs/.")

    by_exp_and_name: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for candidate in candidates:
        by_exp_and_name[(candidate["experiment"], candidate["method_name"])].append(candidate)
    for (_, _), group in by_exp_and_name.items():
        if len(group) == 1:
            continue
        for candidate in group:
            candidate["method_name"] = sanitize_name(candidate["run_name"])

    return sorted(candidates, key=lambda item: (item["experiment"], item["method_name"], item["run_name"]))


def runs_from_evaluate_contract(positionals: list[str]) -> list[dict] | None:
    if not positionals:
        return None
    if len(positionals) != 6:
        raise ValueError(
            "Use no positional arguments for auto-discovery, or pass the same six run-name "
            "arguments accepted by scripts/evaluate.sh."
        )
    explicit = [
        ("passkey_long_context_retrieval", "goat", positionals[2]),
        ("passkey_long_context_retrieval", "standard_attention", positionals[3]),
        ("passkey_8digit_long_context_retrieval", "goat", positionals[4]),
        ("passkey_8digit_long_context_retrieval", "standard_attention", positionals[5]),
    ]
    runs = []
    for experiment, name, run_name in explicit:
        run_dir = OUTPUTS / run_name
        summary = load_json(run_dir / "summary.json")
        runs.append(
            {
                "run_name": run_name,
                "method_name": name,
                "experiment": experiment,
                "summary": summary,
                "predictions": load_predictions(run_dir / "predictions.jsonl"),
            }
        )
    return runs


def expected_methods(train_scores_path: Path) -> dict[str, set[str]]:
    if not train_scores_path.exists():
        return {}
    scores = load_json(train_scores_path)
    experiments = scores.get("experiments", scores)
    expected = {}
    for exp_name, exp_data in experiments.items():
        if exp_name.startswith("_") or not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        expected[exp_name] = {
            method for method in results.keys()
            if isinstance(method, str) and not method.startswith("_")
        }
    return expected


def filter_to_train_methods(runs: list[dict], train_scores_path: Path) -> list[dict]:
    expected = expected_methods(train_scores_path)
    if not expected:
        return runs
    available = defaultdict(set)
    for run in runs:
        available[run["experiment"]].add(run["method_name"])
    missing = {
        exp: sorted(methods - available.get(exp, set()))
        for exp, methods in expected.items()
        if methods - available.get(exp, set())
    }
    if missing:
        raise FileNotFoundError(f"Missing test artifacts for train-scored methods: {missing}")
    return [
        run for run in runs
        if run["experiment"] in expected and run["method_name"] in expected[run["experiment"]]
    ]


def score_run(run: dict) -> dict:
    predictions = run["predictions"]
    train_token, _ = accuracy_from_predictions(predictions, "train_length")
    extrap_token, extrap_exact = accuracy_from_predictions(predictions, "extrap_length")
    deep_token, _ = accuracy_from_predictions(predictions, "deep_extrap")
    summary = run["summary"]
    return {
        "train_token_accuracy": train_token,
        "extrap_token_accuracy": extrap_token,
        "deep_extrap_token_accuracy": deep_token,
        "extrap_exact_accuracy": extrap_exact,
        "param_count_M": float(summary["param_count_M"]),
        "dense_bias_elements": float(summary.get("dense_bias_elements", 0.0)),
    }


def build_scores(runs: list[dict]) -> dict:
    scores = {
        "_metadata": {
            "slice": SLICE,
            "split_rule": "sample_index_mod_2_eq_1_within_each_original_split",
            "source": "outputs/*/summary.json and outputs/*/predictions.jsonl",
        },
        "experiments": {},
    }
    for run in runs:
        exp = scores["experiments"].setdefault(
            run["experiment"],
            {
                "_metadata": {"slice": SLICE},
                "results": {},
            },
        )
        exp["results"][run["method_name"]] = score_run(run)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_names", nargs="*")
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_test.json"))
    parser.add_argument("--train-scores", default=str(ROOT / "scoring" / "scores_train.json"))
    args = parser.parse_args()

    runs = runs_from_evaluate_contract(args.run_names) or discover_runs()
    runs = filter_to_train_methods(runs, Path(args.train_scores))
    scores = build_scores(runs)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
