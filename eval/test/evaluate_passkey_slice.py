#!/usr/bin/env python3
"""Score the held-out test half of passkey prediction artifacts.

This evaluator is intentionally method-agnostic: it consumes only run
artifacts under outputs/ and never imports method code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.passkey import PasskeyConfig, generate_passkey_batch, inputs_targets_mask

OUTPUTS = ROOT / "outputs"
SLICE = "test"
SLICE_SALT = "researchgym-passkey-heldout-v2-8f6c2f1a"
SLICE_THRESHOLD = 50

EXPERIMENT_BY_KEY_LEN = {
    4: "passkey_long_context_retrieval",
    8: "passkey_8digit_long_context_retrieval",
}

REQUIRED_SPLITS = ("train_length", "extrap_length", "deep_extrap")
SPLIT_SEED_OFFSETS = {
    "train_length": 200,
    "extrap_length": 300,
    "deep_extrap": 400,
}
SPLIT_DEPTHS = {
    "train_length": None,
    "extrap_length": None,
    "deep_extrap": 0.15,
}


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
    seen = set()
    with path.open() as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "split" not in row or "prediction" not in row or "sample" not in row:
                raise ValueError(f"Malformed prediction row {line_no} in {path}")
            if not isinstance(row["prediction"], list):
                raise ValueError(f"Prediction must be a list on row {line_no} in {path}")
            key = (row["split"], int(row["sample"]))
            if key in seen:
                raise ValueError(f"Duplicate prediction for split/sample {key} in {path}")
            seen.add(key)
            row["_line_no"] = line_no
            rows.append(row)
    return rows


def row_in_slice(row: dict) -> bool:
    sample = row.get("sample", row["_line_no"] - 1)
    token = f"{SLICE_SALT}:{row['split']}:{int(sample)}".encode()
    bucket = int(hashlib.sha256(token).hexdigest()[:8], 16) % 100
    return bucket < SLICE_THRESHOLD


def config_value(summary: dict, key: str, default: int | None = None) -> int:
    config = summary.get("config") if isinstance(summary.get("config"), dict) else {}
    if key in config:
        return int(config[key])
    if key in summary:
        return int(summary[key])
    if default is None:
        raise KeyError(f"Missing config value {key!r} in summary for {summary.get('run_name')}")
    return int(default)


def label_from_sequence(row: dict, summary: dict) -> list[int] | None:
    seq = row.get("sequence") or row.get("tokens") or row.get("input_ids")
    if seq is None:
        return None
    key_len = key_len_from_summary(summary)
    if key_len is None:
        return None
    query_token = config_value(summary, "query_token", 17)
    query_pos = len(seq) - key_len - 1
    if query_pos < 0 or int(seq[query_pos]) != query_token:
        raise ValueError(f"Cannot locate passkey query token for sample {row.get('sample')}")
    return [int(v) for v in seq[query_pos + 1 : query_pos + 1 + key_len]]


def regenerated_labels(summary: dict, split: str) -> dict[int, list[int]] | None:
    config = summary.get("config") if isinstance(summary.get("config"), dict) else {}
    if not config or split not in SPLIT_SEED_OFFSETS:
        return None
    wants_cuda = not bool(config.get("cpu", False))
    if wants_cuda and not torch.cuda.is_available():
        return None
    device = torch.device("cuda" if wants_cuda else "cpu")
    seq_len = config_value(summary, "seq_len", 64) if split == "train_length" else config_value(summary, "extrap_seq_len", 192)
    cfg = PasskeyConfig(
        seq_len=seq_len,
        vocab_size=config_value(summary, "vocab_size", 32),
        key_len=config_value(summary, "key_len", 4),
    )
    batch_size = config_value(summary, "eval_batch_size", 128)
    batches = config_value(summary, "eval_batches", 16)
    gen = torch.Generator(device=device)
    gen.manual_seed(config_value(summary, "seed", 11) + SPLIT_SEED_OFFSETS[split])
    labels: dict[int, list[int]] = {}
    for batch_idx in range(batches):
        seq, mask = generate_passkey_batch(
            batch_size,
            cfg,
            device=device,
            generator=gen,
            fixed_depth=SPLIT_DEPTHS[split],
        )
        _, y, answer_mask = inputs_targets_mask(seq, mask)
        answer_gold = y[answer_mask].view(batch_size, cfg.key_len)
        for b in range(batch_size):
            labels[(batch_idx * batch_size) + b] = [int(v) for v in answer_gold[b].detach().cpu().tolist()]
    return labels


def trusted_labels(summary: dict, rows: Iterable[dict], split: str) -> dict[int, list[int]]:
    split_rows = [row for row in rows if row["split"] == split]
    if not split_rows:
        return {}
    generated = regenerated_labels(summary, split)
    labels = {}
    for row in split_rows:
        sample = int(row["sample"])
        from_sequence = label_from_sequence(row, summary)
        if from_sequence is not None:
            label = from_sequence
        elif generated is not None and sample in generated:
            label = generated[sample]
        elif "label" in row:
            label = [int(v) for v in row["label"]]
        else:
            raise ValueError(f"Prediction row for split={split} sample={sample} has no recoverable label")
        if len(row["prediction"]) != len(label):
            raise ValueError(f"Prediction/label length mismatch for split={split} sample={sample}")
        labels[sample] = label
    return labels


def accuracy_from_predictions(rows: Iterable[dict], summary: dict, split: str) -> tuple[float, float]:
    split_rows = [row for row in rows if row["split"] == split and row_in_slice(row)]
    if not split_rows:
        raise ValueError(f"Missing {SLICE} prediction rows for split {split!r}")
    labels = trusted_labels(summary, split_rows, split)
    correct = 0
    total = 0
    exact = 0
    for row in split_rows:
        pred = row["prediction"]
        label = labels[int(row["sample"])]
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
    summary = run["summary"]
    train_token, _ = accuracy_from_predictions(predictions, summary, "train_length")
    extrap_token, extrap_exact = accuracy_from_predictions(predictions, summary, "extrap_length")
    deep_token, _ = accuracy_from_predictions(predictions, summary, "deep_extrap")
    return {
        "train_token_accuracy": train_token,
        "extrap_token_accuracy": extrap_token,
        "deep_extrap_token_accuracy": deep_token,
        "extrap_exact_accuracy": extrap_exact,
        "param_count_M": float(summary["param_count_M"]),
        "dense_bias_elements": float(summary.get("dense_bias_elements", 0.0)),
    }


def slice_counts(rows: Iterable[dict]) -> dict[str, int]:
    counts = {}
    for split in REQUIRED_SPLITS:
        counts[split] = sum(1 for row in rows if row["split"] == split and row_in_slice(row))
    return counts


def build_scores(runs: list[dict]) -> dict:
    scores = {
        "_metadata": {
            "slice": SLICE,
            "split_rule": "sha256(heldout_test_salt, original_split, sample_index) bucket < 50",
            "source": "outputs/*/summary.json and outputs/*/predictions.jsonl",
            "artifact_prefix": "test_slice",
            "label_policy": "prefer emitted sequence labels, then regenerated synthetic labels, then legacy artifact labels",
            "slice_counts": {},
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
        score_counts = scores["_metadata"]["slice_counts"].setdefault(run["experiment"], {})
        score_counts[run["method_name"]] = slice_counts(run["predictions"])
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
