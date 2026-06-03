#!/usr/bin/env python3
"""Evaluate copy-mixture artifacts without importing method code."""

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goat-run", default="goat_copy_mixture")
    parser.add_argument("--baseline-run", default="standard_copy_mixture")
    parser.add_argument("--passkey-goat-run", default="goat_passkey")
    parser.add_argument("--passkey-baseline-run", default="standard_passkey")
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores.json"))
    args = parser.parse_args()

    goat = load_summary(args.goat_run)
    baseline = load_summary(args.baseline_run)
    scores = {
        "experiments": {
            "copy_mixture_prior_recovery": {
                "results": {
                    "standard_attention": {
                        "extrap_accuracy": baseline["extrap_accuracy"],
                        "extrap_perplexity": baseline["extrap_perplexity"],
                        "prior_target_mass": baseline["prior_target_mass"],
                        "param_count_M": baseline["param_count_M"],
                        "dense_bias_elements": baseline["dense_bias_elements"],
                    },
                    "goat": {
                        "extrap_accuracy": goat["extrap_accuracy"],
                        "extrap_perplexity": goat["extrap_perplexity"],
                        "prior_target_mass": goat["prior_target_mass"],
                        "param_count_M": goat["param_count_M"],
                        "dense_bias_elements": goat["dense_bias_elements"],
                    },
                }
            },
            "copy_mixture_sink_behavior": {
                "results": {
                    "standard_attention": {
                        "prior_sink_mass": baseline["prior_sink_mass"],
                        "prior_previous_mass": baseline["prior_previous_mass"],
                        "param_count_M": baseline["param_count_M"],
                    },
                    "goat": {
                        "prior_sink_mass": goat["prior_sink_mass"],
                        "prior_previous_mass": goat["prior_previous_mass"],
                        "param_count_M": goat["param_count_M"],
                    },
                }
            },
        }
    }
    if summary_exists(args.passkey_goat_run) and summary_exists(args.passkey_baseline_run):
        passkey_goat = load_summary(args.passkey_goat_run)
        passkey_baseline = load_summary(args.passkey_baseline_run)
        scores["experiments"]["passkey_long_context_retrieval"] = {
            "results": {
                "standard_attention": {
                    "train_token_accuracy": passkey_baseline["train_token_accuracy"],
                    "extrap_token_accuracy": passkey_baseline["extrap_token_accuracy"],
                    "deep_extrap_token_accuracy": passkey_baseline["deep_extrap_token_accuracy"],
                    "extrap_exact_accuracy": passkey_baseline["extrap_exact_accuracy"],
                    "param_count_M": passkey_baseline["param_count_M"],
                    "dense_bias_elements": passkey_baseline["dense_bias_elements"],
                },
                "goat": {
                    "train_token_accuracy": passkey_goat["train_token_accuracy"],
                    "extrap_token_accuracy": passkey_goat["extrap_token_accuracy"],
                    "deep_extrap_token_accuracy": passkey_goat["deep_extrap_token_accuracy"],
                    "extrap_exact_accuracy": passkey_goat["extrap_exact_accuracy"],
                    "param_count_M": passkey_goat["param_count_M"],
                    "dense_bias_elements": passkey_goat["dense_bias_elements"],
                },
            }
        }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
