from __future__ import annotations

import argparse
import csv
from pathlib import Path

from wakeword.eval_far import evaluate_far
from wakeword.eval_positive import evaluate_positive
from wakeword.utils import load_config, save_json


def _threshold_values(min_value: float, max_value: float, step: float) -> list[float]:
    values = []
    current = min_value
    while current <= max_value + 1e-9:
        values.append(round(current, 4))
        current += step
    return values


def _recommend(rows: list[dict]) -> dict:
    recommendation = {}
    balanced_candidates = [row for row in rows if row["wake_rate"] >= 0.93]
    if balanced_candidates:
        recommendation["balanced"] = min(
            balanced_candidates, key=lambda row: (row["far_per_hour"], -row["wake_rate"])
        )
    else:
        recommendation["balanced_reason"] = "No threshold reached wake_rate >= 0.93."

    sensitive_candidates = [row for row in rows if row["far_per_hour"] <= 1.0]
    if sensitive_candidates:
        recommendation["sensitive"] = max(
            sensitive_candidates, key=lambda row: (row["wake_rate"], -row["far_per_hour"])
        )
    else:
        recommendation["sensitive_reason"] = "No threshold kept FAR <= 1.0/hour."

    robust_candidates = [row for row in rows if row["wake_rate"] >= 0.85]
    if robust_candidates:
        recommendation["robust"] = min(
            robust_candidates, key=lambda row: (row["far_per_hour"], -row["wake_rate"])
        )
    else:
        recommendation["robust_reason"] = "No threshold reached wake_rate >= 0.85."
    return recommendation


def run_threshold_sweep(
    config_path: str | Path,
    checkpoint_path: str | Path,
    positive_manifest: str | Path,
    negative_manifest: str | Path,
    out_csv: str | Path,
    out_json: str | Path,
) -> dict:
    config = load_config(config_path)
    evaluation = config.get("evaluation", {})
    thresholds = _threshold_values(
        float(evaluation.get("threshold_min", 0.1)),
        float(evaluation.get("threshold_max", 0.95)),
        float(evaluation.get("threshold_step", 0.05)),
    )
    rows = []
    for threshold in thresholds:
        positive = evaluate_positive(
            config_path, checkpoint_path, positive_manifest, threshold, out_path=None
        )
        far = evaluate_far(config_path, checkpoint_path, negative_manifest, threshold, out_path=None)
        rows.append(
            {
                "threshold": threshold,
                "wake_rate": positive["wake_rate"],
                "frr": positive["frr"],
                "far_per_hour": far["far_per_hour"],
                "false_triggers": far["false_triggers"],
                "median_latency_ms": positive["median_latency_ms"],
                "p95_latency_ms": positive["p95_latency_ms"],
            }
        )

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["threshold"])
        writer.writeheader()
        writer.writerows(rows)
    recommendation = {
        "num_thresholds": len(rows),
        "recommendations": _recommend(rows),
        "criteria": {
            "balanced": "wake_rate >= 0.93, then lowest FAR/hour",
            "sensitive": "highest wake_rate with FAR/hour <= 1.0",
            "robust": "lowest FAR/hour with wake_rate >= 0.85",
        },
    }
    save_json(out_json, recommendation)
    return recommendation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--positive_manifest", required=True)
    parser.add_argument("--negative_manifest", required=True)
    parser.add_argument("--out_csv", default="reports/threshold_sweep.csv")
    parser.add_argument("--out_json", default="reports/threshold_recommendation.json")
    args = parser.parse_args()
    print(
        run_threshold_sweep(
            args.config,
            args.checkpoint,
            args.positive_manifest,
            args.negative_manifest,
            args.out_csv,
            args.out_json,
        )
    )


if __name__ == "__main__":
    main()
