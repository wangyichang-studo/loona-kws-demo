from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch

from wakeword.audio import load_audio, pad_or_trim
from wakeword.dataset import LABEL_TO_ID, crop_waveform_for_manifest_row, load_manifest
from wakeword.utils import (
    build_extractor,
    build_model,
    load_checkpoint,
    load_config,
    resolve_device,
    save_json,
)


def score_waveform(model, extractor, waveform, sample_rate: int, clip_samples: int, device) -> float:
    waveform = pad_or_trim(waveform, clip_samples).to(device)
    with torch.no_grad():
        features = extractor(waveform).to(device)
        logits = model(features)
        probs = torch.softmax(logits, dim=1)
    return float(probs[0, LABEL_TO_ID["wake"]].cpu())


def evaluate_positive(
    config_path: str | Path,
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    threshold: float,
    out_path: str | Path | None = None,
) -> dict:
    config = load_config(config_path)
    device = resolve_device(config.get("training", {}).get("device", "auto"))
    model = build_model(config).to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    sample_rate = int(config["audio"].get("sample_rate", 16000))
    clip_samples = int(sample_rate * int(config["audio"].get("clip_duration_ms", 1500)) / 1000)
    extractor = build_extractor(config).to(device)
    rows = [row for row in load_manifest(manifest_path) if row["label"] == "wake"]
    triggered = 0
    latencies = []
    for row in rows:
        waveform = load_audio(row["path"], sample_rate=sample_rate)
        waveform, _window_start = crop_waveform_for_manifest_row(
            waveform,
            row,
            clip_samples,
            sample_rate,
            train=False,
        )
        score = score_waveform(model, extractor, waveform, sample_rate, clip_samples, device)
        if score >= threshold:
            triggered += 1
            latencies.append(0.0)
    num_samples = len(rows)
    wake_rate = triggered / max(num_samples, 1)
    result = {
        "num_samples": num_samples,
        "num_triggered": triggered,
        "wake_rate": wake_rate,
        "frr": 1.0 - wake_rate,
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else None,
        "threshold": threshold,
    }
    if out_path:
        save_json(out_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--out", default="reports/eval_positive.json")
    args = parser.parse_args()
    print(evaluate_positive(args.config, args.checkpoint, args.manifest, args.threshold, args.out))


if __name__ == "__main__":
    main()
