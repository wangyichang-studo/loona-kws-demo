from __future__ import annotations

import argparse
from pathlib import Path

import torch

from wakeword.audio import get_duration_sec, load_audio, pad_or_trim
from wakeword.dataset import LABEL_TO_ID, load_manifest
from wakeword.postprocess import WakewordPostProcessor
from wakeword.utils import (
    build_extractor,
    build_model,
    load_checkpoint,
    load_config,
    resolve_device,
    save_json,
)


def _score_window(model, extractor, waveform, device) -> float:
    with torch.no_grad():
        features = extractor(waveform.to(device)).to(device)
        logits = model(features)
        probs = torch.softmax(logits, dim=1)
    return float(probs[0, LABEL_TO_ID["wake"]].cpu())


def evaluate_far(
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
    step_ms = int(config["postprocess"].get("score_step_ms", 80))
    step_samples = max(1, int(sample_rate * step_ms / 1000))
    extractor = build_extractor(config).to(device)
    rows = [row for row in load_manifest(manifest_path) if row["label"] != "wake"]
    total_duration = 0.0
    false_triggers = 0
    for row in rows:
        waveform = load_audio(row["path"], sample_rate=sample_rate)
        total_duration += get_duration_sec(row["path"])
        processor = WakewordPostProcessor(
            threshold=threshold,
            smoothing_window=int(config["postprocess"].get("smoothing_window", 5)),
            min_consecutive_hits=int(config["postprocess"].get("min_consecutive_hits", 3)),
            cooldown_ms=int(config["postprocess"].get("cooldown_ms", 2000)),
        )
        last_start = max(waveform.numel() - clip_samples, 0)
        starts = list(range(0, max(last_start + 1, 1), step_samples)) or [0]
        if starts[-1] != last_start:
            starts.append(last_start)
        for start in starts:
            window = pad_or_trim(waveform[start : start + clip_samples], clip_samples)
            score = _score_window(model, extractor, window, device)
            trigger, _smooth, _state = processor.update(score, int(start * 1000 / sample_rate))
            if trigger:
                false_triggers += 1
    hours = total_duration / 3600.0
    result = {
        "num_files": len(rows),
        "total_duration_sec": total_duration,
        "false_triggers": false_triggers,
        "far_per_hour": false_triggers / hours if hours > 0 else 0.0,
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
    parser.add_argument("--out", default="reports/eval_far.json")
    args = parser.parse_args()
    print(evaluate_far(args.config, args.checkpoint, args.manifest, args.threshold, args.out))


if __name__ == "__main__":
    main()
