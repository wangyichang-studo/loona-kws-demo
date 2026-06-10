from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from scripts.run_curriculum_rollback_training import _frontend_far
from scripts.run_tts_rollback_training import evaluate_positive_streaming
from wakeword.audio import load_audio, pad_or_trim, save_audio
from wakeword.dataset import LABEL_TO_ID, MANIFEST_COLUMNS
from wakeword.eval_far import evaluate_far
from wakeword.eval_positive import evaluate_positive
from wakeword.postprocess import WakewordPostProcessor
from wakeword.train import train
from wakeword.utils import build_extractor, build_model, load_checkpoint, load_config, save_json


EXTRA_COLUMNS = [
    "source_path",
    "source_result",
    "source_mode",
    "source_max_score",
    "source_threshold",
    "window_start_sec",
    "boundary_role",
]


def read_csv(path: str | Path) -> tuple[list[dict], list[str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path: str | Path, rows: list[dict], fieldnames: list[str] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = fieldnames_for(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def fieldnames_for(rows: list[dict]) -> list[str]:
    extras = []
    for row in rows:
        for key in row:
            if key not in MANIFEST_COLUMNS and key not in extras:
                extras.append(key)
    ordered = [column for column in EXTRA_COLUMNS if column in extras]
    ordered += sorted(column for column in extras if column not in ordered)
    return MANIFEST_COLUMNS + ordered


def load_sidecar(path: Path) -> dict[str, Any]:
    sidecar = path.with_suffix(".json")
    if not sidecar.exists():
        return {}
    return json.loads(sidecar.read_text(encoding="utf-8"))


def score_audio_windows(
    config: dict,
    checkpoint_path: str | Path,
    audio_path: str | Path,
    threshold: float,
    short_audio_branch: bool = False,
    short_window_ms: int = 720,
    short_target_rms: float = 0.03,
    short_max_gain: float = 12.0,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    extractor = build_extractor(config).to(device)
    sample_rate = int(config["audio"].get("sample_rate", 16000))
    clip_samples = int(sample_rate * int(config["audio"].get("clip_duration_ms", 1500)) / 1000)
    post = config["postprocess"]
    step_ms = int(post.get("score_step_ms", 80))
    step_samples = max(1, int(sample_rate * step_ms / 1000))
    min_rms = float(post.get("min_rms", 0.0))
    waveform = load_audio(audio_path, sample_rate=sample_rate)
    processor = WakewordPostProcessor(
        threshold=threshold,
        smoothing_window=int(post.get("smoothing_window", 5)),
        min_consecutive_hits=int(post.get("min_consecutive_hits", 3)),
        cooldown_ms=int(post.get("cooldown_ms", 2000)),
    )
    last_start = max(waveform.numel() - clip_samples, 0)
    starts = list(range(0, max(last_start + 1, 1), step_samples)) or [0]
    if starts[-1] != last_start:
        starts.append(last_start)
    rows = []
    triggers = []
    with torch.no_grad():
        for start in starts:
            window = pad_or_trim(waveform[start : start + clip_samples], clip_samples)
            rms = float(torch.sqrt(torch.mean(window * window)).item())
            timestamp_ms = int(start * 1000 / sample_rate)
            short_score = 0.0
            if min_rms > 0.0 and rms < min_rms:
                base_score = 0.0
            else:
                features = extractor(window.to(device)).to(device)
                logits = model(features)
                base_score = float(torch.softmax(logits, dim=1)[0, LABEL_TO_ID["wake"]].cpu())
                if short_audio_branch:
                    short_window = active_center_short_variant(
                        window,
                        sample_rate,
                        clip_samples,
                        short_window_ms=short_window_ms,
                        target_rms=short_target_rms,
                        max_gain=short_max_gain,
                    )
                    short_features = extractor(short_window.to(device)).to(device)
                    short_logits = model(short_features)
                    short_score = float(torch.softmax(short_logits, dim=1)[0, LABEL_TO_ID["wake"]].cpu())
            score = max(base_score, short_score)
            trigger, smoothed, state = processor.update(score, timestamp_ms)
            row = {
                "start_sample": start,
                "time_sec": timestamp_ms / 1000.0,
                "base_score": base_score,
                "short_score": short_score,
                "score": score,
                "smoothed_score": smoothed,
                "rms": rms,
                "trigger": bool(trigger),
                "consecutive_hits": state.get("consecutive_hits", 0),
            }
            rows.append(row)
            if trigger:
                triggers.append(row)
    raw_hits = [row for row in rows if row["score"] >= threshold]
    return {
        "audio_path": str(audio_path),
        "duration_sec": waveform.numel() / sample_rate,
        "threshold": threshold,
        "num_windows": len(rows),
        "raw_hit_count": len(raw_hits),
        "postprocessor_trigger_count": len(triggers),
        "max_score": max((row["score"] for row in rows), default=0.0),
        "max_score_time_sec": max(rows, key=lambda row: row["score"])["time_sec"] if rows else 0.0,
        "rows": rows,
        "triggers": triggers,
    }


def _candidate_starts(
    score_rows: list[dict[str, Any]],
    clip_samples: int,
    total_samples: int,
    step_samples: int,
    count: int,
) -> list[int]:
    ranked = sorted(score_rows, key=lambda row: row["score"], reverse=True)
    starts: list[int] = []
    for row in ranked:
        center = int(row["start_sample"])
        for offset in [-3, -2, -1, 0, 1, 2, 3]:
            start = max(0, min(center + offset * step_samples, max(total_samples - clip_samples, 0)))
            if start not in starts:
                starts.append(start)
            if len(starts) >= count:
                return sorted(starts)
    return sorted(starts)


def create_boundary_windows(
    config: dict,
    checkpoint_path: str | Path,
    boundary_dir: str | Path,
    out_audio_dir: str | Path,
    threshold: float,
    windows_per_recording: int,
    short_audio_augmentation: bool = False,
    short_window_ms: int = 720,
    short_target_rms: float = 0.03,
    short_max_gain: float = 12.0,
    speed_factors: list[float] | None = None,
) -> tuple[list[dict], list[dict]]:
    boundary_dir = Path(boundary_dir)
    out_audio_dir = Path(out_audio_dir)
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    sample_rate = int(config["audio"].get("sample_rate", 16000))
    clip_samples = int(sample_rate * int(config["audio"].get("clip_duration_ms", 1500)) / 1000)
    step_samples = max(1, int(sample_rate * int(config["postprocess"].get("score_step_ms", 80)) / 1000))
    rows = []
    diagnostics = []
    speed_factors = speed_factors or []
    for wav_path in sorted(boundary_dir.glob("*.wav")):
        metadata = load_sidecar(wav_path)
        scores = score_audio_windows(config, checkpoint_path, wav_path, threshold)
        waveform = load_audio(wav_path, sample_rate=sample_rate)
        starts = _candidate_starts(
            scores["rows"],
            clip_samples=clip_samples,
            total_samples=waveform.numel(),
            step_samples=step_samples,
            count=windows_per_recording,
        )
        for index, start in enumerate(starts):
            window = pad_or_trim(waveform[start : start + clip_samples], clip_samples)
            out_path = out_audio_dir / f"{wav_path.stem}_boundary_{index:02d}.wav"
            save_audio(out_path, window, sample_rate)
            base_row = {
                "path": str(out_path),
                "label": "wake",
                "speaker_id": "frontend_boundary",
                "environment": "frontend_wake_miss",
                "device": "frontend_demo",
                "split": "train",
                "duration_sec": f"{clip_samples / sample_rate:.6f}",
                "source_path": str(wav_path),
                "source_result": metadata.get("result", "wake_miss"),
                "source_mode": metadata.get("mode", ""),
                "source_max_score": metadata.get("max_score", scores["max_score"]),
                "source_threshold": metadata.get("threshold", threshold),
                "window_start_sec": f"{start / sample_rate:.6f}",
                "boundary_role": "positive_boundary",
            }
            rows.append(base_row)
            if short_audio_augmentation:
                short_window = active_center_short_variant(
                    window,
                    sample_rate,
                    clip_samples,
                    short_window_ms=short_window_ms,
                    target_rms=short_target_rms,
                    max_gain=short_max_gain,
                )
                short_path = out_audio_dir / f"{wav_path.stem}_boundary_{index:02d}_short_center_agc.wav"
                save_audio(short_path, short_window, sample_rate)
                rows.append({**base_row, "path": str(short_path), "boundary_role": "positive_boundary_short_center_agc"})
                for factor in speed_factors:
                    speed_path = out_audio_dir / (
                        f"{wav_path.stem}_boundary_{index:02d}_short_center_speed_{factor:.2f}x.wav"
                    )
                    save_audio(speed_path, speed_perturb_centered(short_window, factor, clip_samples), sample_rate)
                    rows.append(
                        {
                            **base_row,
                            "path": str(speed_path),
                            "boundary_role": f"positive_boundary_short_speed_{factor:.2f}x",
                        }
                    )
        diagnostics.append(
            {
                "path": str(wav_path),
                "duration_sec": scores["duration_sec"],
                "baseline_raw_hit_count": scores["raw_hit_count"],
                "baseline_postprocessor_trigger_count": scores["postprocessor_trigger_count"],
                "baseline_max_score": scores["max_score"],
                "baseline_max_score_time_sec": scores["max_score_time_sec"],
                "windows_created": len(starts),
                "short_audio_augmentation": short_audio_augmentation,
                "short_augmented_rows_created": len(starts) * (1 + len(speed_factors)) if short_audio_augmentation else 0,
            }
        )
    return rows, diagnostics


def repeat_rows(rows: list[dict], repeat: int) -> list[dict]:
    return [dict(row) for row in rows for _ in range(max(1, repeat))]


def _rms(waveform: torch.Tensor) -> float:
    waveform = waveform.detach().to(torch.float32).view(-1)
    if waveform.numel() == 0:
        return 0.0
    return float(torch.sqrt(torch.mean(waveform * waveform)).item())


def _center_pad_or_trim(waveform: torch.Tensor, target_samples: int) -> torch.Tensor:
    waveform = waveform.detach().to(torch.float32).view(-1)
    if waveform.numel() == target_samples:
        return waveform
    if waveform.numel() > target_samples:
        start = max(0, (waveform.numel() - target_samples) // 2)
        return waveform[start : start + target_samples]
    padding = target_samples - waveform.numel()
    left = padding // 2
    right = padding - left
    return torch.nn.functional.pad(waveform, (left, right))


def active_center_short_variant(
    waveform: torch.Tensor,
    sample_rate: int,
    clip_samples: int,
    short_window_ms: int = 720,
    target_rms: float = 0.03,
    max_gain: float = 12.0,
) -> torch.Tensor:
    source = pad_or_trim(waveform.detach().to(torch.float32).view(-1), clip_samples)
    short_samples = min(clip_samples, max(1, int(sample_rate * short_window_ms / 1000)))
    frame_samples = min(short_samples, max(1, int(sample_rate * 40 / 1000)))
    hop_samples = max(1, frame_samples // 2)
    if source.numel() <= frame_samples:
        peak_center = source.numel() // 2
    else:
        frames = source.unfold(0, frame_samples, hop_samples)
        frame_rms = torch.sqrt(torch.mean(frames * frames, dim=1))
        peak_index = int(torch.argmax(frame_rms).item())
        peak_center = peak_index * hop_samples + frame_samples // 2
    crop_start = max(0, min(max(0, clip_samples - short_samples), peak_center - short_samples // 2))
    crop = pad_or_trim(source[crop_start : crop_start + short_samples], short_samples)
    crop_rms = _rms(crop)
    if target_rms > 0 and 0.0 < crop_rms < target_rms:
        crop = torch.clamp(crop * min(max_gain, target_rms / crop_rms), -1.0, 1.0)
    centered = torch.zeros(clip_samples, dtype=torch.float32)
    peak_offset = int(max(0, min(crop.numel() - 1, peak_center - crop_start)))
    output_start = max(0, min(max(0, clip_samples - crop.numel()), clip_samples // 2 - peak_offset))
    output_end = min(clip_samples, output_start + crop.numel())
    centered[output_start:output_end] = crop[: output_end - output_start]
    return centered


def speed_perturb_centered(waveform: torch.Tensor, factor: float, clip_samples: int) -> torch.Tensor:
    waveform = waveform.detach().to(torch.float32).view(-1)
    factor = max(0.1, float(factor))
    target_len = max(1, int(round(waveform.numel() / factor)))
    resampled = torch.nn.functional.interpolate(
        waveform.view(1, 1, -1),
        size=target_len,
        mode="linear",
        align_corners=False,
    ).view(-1)
    return _center_pad_or_trim(resampled, clip_samples)


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in str(value or "").split(",") if item.strip()]


def load_hard_negative_rows(
    metadata_path: str | Path | None,
    root_dir: str | Path | None,
    limit: int = 0,
    exclude_manifest: str | Path | None = None,
) -> list[dict]:
    if not metadata_path or not Path(metadata_path).exists():
        return []
    rows, _fields = read_csv(metadata_path)
    root = Path(root_dir) if root_dir else Path(metadata_path).parent
    excluded_paths: set[str] = set()
    excluded_names: set[str] = set()
    if exclude_manifest and Path(exclude_manifest).exists():
        exclude_rows, _exclude_fields = read_csv(exclude_manifest)
        for exclude_row in exclude_rows:
            value = exclude_row.get("path", "")
            if value:
                excluded_paths.add(str(Path(value)))
                excluded_names.add(Path(value).name)
    output: list[dict] = []
    for row in rows:
        if row.get("excluded_reason"):
            continue
        path = Path(row.get("path", ""))
        if not path.is_absolute():
            path = root / path
        if str(path) in excluded_paths or path.name in excluded_names:
            continue
        output.append(
            {
                **row,
                "path": str(path),
                "label": "unknown",
                "speaker_id": row.get("speaker_id") or "frontend_asr",
                "environment": row.get("environment") or "frontend_asr",
                "device": row.get("device") or "frontend_demo",
                "split": "train",
                "duration_sec": row.get("duration_sec") or "1.500000",
                "boundary_role": row.get("boundary_role") or "extra_hard_negative",
            }
        )
        if limit and len(output) >= limit:
            break
    return output


def prepare_manifests(
    base_manifest_dir: str | Path,
    boundary_rows: list[dict],
    boundary_repeat: int,
    out_dir: str | Path,
    hard_negative_rows: list[dict] | None = None,
    hard_negative_repeat: int = 1,
) -> dict[str, str]:
    base_manifest_dir = Path(base_manifest_dir)
    out_dir = Path(out_dir)
    train_rows, train_fields = read_csv(base_manifest_dir / "train.csv")
    val_rows, val_fields = read_csv(base_manifest_dir / "val.csv")
    test_rows, test_fields = read_csv(base_manifest_dir / "test_positive.csv")
    long_negative_rows, long_negative_fields = read_csv(base_manifest_dir / "long_negative.csv")
    tts_rows, tts_fields = read_csv(base_manifest_dir / "tts_heldout.csv")
    frontend_rows, frontend_fields = read_csv(base_manifest_dir / "frontend_hard_negative.csv")
    repeated_boundary = repeat_rows(boundary_rows, boundary_repeat)
    repeated_hard_negatives = repeat_rows(hard_negative_rows or [], hard_negative_repeat)
    train_out = train_rows + repeated_boundary + repeated_hard_negatives
    all_rows = train_out + val_rows + test_rows + long_negative_rows + tts_rows + frontend_rows
    fields = fieldnames_for(all_rows)
    manifests = {
        "train_manifest": str(write_csv(out_dir / "train.csv", train_out, fields)),
        "val_manifest": str(write_csv(out_dir / "val.csv", val_rows, val_fields)),
        "test_positive_manifest": str(write_csv(out_dir / "test_positive.csv", test_rows, test_fields)),
        "long_negative_manifest": str(write_csv(out_dir / "long_negative.csv", long_negative_rows, long_negative_fields)),
        "tts_heldout_manifest": str(write_csv(out_dir / "tts_heldout.csv", tts_rows, tts_fields)),
        "frontend_hard_negative_manifest": str(
            write_csv(out_dir / "frontend_hard_negative.csv", frontend_rows, frontend_fields)
        ),
    }
    save_json(
        out_dir / "manifest_summary.json",
        {
            "base_train_rows": len(train_rows),
            "boundary_rows": len(boundary_rows),
            "boundary_repeat": boundary_repeat,
            "boundary_effective_rows": len(repeated_boundary),
            "extra_hard_negative_rows": len(hard_negative_rows or []),
            "extra_hard_negative_repeat": hard_negative_repeat,
            "extra_hard_negative_effective_rows": len(repeated_hard_negatives),
            "train_rows": len(train_out),
            "val_rows": len(val_rows),
        },
    )
    return manifests


def write_config(
    base_config: str | Path,
    manifests: dict[str, str],
    checkpoint_dir: str | Path,
    report_dir: str | Path,
    out_path: str | Path,
    epochs: int,
    lr: float,
    wake_weight: float,
    unknown_weight: float,
    max_train_batches: int,
    batch_size: int | None = None,
    num_workers: int | None = None,
    log_every_batches: int | None = None,
) -> Path:
    config = load_config(base_config)
    config["paths"]["train_manifest"] = manifests["train_manifest"]
    config["paths"]["val_manifest"] = manifests["val_manifest"]
    config["paths"]["test_positive_manifest"] = manifests["test_positive_manifest"]
    config["paths"]["long_negative_manifest"] = manifests["long_negative_manifest"]
    config["paths"]["checkpoint_dir"] = str(checkpoint_dir)
    config["paths"]["report_dir"] = str(report_dir)
    config.setdefault("training", {})["epochs"] = int(epochs)
    config["training"]["lr"] = float(lr)
    config["training"]["early_stopping_patience"] = min(3, int(config["training"].get("early_stopping_patience", 3)))
    config["training"]["max_train_batches_per_epoch"] = int(max_train_batches)
    if batch_size is not None:
        config["training"]["batch_size"] = int(batch_size)
    if num_workers is not None:
        config["training"]["num_workers"] = int(num_workers)
    if log_every_batches is not None:
        config["training"]["log_every_batches"] = int(log_every_batches)
    config["training"].setdefault("class_weights", {})["wake"] = float(wake_weight)
    config["training"]["class_weights"]["unknown"] = float(unknown_weight)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def evaluate_checkpoint(
    config_path: str | Path,
    checkpoint_path: str | Path,
    manifests: dict[str, str],
    threshold: float,
    out_dir: str | Path,
    long_positive_manifest: str | Path | None,
    target_audio: str | Path,
    target_threshold: float | None = None,
    target_short_audio_branch: bool = False,
    short_window_ms: int = 720,
    short_target_rms: float = 0.03,
    short_max_gain: float = 12.0,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    positive = evaluate_positive(
        config_path,
        checkpoint_path,
        manifests["test_positive_manifest"],
        threshold,
        out_dir / "eval_positive_threshold_080.json",
    )
    long_negative = evaluate_far(
        config_path,
        checkpoint_path,
        manifests["long_negative_manifest"],
        threshold,
        out_dir / "eval_far_long_negative_threshold_080.json",
    )
    tts_heldout = evaluate_far(
        config_path,
        checkpoint_path,
        manifests["tts_heldout_manifest"],
        threshold,
        out_dir / "eval_far_tts_heldout_threshold_080.json",
    )
    frontend = _frontend_far(config_path, checkpoint_path, manifests, threshold, out_dir)
    long_positive = None
    if long_positive_manifest and Path(long_positive_manifest).exists():
        long_positive = evaluate_positive_streaming(
            config_path,
            checkpoint_path,
            long_positive_manifest,
            threshold,
            out_dir / "eval_positive_long_streaming_threshold_080.json",
        )
    config = load_config(config_path)
    target = score_audio_windows(
        config,
        checkpoint_path,
        target_audio,
        threshold if target_threshold is None else target_threshold,
        short_audio_branch=target_short_audio_branch,
        short_window_ms=short_window_ms,
        short_target_rms=short_target_rms,
        short_max_gain=short_max_gain,
    )
    target_rows = target.pop("rows")
    target["top_windows"] = sorted(target_rows, key=lambda row: row["score"], reverse=True)[:20]
    save_json(out_dir / "target_audio_eval.json", target)
    summary = {
        "positive": positive,
        "long_positive": long_positive,
        "long_negative": long_negative,
        "tts_heldout": tts_heldout,
        "frontend_hard_negative": frontend,
        "target_audio": target,
    }
    save_json(out_dir / "summary.json", summary)
    return summary


def load_baseline_summary(
    path: str | Path,
    config_path: str | Path,
    checkpoint_path: str | Path,
    target_audio: str | Path,
    threshold: float,
    out_dir: str | Path,
    target_threshold: float | None = None,
    target_short_audio_branch: bool = False,
    short_window_ms: int = 720,
    short_target_rms: float = 0.03,
    short_max_gain: float = 12.0,
) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "candidate" in payload:
        baseline = dict(payload["candidate"])
    elif "eval" in payload:
        baseline = dict(payload["eval"])
    elif "baseline" in payload and "positive" not in payload:
        baseline = dict(payload["baseline"])
    else:
        baseline = dict(payload)
    config = load_config(config_path)
    target = score_audio_windows(
        config,
        checkpoint_path,
        target_audio,
        threshold if target_threshold is None else target_threshold,
        short_audio_branch=target_short_audio_branch,
        short_window_ms=short_window_ms,
        short_target_rms=short_target_rms,
        short_max_gain=short_max_gain,
    )
    target_rows = target.pop("rows")
    target["top_windows"] = sorted(target_rows, key=lambda row: row["score"], reverse=True)[:20]
    baseline["target_audio"] = target
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "summary.json", baseline)
    save_json(out_dir / "target_audio_eval.json", target)
    return baseline


def is_promotable(candidate: dict[str, Any], baseline: dict[str, Any], args: argparse.Namespace) -> bool:
    short_ok = candidate["positive"]["wake_rate"] >= baseline["positive"]["wake_rate"] - args.max_positive_drop
    long_ok = True
    if candidate.get("long_positive") and baseline.get("long_positive"):
        long_ok = candidate["long_positive"]["postprocessor_rate"] >= (
            baseline["long_positive"]["postprocessor_rate"] - args.max_positive_drop
        )
    frontend_ok = (
        candidate["frontend_hard_negative"]["false_triggers"] <= args.max_frontend_false_triggers
        and candidate["frontend_hard_negative"]["false_triggers"]
        <= baseline["frontend_hard_negative"]["false_triggers"]
    )
    long_negative_ok = candidate["long_negative"]["far_per_hour"] <= args.max_long_negative_far
    tts_ok = candidate["tts_heldout"]["false_triggers"] <= args.max_tts_false_triggers
    target_ok = candidate["target_audio"]["raw_hit_count"] >= args.target_min_raw_hits
    return short_ok and long_ok and frontend_ok and long_negative_ok and tts_ok and target_ok


def run(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_config = load_config(args.base_config)
    boundary_rows, diagnostics = create_boundary_windows(
        base_config,
        args.resume_checkpoint,
        args.boundary_recording_dir,
        out_dir / "boundary_windows",
        args.threshold,
        args.windows_per_recording,
        short_audio_augmentation=args.short_audio_augmentation,
        short_window_ms=args.short_window_ms,
        short_target_rms=args.short_target_rms,
        short_max_gain=args.short_max_gain,
        speed_factors=parse_float_csv(args.speed_factors),
    )
    save_json(out_dir / "boundary_window_diagnostics.json", diagnostics)
    hard_negative_rows = load_hard_negative_rows(
        args.hard_negative_metadata,
        args.hard_negative_root,
        args.hard_negative_limit,
        exclude_manifest=args.hard_negative_exclude_manifest,
    )
    manifests = prepare_manifests(
        args.base_manifest_dir,
        boundary_rows,
        args.boundary_repeat,
        out_dir / "manifests",
        hard_negative_rows=hard_negative_rows,
        hard_negative_repeat=args.hard_negative_repeat,
    )
    config_path = write_config(
        args.base_config,
        manifests,
        args.checkpoint_dir,
        out_dir,
        out_dir / "config.yaml",
        args.epochs,
        args.lr,
        args.wake_weight,
        args.unknown_weight,
        args.max_train_batches_per_epoch,
        args.batch_size,
        args.num_workers,
        args.log_every_batches,
    )
    if args.baseline_summary_json:
        baseline = load_baseline_summary(
            args.baseline_summary_json,
            config_path,
            args.resume_checkpoint,
            args.target_audio,
            args.threshold,
            out_dir / "baseline",
            target_threshold=args.target_threshold,
            target_short_audio_branch=args.target_short_audio_branch,
            short_window_ms=args.short_window_ms,
            short_target_rms=args.short_target_rms,
            short_max_gain=args.short_max_gain,
        )
    else:
        baseline = evaluate_checkpoint(
            config_path,
            args.resume_checkpoint,
            manifests,
            args.threshold,
            out_dir / "baseline",
            args.long_positive_manifest,
            args.target_audio,
            target_threshold=args.target_threshold,
            target_short_audio_branch=args.target_short_audio_branch,
            short_window_ms=args.short_window_ms,
            short_target_rms=args.short_target_rms,
            short_max_gain=args.short_max_gain,
        )
    train_summary = train(config_path, resume=args.resume_checkpoint, resume_model_only=True)
    candidate = evaluate_checkpoint(
        config_path,
        train_summary["best_checkpoint"],
        manifests,
        args.threshold,
        out_dir / "candidate",
        args.long_positive_manifest,
        args.target_audio,
        target_threshold=args.target_threshold,
        target_short_audio_branch=args.target_short_audio_branch,
        short_window_ms=args.short_window_ms,
        short_target_rms=args.short_target_rms,
        short_max_gain=args.short_max_gain,
    )
    summary = {
        "config": str(config_path),
        "manifests": manifests,
        "boundary_diagnostics": diagnostics,
        "extra_hard_negative_rows": len(hard_negative_rows),
        "extra_hard_negative_repeat": args.hard_negative_repeat,
        "train": train_summary,
        "baseline": baseline,
        "candidate": candidate,
        "promotable": is_promotable(candidate, baseline, args),
        "acceptance": {
            "target_min_raw_hits": args.target_min_raw_hits,
            "max_frontend_false_triggers": args.max_frontend_false_triggers,
            "max_long_negative_far": args.max_long_negative_far,
            "max_tts_false_triggers": args.max_tts_false_triggers,
            "max_positive_drop": args.max_positive_drop,
        },
    }
    save_json(out_dir / "boundary_recovery_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", required=True)
    parser.add_argument("--resume_checkpoint", required=True)
    parser.add_argument("--base_manifest_dir", required=True)
    parser.add_argument("--boundary_recording_dir", default="data/recordings/frontend_demo/wake_miss")
    parser.add_argument("--hard_negative_metadata", default="")
    parser.add_argument("--hard_negative_root", default="")
    parser.add_argument("--hard_negative_exclude_manifest", default="")
    parser.add_argument("--hard_negative_limit", type=int, default=0)
    parser.add_argument("--hard_negative_repeat", type=int, default=1)
    parser.add_argument("--target_audio", required=True)
    parser.add_argument("--long_positive_manifest", default="")
    parser.add_argument("--baseline_summary_json", default="")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--target_threshold", type=float)
    parser.add_argument("--target_short_audio_branch", action="store_true")
    parser.add_argument("--windows_per_recording", type=int, default=12)
    parser.add_argument("--boundary_repeat", type=int, default=96)
    parser.add_argument("--short_audio_augmentation", action="store_true")
    parser.add_argument("--short_window_ms", type=int, default=720)
    parser.add_argument("--short_target_rms", type=float, default=0.03)
    parser.add_argument("--short_max_gain", type=float, default=12.0)
    parser.add_argument("--speed_factors", default="1.15,1.30,1.50")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--wake_weight", type=float, default=3.0)
    parser.add_argument("--unknown_weight", type=float, default=2.4)
    parser.add_argument("--max_train_batches_per_epoch", type=int, default=500)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--log_every_batches", type=int)
    parser.add_argument("--target_min_raw_hits", type=int, default=11)
    parser.add_argument("--max_frontend_false_triggers", type=int, default=1)
    parser.add_argument("--max_long_negative_far", type=float, default=0.0)
    parser.add_argument("--max_tts_false_triggers", type=int, default=0)
    parser.add_argument("--max_positive_drop", type=float, default=0.0025)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
