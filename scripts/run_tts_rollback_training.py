from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from random import Random
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from wakeword.audio import get_duration_sec, load_audio, pad_or_trim
from wakeword.dataset import LABEL_TO_ID, MANIFEST_COLUMNS, load_manifest
from wakeword.eval_far import evaluate_far
from wakeword.eval_positive import evaluate_positive
from wakeword.postprocess import WakewordPostProcessor
from wakeword.train import train
from wakeword.utils import build_extractor, build_model, load_checkpoint, load_config, resolve_device, save_json


TTS_EXTRA_COLUMNS = [
    "item_id",
    "text",
    "language",
    "category",
    "engine",
    "voice",
    "seed",
    "stage",
    "excluded_reason",
]


def stage_name(count: int) -> str:
    return f"stage_{count:05d}"


def _read_csv(path: str | Path) -> tuple[list[dict], list[str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def _fieldnames(rows: list[dict]) -> list[str]:
    extras = []
    for row in rows:
        for key in row:
            if key not in MANIFEST_COLUMNS and key not in extras:
                extras.append(key)
    ordered_extras = [key for key in TTS_EXTRA_COLUMNS if key in extras]
    ordered_extras += sorted(key for key in extras if key not in ordered_extras)
    return MANIFEST_COLUMNS + ordered_extras


def _write_csv(path: str | Path, rows: list[dict], fieldnames: list[str] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = _fieldnames(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _with_split(rows: list[dict], split: str) -> list[dict]:
    output = []
    for row in rows:
        item = dict(row)
        item["split"] = split
        output.append(item)
    return output


def _tts_manifest_rows(metadata_path: str | Path, tts_root: str | Path) -> list[dict]:
    rows, _fieldnames_in = _read_csv(metadata_path)
    root = Path(tts_root)
    output = []
    for row in rows:
        if row.get("excluded_reason"):
            continue
        path = Path(row["path"])
        if not path.is_absolute():
            path = root / path
        output.append(
            {
                "path": str(path),
                "label": "unknown",
                "speaker_id": row.get("speaker_id") or f"tts_{row.get('engine', 'unknown')}_{row.get('voice', 'voice')}",
                "environment": row.get("environment") or "tts_short",
                "device": row.get("device") or row.get("engine") or "tts",
                "split": "",
                "duration_sec": row.get("duration_sec") or "1.500000",
                "item_id": row.get("item_id", ""),
                "text": row.get("text", ""),
                "language": row.get("language", ""),
                "category": row.get("category", ""),
                "engine": row.get("engine", ""),
                "voice": row.get("voice", ""),
                "seed": row.get("seed", ""),
                "stage": row.get("stage", ""),
                "excluded_reason": row.get("excluded_reason", ""),
            }
        )
    return output


def split_tts_rows(
    rows: list[dict],
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> dict[str, list[dict]]:
    rows = [dict(row) for row in rows]
    rng = Random(seed)
    rng.shuffle(rows)
    total = len(rows)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    return {
        "train": rows[:train_count],
        "val": rows[train_count : train_count + val_count],
        "heldout": rows[train_count + val_count :],
    }


def prepare_stage_manifests(
    base_train: str | Path,
    base_val: str | Path,
    base_test_positive: str | Path,
    base_long_negative: str | Path,
    tts_metadata: str | Path,
    tts_root: str | Path,
    stage_count: int,
    out_dir: str | Path,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    base_train_rows, _ = _read_csv(base_train)
    base_val_rows, _ = _read_csv(base_val)
    base_test_rows, test_fields = _read_csv(base_test_positive)
    base_long_negative_rows, long_negative_fields = _read_csv(base_long_negative)
    tts_rows = _tts_manifest_rows(tts_metadata, tts_root)[:stage_count]
    split = split_tts_rows(tts_rows, seed=seed)
    train_rows = base_train_rows + _with_split(split["train"], "train")
    val_rows = base_val_rows + _with_split(split["val"], "val")
    heldout_rows = _with_split(split["heldout"], "tts_heldout")
    all_rows = train_rows + val_rows + heldout_rows + base_test_rows + base_long_negative_rows
    fieldnames = _fieldnames(all_rows)
    train_manifest = _write_csv(out_dir / "train.csv", train_rows, fieldnames)
    val_manifest = _write_csv(out_dir / "val.csv", val_rows, fieldnames)
    test_positive_manifest = _write_csv(out_dir / "test_positive.csv", base_test_rows, test_fields)
    long_negative_manifest = _write_csv(out_dir / "long_negative.csv", base_long_negative_rows, long_negative_fields)
    tts_heldout_manifest = _write_csv(out_dir / "tts_heldout.csv", heldout_rows, fieldnames)
    mixed_manifest = _write_csv(out_dir / "mixed_all.csv", all_rows, fieldnames)
    return {
        "stage_count": stage_count,
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "test_positive_manifest": str(test_positive_manifest),
        "long_negative_manifest": str(long_negative_manifest),
        "tts_heldout_manifest": str(tts_heldout_manifest),
        "mixed_manifest": str(mixed_manifest),
        "num_tts_train": len(split["train"]),
        "num_tts_val": len(split["val"]),
        "num_tts_heldout": len(split["heldout"]),
    }


def write_stage_config(
    base_config: str | Path,
    stage_dir: str | Path,
    manifests: dict[str, Any],
    checkpoint_dir: str | Path,
    report_dir: str | Path,
    unknown_weight: float = 3.0,
    epochs: int | None = None,
) -> Path:
    config = load_config(base_config)
    config["paths"]["train_manifest"] = manifests["train_manifest"]
    config["paths"]["val_manifest"] = manifests["val_manifest"]
    config["paths"]["test_positive_manifest"] = manifests["test_positive_manifest"]
    config["paths"]["long_negative_manifest"] = manifests["long_negative_manifest"]
    config["paths"]["checkpoint_dir"] = str(checkpoint_dir)
    config["paths"]["report_dir"] = str(report_dir)
    config.setdefault("training", {}).setdefault("class_weights", {})["unknown"] = float(unknown_weight)
    if epochs is not None:
        config["training"]["epochs"] = int(epochs)
    path = Path(stage_dir) / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def evaluate_stage(
    config_path: str | Path,
    checkpoint_path: str | Path,
    manifests: dict[str, Any],
    threshold: float,
    out_dir: str | Path,
    long_positive_manifest: str | Path | None = None,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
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
    long_positive = None
    if long_positive_manifest and Path(long_positive_manifest).exists():
        long_positive = evaluate_positive_streaming(
            config_path,
            checkpoint_path,
            long_positive_manifest,
            threshold,
            out_dir / "eval_positive_long_streaming_threshold_080.json",
        )
    promotable = True
    if baseline:
        promotable = (
            positive["wake_rate"] >= baseline["positive"]["wake_rate"]
            and long_negative["far_per_hour"] <= baseline["long_negative"]["far_per_hour"]
            and tts_heldout["false_triggers"] <= baseline["tts_heldout"]["false_triggers"]
        )
        if long_positive and baseline.get("long_positive"):
            promotable = promotable and (
                long_positive["postprocessor_rate"] >= baseline["long_positive"]["postprocessor_rate"]
            )
    summary = {
        "threshold": threshold,
        "positive": positive,
        "long_positive": long_positive,
        "long_negative": long_negative,
        "tts_heldout": tts_heldout,
        "promotable": promotable,
    }
    save_json(out_dir / "summary.json", summary)
    return summary


def _score_window(model, extractor, waveform, device) -> float:
    with torch.no_grad():
        features = extractor(waveform.to(device)).to(device)
        logits = model(features)
        probs = torch.softmax(logits, dim=1)
    return float(probs[0, LABEL_TO_ID["wake"]].cpu())


def evaluate_positive_streaming(
    config_path: str | Path,
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    threshold: float,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    device = resolve_device(config.get("training", {}).get("device", "auto"))
    model = build_model(config).to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    extractor = build_extractor(config).to(device)
    sample_rate = int(config["audio"].get("sample_rate", 16000))
    clip_samples = int(sample_rate * int(config["audio"].get("clip_duration_ms", 1500)) / 1000)
    step_ms = int(config["postprocess"].get("score_step_ms", 80))
    step_samples = max(1, int(sample_rate * step_ms / 1000))
    rows = [row for row in load_manifest(manifest_path) if row["label"] == "wake"]
    any_window_count = 0
    postprocessor_count = 0
    total_duration = 0.0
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
        any_window = False
        postprocessor_trigger = False
        for start in starts:
            window = pad_or_trim(waveform[start : start + clip_samples], clip_samples)
            score = _score_window(model, extractor, window, device)
            any_window = any_window or score >= threshold
            trigger, _smooth, _state = processor.update(score, int(start * 1000 / sample_rate))
            postprocessor_trigger = postprocessor_trigger or trigger
        any_window_count += int(any_window)
        postprocessor_count += int(postprocessor_trigger)
    result = {
        "threshold": threshold,
        "num_samples": len(rows),
        "total_duration_sec": total_duration,
        "any_window_count": any_window_count,
        "any_window_rate": any_window_count / max(len(rows), 1),
        "postprocessor_count": postprocessor_count,
        "postprocessor_rate": postprocessor_count / max(len(rows), 1),
    }
    if out_path:
        save_json(out_path, result)
    return result


def run_tts_rollback(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    stage_counts = list(range(args.stage_size, args.max_count + 1, args.stage_size))
    results = []
    for count in stage_counts:
        name = stage_name(count)
        stage_dir = root / name
        manifests = prepare_stage_manifests(
            args.base_train,
            args.base_val,
            args.base_test_positive,
            args.base_long_negative,
            args.tts_metadata,
            args.tts_root,
            count,
            stage_dir / "manifests",
            seed=args.seed,
        )
        config_path = write_stage_config(
            args.config,
            stage_dir,
            manifests,
            Path(args.checkpoint_root) / name,
            stage_dir,
            unknown_weight=args.unknown_weight,
            epochs=args.finetune_epochs,
        )
        if args.prepare_only:
            results.append({"stage": name, "manifests": manifests, "config": str(config_path)})
            continue
        baseline_summary = evaluate_stage(
            config_path,
            args.resume_checkpoint,
            manifests,
            args.threshold,
            stage_dir / "baseline",
            long_positive_manifest=args.long_positive_manifest,
        )
        summary = train(config_path, resume=args.resume_checkpoint, resume_model_only=True)
        checkpoint = summary["best_checkpoint"]
        stage_result = evaluate_stage(
            config_path,
            checkpoint,
            manifests,
            args.threshold,
            stage_dir,
            long_positive_manifest=args.long_positive_manifest,
            baseline=baseline_summary,
        )
        results.append({"stage": name, "train": summary, "eval": stage_result})
    final_result = None
    if not args.prepare_only and args.full_retrain:
        final_name = "final_full_retrain"
        final_dir = root / final_name
        final_manifests = prepare_stage_manifests(
            args.base_train,
            args.base_val,
            args.base_test_positive,
            args.base_long_negative,
            args.tts_metadata,
            args.tts_root,
            args.max_count,
            final_dir / "manifests",
            seed=args.seed,
        )
        final_config = write_stage_config(
            args.config,
            final_dir,
            final_manifests,
            Path(args.checkpoint_root) / final_name,
            final_dir,
            unknown_weight=args.unknown_weight,
            epochs=None,
        )
        final_train = train(final_config, resume=None)
        final_baseline = evaluate_stage(
            final_config,
            args.resume_checkpoint,
            final_manifests,
            args.threshold,
            final_dir / "baseline",
            long_positive_manifest=args.long_positive_manifest,
        )
        final_eval = evaluate_stage(
            final_config,
            final_train["best_checkpoint"],
            final_manifests,
            args.threshold,
            final_dir,
            long_positive_manifest=args.long_positive_manifest,
            baseline=final_baseline,
        )
        final_result = {"train": final_train, "eval": final_eval}
    summary = {"stages": results, "final_full_retrain": final_result}
    save_json(root / "rollback_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tts_rollback.yaml")
    parser.add_argument("--base_train", default="data/manifests/train.csv")
    parser.add_argument("--base_val", default="data/manifests/val.csv")
    parser.add_argument("--base_test_positive", default="data/manifests/test_positive.csv")
    parser.add_argument("--base_long_negative", default="data/manifests/long_negative.csv")
    parser.add_argument("--tts_metadata", default="data/raw/negative/tts_short_10000/metadata.csv")
    parser.add_argument("--tts_root", default="data/raw/negative/tts_short_10000")
    parser.add_argument("--resume_checkpoint", default="models/checkpoints/best.pt")
    parser.add_argument("--out_dir", default="reports/tts_rollback")
    parser.add_argument("--checkpoint_root", default="models/checkpoints/tts_rollback")
    parser.add_argument("--stage_size", type=int, default=2000)
    parser.add_argument("--max_count", type=int, default=10000)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--long_positive_manifest", default="data/manifests/audio_training_loona_long_positive.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unknown_weight", type=float, default=3.0)
    parser.add_argument("--finetune_epochs", type=int, default=6)
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--full_retrain", action="store_true")
    args = parser.parse_args()
    print(run_tts_rollback(args))


if __name__ == "__main__":
    main()
