from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_tts_rollback_training import (
    _fieldnames,
    _read_csv,
    _tts_manifest_rows,
    _with_split,
    _write_csv,
    evaluate_stage,
    split_tts_rows,
    stage_name,
    write_stage_config,
)
from wakeword.eval_far import evaluate_far
from wakeword.train import train
from wakeword.utils import save_json


FRONTEND_EXTRA_COLUMNS = [
    "source_path",
    "source_result",
    "source_mode",
    "threshold",
    "max_score",
    "trigger_count",
    "transcript",
    "asr_language",
    "asr_confidence",
    "asr_model",
    "bucket",
    "excluded_reason",
]

POSITIVE_AUDIO_REPAIR_DIRS = [
    Path("data/raw/positive/loona_short_source_wav"),
    Path("data/raw/positive/loona_localized_windows"),
    Path("data/raw/positive/audio_training_loona_long"),
]


def _dedupe_rows(rows: list[dict]) -> list[dict]:
    seen = set()
    output = []
    for row in rows:
        key = row.get("path", "")
        if key in seen:
            continue
        seen.add(key)
        output.append(row)
    return output


def _repeat_rows(rows: list[dict], repeat: int) -> list[dict]:
    repeat = max(1, repeat)
    return [dict(row) for row in rows for _ in range(repeat)]


def _manifest_rows_from_metadata(metadata_path: str | Path | None, root: str | Path | None) -> list[dict]:
    if not metadata_path or not Path(metadata_path).exists():
        return []
    rows, _ = _read_csv(metadata_path)
    root_path = Path(root) if root else Path(metadata_path).parent
    output = []
    for row in rows:
        if row.get("excluded_reason"):
            continue
        path = Path(row["path"])
        if not path.is_absolute():
            path = root_path / path
        output.append(
            {
                **row,
                "path": str(path),
                "label": "unknown",
                "speaker_id": row.get("speaker_id") or "frontend_asr",
                "environment": row.get("environment") or "frontend_asr",
                "device": row.get("device") or "frontend_demo",
                "split": "",
                "duration_sec": row.get("duration_sec") or "1.500000",
            }
        )
    return output


def _read_manifest_if_present(path: str | Path | None) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    rows, _ = _read_csv(path)
    return rows


def repair_missing_audio_paths(
    rows: list[dict],
    search_dirs: list[str | Path] | None = None,
) -> list[dict]:
    search_roots = [Path(path) for path in (search_dirs or POSITIVE_AUDIO_REPAIR_DIRS)]
    repaired = []
    for row in rows:
        item = dict(row)
        path = Path(item.get("path", ""))
        if item.get("path") and path.is_absolute() and not path.exists():
            basename = path.name
            for root in search_roots:
                candidate = root / basename
                if candidate.exists():
                    item["path"] = str(candidate)
                    break
        source_path = item.get("source_path", "")
        if source_path:
            source = Path(source_path)
            if source.is_absolute() and not source.exists():
                basename = source.name
                for root in search_roots:
                    candidate = root / basename
                    if candidate.exists():
                        item["source_path"] = str(candidate)
                        break
        repaired.append(item)
    return repaired


def prepare_curriculum_stage_manifests(
    base_train: str | Path,
    base_val: str | Path,
    base_test_positive: str | Path,
    base_long_negative: str | Path,
    tts_metadata: str | Path,
    tts_root: str | Path,
    stage_count: int,
    out_dir: str | Path,
    frontend_hard_negative_metadata: str | Path | None = None,
    frontend_hard_negative_root: str | Path | None = None,
    frontend_hard_negative_repeat: int = 1,
    long_positive_manifest: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    base_train_rows, _ = _read_csv(base_train)
    base_val_rows, _ = _read_csv(base_val)
    base_test_rows, test_fields = _read_csv(base_test_positive)
    base_long_negative_rows, long_negative_fields = _read_csv(base_long_negative)
    base_train_rows = repair_missing_audio_paths(base_train_rows)
    base_val_rows = repair_missing_audio_paths(base_val_rows)
    base_test_rows = repair_missing_audio_paths(base_test_rows)
    base_long_negative_rows = repair_missing_audio_paths(base_long_negative_rows)

    long_positive_rows = repair_missing_audio_paths(_read_manifest_if_present(long_positive_manifest))
    long_positive_split = split_tts_rows(long_positive_rows, seed=seed + 101, train_ratio=0.9, val_ratio=0.1)
    if long_positive_rows and not long_positive_split["train"]:
        long_positive_split["train"] = long_positive_split["heldout"]
        long_positive_split["heldout"] = []

    tts_rows = _tts_manifest_rows(tts_metadata, tts_root)[:stage_count]
    tts_split = split_tts_rows(tts_rows, seed=seed)

    frontend_rows = _manifest_rows_from_metadata(
        frontend_hard_negative_metadata,
        frontend_hard_negative_root or (Path(frontend_hard_negative_metadata).parent if frontend_hard_negative_metadata else None),
    )
    frontend_split = split_tts_rows(frontend_rows, seed=seed + 202)
    frontend_train_rows = _with_split(frontend_split["train"], "train")
    repeated_frontend_train_rows = _repeat_rows(frontend_train_rows, frontend_hard_negative_repeat)

    base_train_combined = _dedupe_rows(
        base_train_rows
        + _with_split(long_positive_split["train"], "train")
        + _with_split(tts_split["train"], "train")
        + frontend_train_rows
    )
    if frontend_hard_negative_repeat > 1:
        frontend_paths = {row.get("path", "") for row in frontend_train_rows}
        train_without_frontend = [row for row in base_train_combined if row.get("path", "") not in frontend_paths]
        train_rows = train_without_frontend + repeated_frontend_train_rows
    else:
        train_rows = base_train_combined
    val_rows = _dedupe_rows(
        base_val_rows
        + _with_split(long_positive_split["val"], "val")
        + _with_split(tts_split["val"], "val")
        + _with_split(frontend_split["val"], "val")
    )
    tts_heldout_rows = _with_split(tts_split["heldout"], "tts_heldout")
    frontend_heldout_rows = _with_split(frontend_split["heldout"], "frontend_hard_negative")
    all_rows = (
        train_rows
        + val_rows
        + tts_heldout_rows
        + frontend_heldout_rows
        + base_test_rows
        + base_long_negative_rows
    )
    fieldnames = _fieldnames(all_rows)
    for column in FRONTEND_EXTRA_COLUMNS:
        if column not in fieldnames:
            fieldnames.append(column)

    train_manifest = _write_csv(out_dir / "train.csv", train_rows, fieldnames)
    val_manifest = _write_csv(out_dir / "val.csv", val_rows, fieldnames)
    test_positive_manifest = _write_csv(out_dir / "test_positive.csv", base_test_rows, test_fields)
    long_negative_manifest = _write_csv(out_dir / "long_negative.csv", base_long_negative_rows, long_negative_fields)
    tts_heldout_manifest = _write_csv(out_dir / "tts_heldout.csv", tts_heldout_rows, fieldnames)
    frontend_manifest = _write_csv(
        out_dir / "frontend_hard_negative.csv",
        frontend_heldout_rows,
        fieldnames,
    )
    mixed_manifest = _write_csv(out_dir / "mixed_all.csv", all_rows, fieldnames)
    return {
        "stage_count": stage_count,
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "test_positive_manifest": str(test_positive_manifest),
        "long_negative_manifest": str(long_negative_manifest),
        "tts_heldout_manifest": str(tts_heldout_manifest),
        "frontend_hard_negative_manifest": str(frontend_manifest),
        "mixed_manifest": str(mixed_manifest),
        "num_tts_train": len(tts_split["train"]),
        "num_tts_val": len(tts_split["val"]),
        "num_tts_heldout": len(tts_split["heldout"]),
        "num_frontend_train": len(frontend_split["train"]),
        "num_frontend_train_effective": len(repeated_frontend_train_rows),
        "frontend_hard_negative_repeat": max(1, frontend_hard_negative_repeat),
        "num_frontend_val": len(frontend_split["val"]),
        "num_frontend_heldout": len(frontend_split["heldout"]),
        "num_long_positive_train": len(long_positive_split["train"]),
        "num_long_positive_val": len(long_positive_split["val"]),
    }


def candidate_is_promotable(
    candidate_eval: dict[str, Any],
    baseline_eval: dict[str, Any],
    max_positive_drop: float = 0.005,
    hard_negative_reduction: float = 0.70,
) -> bool:
    positive_ok = candidate_eval.get("positive", {}).get("wake_rate", 0.0) >= (
        baseline_eval.get("positive", {}).get("wake_rate", 0.0) - max_positive_drop
    )
    long_positive = candidate_eval.get("long_positive")
    baseline_long_positive = baseline_eval.get("long_positive")
    long_positive_ok = True
    if long_positive and baseline_long_positive:
        long_positive_ok = long_positive.get("postprocessor_rate", 0.0) >= (
            baseline_long_positive.get("postprocessor_rate", 0.0) - max_positive_drop
        )
    baseline_false = baseline_eval.get("frontend_hard_negative", {}).get("false_triggers", 0)
    candidate_false = candidate_eval.get("frontend_hard_negative", {}).get("false_triggers", 0)
    if baseline_false <= 0:
        hard_negative_ok = candidate_false <= 0
    else:
        hard_negative_ok = candidate_false <= baseline_false * (1.0 - hard_negative_reduction)
    return positive_ok and long_positive_ok and hard_negative_ok


def _frontend_far(config_path, checkpoint_path, manifests, threshold, out_dir: Path) -> dict:
    return evaluate_far(
        config_path,
        checkpoint_path,
        manifests["frontend_hard_negative_manifest"],
        threshold,
        out_dir / "eval_far_frontend_hard_negative_threshold_080.json",
    )


def evaluate_curriculum_stage(
    config_path: str | Path,
    checkpoint_path: str | Path,
    manifests: dict[str, Any],
    threshold: float,
    out_dir: str | Path,
    long_positive_manifest: str | Path | None = None,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    summary = evaluate_stage(
        config_path,
        checkpoint_path,
        manifests,
        threshold,
        out_dir,
        long_positive_manifest=long_positive_manifest,
    )
    summary["frontend_hard_negative"] = _frontend_far(config_path, checkpoint_path, manifests, threshold, out_dir)
    if baseline:
        summary["promotable"] = candidate_is_promotable(summary, baseline)
    save_json(out_dir / "summary.json", summary)
    return summary


def select_recommended_candidate(
    candidates: list[dict[str, Any]],
    baseline_eval: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    promotable = []
    for candidate in candidates:
        evaluation = candidate.get("eval", {})
        is_promotable = (
            candidate_is_promotable(evaluation, baseline_eval)
            if baseline_eval is not None
            else bool(evaluation.get("promotable"))
        )
        if is_promotable:
            promotable.append(candidate)
    if not promotable:
        return None
    return min(
        promotable,
        key=lambda item: (
            item.get("eval", {}).get("frontend_hard_negative", {}).get("far_per_hour", float("inf")),
            item.get("eval", {}).get("frontend_hard_negative", {}).get("false_triggers", float("inf")),
        ),
    )


def run_curriculum_rollback(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    stage_counts = list(range(args.stage_size, args.max_count + 1, args.stage_size))
    current_resume = args.resume_checkpoint
    results = []
    for count in stage_counts:
        name = stage_name(count)
        stage_dir = root / name
        manifests = prepare_curriculum_stage_manifests(
            args.base_train,
            args.base_val,
            args.base_test_positive,
            args.base_long_negative,
            args.tts_metadata,
            args.tts_root,
            count,
            stage_dir / "manifests",
            frontend_hard_negative_metadata=args.frontend_hard_negative_metadata,
            frontend_hard_negative_root=args.frontend_hard_negative_root,
            frontend_hard_negative_repeat=args.frontend_hard_negative_repeat,
            long_positive_manifest=args.long_positive_manifest,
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
        baseline_summary = evaluate_curriculum_stage(
            config_path,
            args.resume_checkpoint,
            manifests,
            args.threshold,
            stage_dir / "baseline",
            long_positive_manifest=args.long_positive_manifest,
        )
        train_summary = train(config_path, resume=current_resume, resume_model_only=True)
        checkpoint = train_summary["best_checkpoint"]
        stage_eval = evaluate_curriculum_stage(
            config_path,
            checkpoint,
            manifests,
            args.threshold,
            stage_dir,
            long_positive_manifest=args.long_positive_manifest,
            baseline=baseline_summary,
        )
        if stage_eval.get("promotable"):
            current_resume = checkpoint
        results.append(
            {
                "stage": name,
                "checkpoint": checkpoint,
                "baseline": baseline_summary,
                "train": train_summary,
                "eval": stage_eval,
            }
        )

    final_result = None
    if not args.prepare_only and args.full_retrain:
        final_name = "final_full_retrain"
        final_dir = root / final_name
        final_manifests = prepare_curriculum_stage_manifests(
            args.base_train,
            args.base_val,
            args.base_test_positive,
            args.base_long_negative,
            args.tts_metadata,
            args.tts_root,
            args.max_count,
            final_dir / "manifests",
            frontend_hard_negative_metadata=args.frontend_hard_negative_metadata,
            frontend_hard_negative_root=args.frontend_hard_negative_root,
            frontend_hard_negative_repeat=args.frontend_hard_negative_repeat,
            long_positive_manifest=args.long_positive_manifest,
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
        final_baseline = evaluate_curriculum_stage(
            final_config,
            args.resume_checkpoint,
            final_manifests,
            args.threshold,
            final_dir / "baseline",
            long_positive_manifest=args.long_positive_manifest,
        )
        final_eval = evaluate_curriculum_stage(
            final_config,
            final_train["best_checkpoint"],
            final_manifests,
            args.threshold,
            final_dir,
            long_positive_manifest=args.long_positive_manifest,
            baseline=final_baseline,
        )
        final_result = {
            "stage": final_name,
            "checkpoint": final_train["best_checkpoint"],
            "baseline": final_baseline,
            "train": final_train,
            "eval": final_eval,
        }

    candidates = list(results)
    if final_result:
        candidates.append(final_result)
    recommended = select_recommended_candidate(candidates)
    summary = {
        "stages": results,
        "final_full_retrain": final_result,
        "recommended": recommended,
    }
    save_json(root / "curriculum_rollback_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/curriculum_rollback.yaml")
    parser.add_argument("--base_train", default="data/manifests/train.csv")
    parser.add_argument("--base_val", default="data/manifests/val.csv")
    parser.add_argument("--base_test_positive", default="data/manifests/test_positive.csv")
    parser.add_argument("--base_long_negative", default="data/manifests/long_negative.csv")
    parser.add_argument("--long_positive_manifest", default="data/manifests/audio_training_loona_long_positive.csv")
    parser.add_argument("--tts_metadata", default="data/raw/negative/tts_syllable_30000/metadata.csv")
    parser.add_argument("--tts_root", default="data/raw/negative/tts_syllable_30000")
    parser.add_argument("--frontend_hard_negative_metadata", default="data/raw/hard_negative/frontend_asr/metadata.csv")
    parser.add_argument("--frontend_hard_negative_root", default="data/raw/hard_negative/frontend_asr")
    parser.add_argument("--frontend_hard_negative_repeat", type=int, default=None)
    parser.add_argument("--resume_checkpoint", default="models/checkpoints/tts_rollback/stage_10000/best.pt")
    parser.add_argument("--out_dir", default="reports/curriculum_rollback")
    parser.add_argument("--checkpoint_root", default="models/checkpoints/curriculum_rollback")
    parser.add_argument("--stage_size", type=int, default=5000)
    parser.add_argument("--max_count", type=int, default=30000)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unknown_weight", type=float, default=3.5)
    parser.add_argument("--finetune_epochs", type=int, default=6)
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--full_retrain", action="store_true")
    args = parser.parse_args()
    if args.frontend_hard_negative_repeat is None:
        from wakeword.config import load_config

        config = load_config(args.config)
        args.frontend_hard_negative_repeat = int(
            config.get("curriculum_rollback", {}).get("frontend_hard_negative_repeat", 1)
        )
    print(run_curriculum_rollback(args))


if __name__ == "__main__":
    main()
