from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_boundary_recovery_training import score_audio_windows
from scripts.transcribe_frontend_recordings import WhisperTranscriber
from wakeword.asr_verifier import TargetPronunciationMatcher, verify_candidate
from wakeword.audio import load_audio, pad_or_trim, save_audio
from wakeword.dataset import load_manifest
from wakeword.utils import load_config, save_json


DEFAULT_TARGET_AUDIO = (
    "data/recordings/frontend_demo/wake_miss/"
    "20260529_manual_wake_miss_bit_zhongguancun_loona_like.wav"
)


def parse_thresholds(text: str) -> list[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def collapse_candidate_events(
    rows: list[dict[str, Any]],
    threshold: float,
    cooldown_ms: int,
    cluster_gap_ms: int = 240,
) -> list[dict[str, Any]]:
    candidates = sorted(
        (row for row in rows if float(row.get("score", 0.0)) >= threshold),
        key=lambda row: float(row.get("time_sec", 0.0)),
    )
    events: list[dict[str, Any]] = []
    index = 0
    suppress_until_sec = -1.0
    while index < len(candidates):
        current = candidates[index]
        current_time = float(current.get("time_sec", 0.0))
        if current_time < suppress_until_sec:
            index += 1
            continue
        cluster = [current]
        last_time = current_time
        index += 1
        while index < len(candidates):
            next_row = candidates[index]
            next_time = float(next_row.get("time_sec", 0.0))
            if (next_time - last_time) * 1000.0 > cluster_gap_ms:
                break
            cluster.append(next_row)
            last_time = next_time
            index += 1
        best = max(cluster, key=lambda row: float(row.get("score", 0.0)))
        events.append(
            {
                "time_sec": float(best.get("time_sec", 0.0)),
                "score": float(best.get("score", 0.0)),
                "start_sample": int(best.get("start_sample", 0)),
            }
        )
        suppress_until_sec = float(best.get("time_sec", 0.0)) + cooldown_ms / 1000.0
    return events


def _extract_candidate_clip(
    audio_path: str | Path,
    out_path: str | Path,
    start_sample: int,
    sample_rate: int,
    pre_ms: int,
    post_ms: int,
) -> Path:
    waveform = load_audio(audio_path, sample_rate=sample_rate)
    pre_samples = int(sample_rate * pre_ms / 1000)
    total_samples = int(sample_rate * (pre_ms + post_ms) / 1000)
    clip_start = max(0, int(start_sample) - pre_samples)
    clip = pad_or_trim(waveform[clip_start : clip_start + total_samples], total_samples)
    save_audio(out_path, clip, sample_rate)
    return Path(out_path)


def _candidate_eval_for_audio(
    *,
    config: dict,
    checkpoint: str | Path,
    audio_path: str | Path,
    threshold: float,
    transcriber,
    matcher: TargetPronunciationMatcher,
    timeout_ms: int,
    high_confidence_score: float,
    max_asr_candidates: int,
    tmp_dir: Path,
    expected_label: str,
) -> dict[str, Any]:
    scored = score_audio_windows(config, checkpoint, audio_path, threshold)
    rows = scored.pop("rows")
    post = config.get("postprocess", {})
    events = collapse_candidate_events(
        rows,
        threshold=threshold,
        cooldown_ms=int(post.get("cooldown_ms", 2000)),
    )
    sample_rate = int(config["audio"].get("sample_rate", 16000))
    verifier_results = []
    for index, event in enumerate(events[:max_asr_candidates]):
        clip_path = _extract_candidate_clip(
            audio_path,
            tmp_dir / f"candidate_{index:05d}.wav",
            int(event["start_sample"]),
            sample_rate=sample_rate,
            pre_ms=1200,
            post_ms=800,
        )
        result = verify_candidate(
            score=float(event["score"]),
            clip_path=clip_path,
            transcriber=transcriber,
            matcher=matcher,
            high_confidence_score=high_confidence_score,
            timeout_ms=timeout_ms,
        )
        verifier_results.append(
            {
                "time_sec": event["time_sec"],
                "score": event["score"],
                "accepted": result.accepted,
                "transcript_or_label": result.transcript_or_label,
                "reason": result.reason,
                "latency_ms": result.latency_ms,
            }
        )
    accepted = [row for row in verifier_results if row["accepted"]]
    latencies = [float(row["latency_ms"]) for row in verifier_results]
    return {
        "audio_path": str(audio_path),
        "expected_label": expected_label,
        "threshold": threshold,
        "raw_hit_count": scored["raw_hit_count"],
        "candidate_event_count": len(events),
        "verified_count": len(verifier_results),
        "accepted_count": len(accepted),
        "max_score": scored["max_score"],
        "max_score_time_sec": scored["max_score_time_sec"],
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "verifier_results": verifier_results,
    }


def _manifest_audio_paths(manifest_path: str | Path, label: str, max_files: int) -> list[Path]:
    if not manifest_path or not Path(manifest_path).exists():
        return []
    rows = [row for row in load_manifest(manifest_path) if row["label"] == label]
    return [Path(row["path"]) for row in rows[:max_files]]


def evaluate_asr_verifier(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    matcher = TargetPronunciationMatcher.from_csv(args.target_variants)
    thresholds = parse_thresholds(args.candidate_thresholds)
    transcriber = WhisperTranscriber(
        args.asr_model,
        device=args.device,
        compute_type=args.compute_type,
        fallback_model=args.fallback_model,
        language=args.asr_language,
        initial_prompt=args.asr_initial_prompt,
        vad_filter=not args.disable_vad_filter,
    )
    target_paths: list[tuple[Path, str]] = []
    if args.target_audio and Path(args.target_audio).exists():
        target_paths.append((Path(args.target_audio), "wake"))
    target_paths += [(path, "wake") for path in _manifest_audio_paths(args.positive_manifest, "wake", args.max_files)]
    target_paths += [
        (path, "unknown") for path in _manifest_audio_paths(args.negative_manifest, "unknown", args.max_files)
    ]
    target_paths += [
        (path, "unknown")
        for path in _manifest_audio_paths(args.frontend_hard_negative_manifest, "unknown", args.max_files)
    ]

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "candidate_thresholds": thresholds,
        "target_variants": matcher.variants,
        "timeout_ms": args.timeout_ms,
        "high_confidence_score": args.high_confidence_score,
        "num_audio_files": len(target_paths),
        "by_threshold": {},
    }
    with tempfile.TemporaryDirectory(prefix="loona_asr_verifier_") as tmp:
        tmp_dir = Path(tmp)
        for threshold in thresholds:
            rows = [
                _candidate_eval_for_audio(
                    config=config,
                    checkpoint=args.checkpoint,
                    audio_path=path,
                    threshold=threshold,
                    transcriber=transcriber,
                    matcher=matcher,
                    timeout_ms=args.timeout_ms,
                    high_confidence_score=args.high_confidence_score,
                    max_asr_candidates=args.max_asr_candidates_per_audio,
                    tmp_dir=tmp_dir,
                    expected_label=label,
                )
                for path, label in target_paths
            ]
            wake_rows = [row for row in rows if row["expected_label"] == "wake"]
            negative_rows = [row for row in rows if row["expected_label"] != "wake"]
            report["by_threshold"][str(threshold)] = {
                "num_files": len(rows),
                "wake_accept_rate": (
                    sum(1 for row in wake_rows if row["accepted_count"] > 0) / max(len(wake_rows), 1)
                ),
                "negative_accept_count": sum(row["accepted_count"] for row in negative_rows),
                "rows": rows,
            }
    save_json(args.out, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--candidate_thresholds", default="0.65,0.70,0.80")
    parser.add_argument(
        "--target_variants",
        default="loona,luna,runa,lona,露娜,鲁娜,路娜,卢娜,璐娜",
    )
    parser.add_argument("--timeout_ms", type=int, default=400)
    parser.add_argument("--high_confidence_score", type=float, default=0.97)
    parser.add_argument("--asr_model", default="large-v3")
    parser.add_argument("--fallback_model", default="medium")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute_type", default="float16")
    parser.add_argument("--asr_language", default="")
    parser.add_argument("--asr_initial_prompt", default="")
    parser.add_argument("--disable_vad_filter", action="store_true")
    parser.add_argument("--target_audio", default=DEFAULT_TARGET_AUDIO)
    parser.add_argument("--positive_manifest", default="")
    parser.add_argument("--negative_manifest", default="")
    parser.add_argument("--frontend_hard_negative_manifest", default="")
    parser.add_argument("--max_files", type=int, default=20)
    parser.add_argument("--max_asr_candidates_per_audio", type=int, default=3)
    parser.add_argument("--out", default="reports/asr_verifier_eval/summary.json")
    args = parser.parse_args()
    print(json.dumps(evaluate_asr_verifier(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
