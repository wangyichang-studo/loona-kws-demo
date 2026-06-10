from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wakeword.audio import get_duration_sec
from wakeword.utils import save_json


TARGET_CHINESE_TERMS = {"露娜", "鲁娜", "路娜", "卢娜", "璐娜", "噜娜"}
TARGET_ENGLISH_TERMS = {
    "loona",
    "luna",
    "runa",
    "lunar",
    "loon",
    "loony",
    "lona",
    "lorna",
}
TARGET_PINYIN_KEYS = {
    "lu-na",
    "lv-na",
    "lü-na",
    "luo-na",
    "lou-na",
    "lu-nei",
    "lu-nuo",
}

METADATA_COLUMNS = [
    "path",
    "label",
    "speaker_id",
    "environment",
    "device",
    "split",
    "duration_sec",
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

ASR_LOAD_ATTEMPTS = [
    ("large-v3", "cuda", "float16"),
    ("medium", "cuda", "float16"),
    ("medium", "cpu", "int8"),
    ("small", "cpu", "int8"),
]


class Transcriber(Protocol):
    def transcribe(self, wav_path: Path) -> dict:
        ...


def build_asr_load_attempts(model_name: str, device: str, compute_type: str) -> list[tuple[str, str, str]]:
    requested = (model_name, device, compute_type)
    if model_name == "large-v3":
        candidates = ASR_LOAD_ATTEMPTS
    elif model_name == "medium":
        candidates = [
            ("medium", device, compute_type),
            ("medium", "cpu", "int8"),
            ("small", "cpu", "int8"),
        ]
    elif model_name == "small":
        candidates = [
            ("small", device, compute_type),
            ("small", "cpu", "int8"),
        ]
    else:
        candidates = [
            requested,
            ("medium", "cpu", "int8"),
            ("small", "cpu", "int8"),
        ]

    attempts = []
    for attempt in [requested, *candidates]:
        if attempt not in attempts:
            attempts.append(attempt)
    return attempts


def build_transcribe_options(language: str = "", initial_prompt: str = "", vad_filter: bool = True) -> dict:
    options = {"vad_filter": bool(vad_filter)}
    if language:
        options["language"] = language
    if initial_prompt:
        options["initial_prompt"] = initial_prompt
    return options


def _normalize_english(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _pinyin_key(text: str) -> str:
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return ""
    syllables = [item.lower().replace("v", "ü") for item in lazy_pinyin(text, style=Style.NORMAL, errors="ignore")]
    return "-".join(syllables)


def contains_target_pronunciation(text: str) -> bool:
    compact = text.replace(" ", "").strip().lower()
    if not compact:
        return False
    if any(term in text for term in TARGET_CHINESE_TERMS):
        return True
    english = _normalize_english(text)
    if any(term in english for term in TARGET_ENGLISH_TERMS):
        return True
    pinyin = _pinyin_key(text)
    return any(key in pinyin for key in TARGET_PINYIN_KEYS)


def _trigger_count(metadata: dict) -> int:
    try:
        return int(float(metadata.get("trigger_count") or 0))
    except (TypeError, ValueError):
        return 0


def classify_transcript(transcript: str, metadata: dict) -> str:
    text = transcript.strip()
    if not text:
        return "review"
    if _trigger_count(metadata) <= 0:
        return "review"
    if contains_target_pronunciation(text):
        return "positive_candidate"
    return "hard_negative"


class WhisperTranscriber:
    def __init__(
        self,
        model_name: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        fallback_model: str = "medium",
        language: str = "",
        initial_prompt: str = "",
        vad_filter: bool = True,
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Install faster-whisper first: pip install faster-whisper") from exc
        attempts = build_asr_load_attempts(model_name, device, compute_type)
        fallback_attempt = (fallback_model, device, compute_type)
        if model_name == "large-v3" and fallback_attempt not in attempts:
            attempts.insert(1, fallback_attempt)

        last_error: Exception | None = None
        for attempt_model, attempt_device, attempt_compute in attempts:
            try:
                self.model_name = attempt_model
                self.device = attempt_device
                self.compute_type = attempt_compute
                self.language = language
                self.initial_prompt = initial_prompt
                self.vad_filter = vad_filter
                self.model = WhisperModel(
                    attempt_model,
                    device=attempt_device,
                    compute_type=attempt_compute,
                )
                return
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"Failed to load faster-whisper model after fallbacks: {last_error}") from last_error

    def transcribe(self, wav_path: Path) -> dict:
        segments, info = self.model.transcribe(
            str(wav_path),
            beam_size=5,
            **build_transcribe_options(self.language, self.initial_prompt, self.vad_filter),
        )
        texts = []
        logprobs = []
        for segment in segments:
            texts.append(segment.text.strip())
            if getattr(segment, "avg_logprob", None) is not None:
                logprobs.append(float(segment.avg_logprob))
        confidence = math.exp(sum(logprobs) / len(logprobs)) if logprobs else 0.0
        return {
            "text": " ".join(text for text in texts if text).strip(),
            "language": getattr(info, "language", ""),
            "confidence": confidence,
            "model": f"{self.model_name}:{self.device}:{self.compute_type}",
        }


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: str | Path, rows: list[dict], fieldnames: list[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _recording_wavs(recording_dir: Path) -> list[Path]:
    buckets = ["false_wake", "wake_success", "wake_miss"]
    wavs = []
    for bucket in buckets:
        directory = recording_dir / bucket
        if directory.exists():
            wavs.extend(sorted(directory.glob("*.wav")))
    return wavs


def _metadata_row(
    wav_path: Path,
    copied_path: Path,
    out_dir: Path,
    metadata: dict,
    transcript: dict,
    bucket: str,
    excluded_reason: str = "",
) -> dict:
    return {
        "path": str(copied_path.relative_to(out_dir)) if copied_path else "",
        "label": "unknown",
        "speaker_id": f"frontend_{wav_path.parent.name}",
        "environment": "frontend_asr",
        "device": "frontend_demo",
        "split": "",
        "duration_sec": f"{get_duration_sec(wav_path):.6f}",
        "source_path": str(wav_path),
        "source_result": metadata.get("result", wav_path.parent.name),
        "source_mode": metadata.get("mode", ""),
        "threshold": metadata.get("threshold", ""),
        "max_score": metadata.get("max_score", ""),
        "trigger_count": metadata.get("trigger_count", ""),
        "transcript": transcript.get("text", ""),
        "asr_language": transcript.get("language", ""),
        "asr_confidence": transcript.get("confidence", ""),
        "asr_model": transcript.get("model", ""),
        "bucket": bucket,
        "excluded_reason": excluded_reason,
    }


def transcribe_frontend_recordings(
    recording_dir: str | Path = "data/recordings/frontend_demo",
    out_dir: str | Path = "data/raw/hard_negative/frontend_asr",
    transcriber: Transcriber | None = None,
    asr_model: str = "large-v3",
    asr_device: str = "cuda",
    asr_compute_type: str = "float16",
    threshold: float = 0.80,
    report_path: str | Path | None = None,
    asr_language: str = "",
    asr_initial_prompt: str = "",
    vad_filter: bool = True,
) -> dict:
    recording_dir = Path(recording_dir)
    out_dir = Path(out_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    transcriber = transcriber or WhisperTranscriber(
        asr_model,
        device=asr_device,
        compute_type=asr_compute_type,
        language=asr_language,
        initial_prompt=asr_initial_prompt,
        vad_filter=vad_filter,
    )

    hard_rows = []
    review_rows = []
    all_rows = []
    for index, wav_path in enumerate(_recording_wavs(recording_dir)):
        sidecar = wav_path.with_suffix(".json")
        metadata = _read_json(sidecar)
        metadata.setdefault("threshold", threshold)
        transcript = transcriber.transcribe(wav_path)
        bucket = classify_transcript(transcript.get("text", ""), metadata)
        copied_path = audio_dir / f"frontend_asr_{index:06d}_{wav_path.name}"
        if bucket == "hard_negative":
            shutil.copy2(wav_path, copied_path)
            row = _metadata_row(wav_path, copied_path, out_dir, metadata, transcript, bucket)
            hard_rows.append(row)
        else:
            row = _metadata_row(
                wav_path,
                copied_path,
                out_dir,
                metadata,
                transcript,
                bucket,
                excluded_reason=bucket,
            )
            review_rows.append(row)
        all_rows.append(row)

    metadata_path = _write_csv(out_dir / "metadata.csv", hard_rows, METADATA_COLUMNS)
    review_path = _write_csv(out_dir / "review.csv", review_rows, METADATA_COLUMNS)
    all_path = _write_csv(out_dir / "all_transcripts.csv", all_rows, METADATA_COLUMNS)
    summary = {
        "recording_dir": str(recording_dir),
        "out_dir": str(out_dir),
        "metadata_path": str(metadata_path),
        "review_path": str(review_path),
        "all_transcripts_path": str(all_path),
        "total_count": len(all_rows),
        "hard_negative_count": len(hard_rows),
        "positive_candidate_count": sum(1 for row in review_rows if row["bucket"] == "positive_candidate"),
        "review_count": sum(1 for row in review_rows if row["bucket"] == "review"),
        "threshold": threshold,
        "asr_model": asr_model,
    }
    save_json(out_dir / "summary.json", summary)
    if report_path:
        save_json(report_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording_dir", default="data/recordings/frontend_demo")
    parser.add_argument("--out_dir", default="data/raw/hard_negative/frontend_asr")
    parser.add_argument("--asr_model", default="large-v3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute_type", default="float16")
    parser.add_argument("--asr_language", default="")
    parser.add_argument("--asr_initial_prompt", default="")
    parser.add_argument("--disable_vad_filter", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--report_path", default="reports/frontend_asr_review/summary.json")
    args = parser.parse_args()
    print(
        transcribe_frontend_recordings(
            recording_dir=args.recording_dir,
            out_dir=args.out_dir,
            asr_model=args.asr_model,
            asr_device=args.device,
            asr_compute_type=args.compute_type,
            threshold=args.threshold,
            report_path=args.report_path,
            asr_language=args.asr_language,
            asr_initial_prompt=args.asr_initial_prompt,
            vad_filter=not args.disable_vad_filter,
        )
    )


if __name__ == "__main__":
    main()
