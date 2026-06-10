import csv
import json
from pathlib import Path

import torch

from scripts.transcribe_frontend_recordings import (
    ASR_LOAD_ATTEMPTS,
    build_asr_load_attempts,
    build_transcribe_options,
    classify_transcript,
    contains_target_pronunciation,
    transcribe_frontend_recordings,
)
from wakeword.audio import save_audio


class FakeTranscriber:
    def __init__(self, transcripts: dict[str, str]) -> None:
        self.transcripts = transcripts

    def transcribe(self, wav_path: Path) -> dict:
        return {
            "text": self.transcripts[wav_path.name],
            "language": "zh",
            "confidence": 0.91,
            "model": "fake-whisper",
        }


def _write_recording(root: Path, bucket: str, name: str, result: str, trigger_count: int) -> Path:
    directory = root / bucket
    directory.mkdir(parents=True, exist_ok=True)
    wav_path = directory / f"{name}.wav"
    save_audio(wav_path, torch.zeros(16000), 16000)
    metadata = {
        "wav_path": str(wav_path),
        "result": result,
        "mode": "continuous",
        "sample_rate": 16000,
        "num_samples": 16000,
        "duration_sec": 1.0,
        "threshold": 0.8,
        "max_score": 0.93,
        "trigger_count": trigger_count,
    }
    (directory / f"{name}.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )
    return wav_path


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_contains_target_pronunciation_blocks_loona_variants():
    for text in ["loona", "Luna", "Runa", "lona", "露娜", "鲁娜", "路娜", "卢娜", "璐娜", "lunar"]:
        assert contains_target_pronunciation(text)
    assert not contains_target_pronunciation("打开客厅灯")
    assert not contains_target_pronunciation("hello robot")


def test_classify_transcript_uses_trigger_and_target_rules():
    assert classify_transcript("打开客厅灯", {"trigger_count": 2}) == "hard_negative"
    assert classify_transcript("露娜过来", {"trigger_count": 2}) == "positive_candidate"
    assert classify_transcript("", {"trigger_count": 2}) == "review"
    assert classify_transcript("打开客厅灯", {"trigger_count": 0}) == "review"


def test_asr_load_attempts_fall_back_to_cpu_int8():
    assert ASR_LOAD_ATTEMPTS[0] == ("large-v3", "cuda", "float16")
    assert ("medium", "cpu", "int8") in ASR_LOAD_ATTEMPTS
    assert ASR_LOAD_ATTEMPTS[-1] == ("small", "cpu", "int8")
    assert build_asr_load_attempts("medium", "cuda", "float16") == [
        ("medium", "cuda", "float16"),
        ("medium", "cpu", "int8"),
        ("small", "cpu", "int8"),
    ]


def test_build_transcribe_options_supports_forced_language_and_prompt():
    assert build_transcribe_options("", "", True) == {"vad_filter": True}
    assert build_transcribe_options("en", "The wake word is Luna.", False) == {
        "language": "en",
        "initial_prompt": "The wake word is Luna.",
        "vad_filter": False,
    }


def test_transcribe_frontend_recordings_writes_hard_negative_metadata(tmp_path: Path):
    recording_dir = tmp_path / "recordings"
    false_wake = _write_recording(
        recording_dir,
        "false_wake",
        "false_one",
        result="false_wake",
        trigger_count=3,
    )
    target_like = _write_recording(
        recording_dir,
        "wake_success",
        "target_like",
        result="wake_success",
        trigger_count=1,
    )
    _write_recording(
        recording_dir,
        "wake_miss",
        "miss_one",
        result="wake_miss",
        trigger_count=0,
    )
    out_dir = tmp_path / "frontend_asr"

    result = transcribe_frontend_recordings(
        recording_dir=recording_dir,
        out_dir=out_dir,
        transcriber=FakeTranscriber(
            {
                false_wake.name: "打开客厅灯",
                target_like.name: "loona",
                "miss_one.wav": "hello robot",
            }
        ),
        asr_model="fake-whisper",
        threshold=0.8,
    )

    metadata_rows = _read_csv(out_dir / "metadata.csv")
    review_rows = _read_csv(out_dir / "review.csv")
    assert result["hard_negative_count"] == 1
    assert result["positive_candidate_count"] == 1
    assert result["review_count"] == 1
    assert len(metadata_rows) == 1
    assert metadata_rows[0]["label"] == "unknown"
    assert metadata_rows[0]["transcript"] == "打开客厅灯"
    assert Path(out_dir / metadata_rows[0]["path"]).exists()
    assert {row["bucket"] for row in review_rows} == {"positive_candidate", "review"}
