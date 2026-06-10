import csv
import math
from pathlib import Path

import torch

from wakeword.audio import save_audio
from wakeword.dataset import (
    WakewordDataset,
    choose_wake_window_start,
    crop_waveform_for_manifest_row,
    load_manifest,
)
from wakeword.localization import find_best_alignment, normalized_reference_name
from scripts.extract_localized_windows import extract_localized_windows, localized_window_starts
from scripts.localize_wake_manifest import make_localized_manifest


def test_find_best_alignment_locates_reference_inside_long_audio():
    sample_rate = 16000
    start_sec = 0.72
    ref_len = int(0.42 * sample_rate)
    t = torch.arange(ref_len, dtype=torch.float32) / sample_rate
    reference = 0.4 * torch.sin(2 * math.pi * 440 * t)
    raw = torch.zeros(int(1.8 * sample_rate), dtype=torch.float32)
    start = int(start_sec * sample_rate)
    raw[start : start + ref_len] = reference

    alignment = find_best_alignment(raw, reference, sample_rate=sample_rate)

    assert abs(alignment.start_sec - start_sec) < 0.01
    assert abs(alignment.end_sec - (start_sec + 0.42)) < 0.01
    assert alignment.score > 0.98


def test_normalized_reference_name_strips_loona_sequence_prefix():
    assert (
        normalized_reference_name(
            Path("loona_00042_iwrd-task_2266-userId_123-recorder_456.wav")
        )
        == "iwrd-task_2266-userId_123-recorder_456.wav"
    )


def test_manifest_preserves_optional_wake_location_columns(tmp_path: Path):
    manifest = tmp_path / "localized.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path",
                "label",
                "speaker_id",
                "environment",
                "device",
                "split",
                "duration_sec",
                "wake_start_sec",
                "wake_end_sec",
                "alignment_score",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "path": "long.wav",
                "label": "wake",
                "speaker_id": "speaker-a",
                "environment": "",
                "device": "",
                "split": "train",
                "duration_sec": "2.0",
                "wake_start_sec": "0.70",
                "wake_end_sec": "1.10",
                "alignment_score": "0.98",
            }
        )

    row = load_manifest(manifest)[0]

    assert row["wake_start_sec"] == 0.70
    assert row["wake_end_sec"] == 1.10
    assert row["alignment_score"] == 0.98


def test_choose_wake_window_start_centers_location_for_eval():
    start = choose_wake_window_start(
        total_samples=32000,
        clip_samples=16000,
        sample_rate=16000,
        wake_start_sec=1.10,
        wake_end_sec=1.30,
        train=False,
    )

    assert start == 11200


def test_wakeword_dataset_uses_localized_window_for_wake_rows(tmp_path: Path):
    sample_rate = 16000
    waveform = torch.zeros(sample_rate * 2, dtype=torch.float32)
    waveform[int(1.10 * sample_rate) : int(1.30 * sample_rate)] = 1.0
    audio_path = tmp_path / "long.wav"
    save_audio(audio_path, waveform, sample_rate)
    manifest = tmp_path / "localized.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path",
                "label",
                "speaker_id",
                "environment",
                "device",
                "split",
                "duration_sec",
                "wake_start_sec",
                "wake_end_sec",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "path": str(audio_path),
                "label": "wake",
                "speaker_id": "speaker-a",
                "environment": "",
                "device": "",
                "split": "val",
                "duration_sec": "2.0",
                "wake_start_sec": "1.10",
                "wake_end_sec": "1.30",
            }
        )

    dataset = WakewordDataset(
        manifest,
        {"sample_rate": sample_rate, "clip_duration_ms": 1000},
        {"n_mels": 40, "window_ms": 30, "hop_ms": 20, "normalize": True},
        train=False,
    )

    _features, _label, metadata = dataset[0]

    assert metadata["window_start_sec"] == 0.70
    assert metadata["wake_start_sec"] == 1.10


def test_wakeword_dataset_can_return_waveform_for_batched_feature_extraction(tmp_path: Path):
    sample_rate = 16000
    waveform = torch.ones(sample_rate, dtype=torch.float32) * 0.25
    audio_path = tmp_path / "short.wav"
    save_audio(audio_path, waveform, sample_rate)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path",
                "label",
                "speaker_id",
                "environment",
                "device",
                "split",
                "duration_sec",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "path": str(audio_path),
                "label": "wake",
                "speaker_id": "speaker-a",
                "environment": "",
                "device": "",
                "split": "train",
                "duration_sec": "1.0",
            }
        )

    dataset = WakewordDataset(
        manifest,
        {"sample_rate": sample_rate, "clip_duration_ms": 1000},
        {"n_mels": 40, "window_ms": 30, "hop_ms": 20, "normalize": True},
        train=False,
        return_waveform=True,
    )

    returned_waveform, label, metadata = dataset[0]

    assert returned_waveform.shape == (sample_rate,)
    assert label.item() == 0
    assert metadata["path"] == str(audio_path)


def test_crop_waveform_for_manifest_row_uses_location_without_training_randomness():
    sample_rate = 16000
    waveform = torch.arange(sample_rate * 2, dtype=torch.float32)
    row = {"label": "wake", "wake_start_sec": 1.10, "wake_end_sec": 1.30}

    cropped, window_start = crop_waveform_for_manifest_row(
        waveform,
        row,
        clip_samples=sample_rate,
        sample_rate=sample_rate,
        train=False,
    )

    assert window_start == int(0.70 * sample_rate)
    assert cropped[0].item() == window_start
    assert cropped.numel() == sample_rate


def test_make_localized_manifest_matches_references_and_writes_wake_bounds(tmp_path: Path):
    sample_rate = 16000
    raw_dir = tmp_path / "raw"
    ref_dir = tmp_path / "ref"
    raw_dir.mkdir()
    ref_dir.mkdir()
    generator = torch.Generator().manual_seed(123)
    ref = 0.3 * torch.randn(int(0.2 * sample_rate), generator=generator)
    raw = torch.zeros(int(1.0 * sample_rate), dtype=torch.float32)
    raw[int(0.35 * sample_rate) : int(0.55 * sample_rate)] = ref
    raw_path = raw_dir / "iwrd-task_2266-userId_123-recorder_456.wav"
    ref_path = ref_dir / "loona_00001_iwrd-task_2266-userId_123-recorder_456.wav"
    save_audio(raw_path, raw, sample_rate)
    save_audio(ref_path, ref, sample_rate)
    out = tmp_path / "localized.csv"

    summary = make_localized_manifest(raw_dir, ref_dir, out, sample_rate=sample_rate)

    rows = load_manifest(out)
    assert summary["matched"] == 1
    assert rows[0]["path"] == str(raw_path)
    assert rows[0]["speaker_id"] == "userId_123"
    assert abs(rows[0]["wake_start_sec"] - 0.35) < 0.02
    assert abs(rows[0]["wake_end_sec"] - 0.55) < 0.02


def test_localized_window_starts_cover_valid_range():
    starts = localized_window_starts(
        total_samples=32000,
        clip_samples=16000,
        sample_rate=16000,
        wake_start_sec=1.1,
        wake_end_sec=1.3,
        windows_per_sample=3,
    )

    assert starts == [4800, 10400, 16000]


def test_extract_localized_windows_writes_short_wavs_and_manifest(tmp_path: Path):
    sample_rate = 16000
    waveform = torch.zeros(sample_rate * 2, dtype=torch.float32)
    waveform[int(1.1 * sample_rate) : int(1.3 * sample_rate)] = 0.5
    raw_path = tmp_path / "long.wav"
    save_audio(raw_path, waveform, sample_rate)
    localized_manifest = tmp_path / "localized.csv"
    with localized_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path",
                "label",
                "speaker_id",
                "environment",
                "device",
                "split",
                "duration_sec",
                "wake_start_sec",
                "wake_end_sec",
                "alignment_score",
                "source_path",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "path": str(raw_path),
                "label": "wake",
                "speaker_id": "speaker-a",
                "environment": "",
                "device": "",
                "split": "",
                "duration_sec": "2.0",
                "wake_start_sec": "1.1",
                "wake_end_sec": "1.3",
                "alignment_score": "1.0",
                "source_path": "ref.wav",
            }
        )

    summary = extract_localized_windows(
        localized_manifest,
        tmp_path / "windows",
        tmp_path / "windows.csv",
        windows_per_sample=2,
        sample_rate=sample_rate,
        clip_duration_ms=1000,
    )

    rows = load_manifest(tmp_path / "windows.csv")
    assert summary["windows"] == 2
    assert len(rows) == 2
    assert rows[0]["label"] == "wake"
    assert rows[0]["duration_sec"] == 1.0
    assert Path(rows[0]["path"]).exists()
