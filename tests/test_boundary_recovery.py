import csv
from pathlib import Path

import torch

from scripts.run_boundary_recovery_training import (
    active_center_short_variant,
    load_hard_negative_rows,
    prepare_manifests,
    speed_perturb_centered,
)


FIELDS = ["path", "label", "speaker_id", "environment", "device", "split", "duration_sec"]


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _row(path: str, label: str) -> dict:
    return {
        "path": path,
        "label": label,
        "speaker_id": "s",
        "environment": "",
        "device": "",
        "split": "",
        "duration_sec": "1.5",
    }


def test_prepare_manifests_repeats_extra_hard_negatives(tmp_path: Path):
    base = tmp_path / "base"
    for name in ["train", "val", "test_positive", "long_negative", "tts_heldout", "frontend_hard_negative"]:
        _write_csv(base / f"{name}.csv", [_row(f"{name}.wav", "wake" if name == "test_positive" else "unknown")])

    manifests = prepare_manifests(
        base,
        boundary_rows=[_row("boundary.wav", "wake")],
        boundary_repeat=2,
        out_dir=tmp_path / "out",
        hard_negative_rows=[_row("hard.wav", "unknown")],
        hard_negative_repeat=3,
    )

    train_rows = _read_csv(Path(manifests["train_manifest"]))

    assert sum(1 for row in train_rows if row["path"] == "boundary.wav") == 2
    assert sum(1 for row in train_rows if row["path"] == "hard.wav") == 3


def test_load_hard_negative_rows_resolves_metadata_relative_paths(tmp_path: Path):
    root = tmp_path / "frontend_asr"
    _write_csv(
        root / "metadata.csv",
        [
            {**_row("audio/keep.wav", "unknown"), "excluded_reason": "", "bucket": "hard_negative"},
            {**_row("audio/drop.wav", "unknown"), "excluded_reason": "positive_candidate", "bucket": "review"},
        ],
        FIELDS + ["excluded_reason", "bucket"],
    )

    rows = load_hard_negative_rows(root / "metadata.csv", root, limit=10)

    assert len(rows) == 1
    assert rows[0]["path"] == str(root / "audio/keep.wav")
    assert rows[0]["label"] == "unknown"
    assert rows[0]["split"] == "train"


def test_load_hard_negative_rows_excludes_heldout_manifest_paths(tmp_path: Path):
    root = tmp_path / "frontend_asr"
    _write_csv(
        root / "metadata.csv",
        [
            {**_row("audio/heldout.wav", "unknown"), "excluded_reason": ""},
            {**_row("audio/train.wav", "unknown"), "excluded_reason": ""},
        ],
        FIELDS + ["excluded_reason"],
    )
    heldout = tmp_path / "heldout.csv"
    _write_csv(heldout, [_row(str(root / "audio/heldout.wav"), "unknown")])

    rows = load_hard_negative_rows(root / "metadata.csv", root, limit=0, exclude_manifest=heldout)

    assert [row["path"] for row in rows] == [str(root / "audio/train.wav")]


def test_active_center_short_variant_moves_edge_pulse_to_center():
    waveform = torch.zeros(24000)
    waveform[1200:3000] = 0.05

    centered = active_center_short_variant(
        waveform,
        sample_rate=16000,
        clip_samples=24000,
        short_window_ms=720,
        target_rms=0.03,
        max_gain=12.0,
    )

    center_slice = centered[10400:13600]
    edge_slice = centered[:3200]
    assert torch.sqrt(torch.mean(center_slice * center_slice)) > 0.015
    assert torch.sqrt(torch.mean(edge_slice * edge_slice)) < 0.001


def test_speed_perturb_centered_preserves_clip_length():
    waveform = torch.ones(24000) * 0.01

    faster = speed_perturb_centered(waveform, factor=1.5, clip_samples=24000)

    assert faster.numel() == 24000
