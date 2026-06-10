import csv
from pathlib import Path

from scripts.run_curriculum_rollback_training import (
    candidate_is_promotable,
    prepare_curriculum_stage_manifests,
    repair_missing_audio_paths,
    select_recommended_candidate,
)


BASE_FIELDS = [
    "path",
    "label",
    "speaker_id",
    "environment",
    "device",
    "split",
    "duration_sec",
]


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or BASE_FIELDS
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _base_row(path: str, label: str, speaker: str, split: str = "") -> dict:
    return {
        "path": path,
        "label": label,
        "speaker_id": speaker,
        "environment": "",
        "device": "",
        "split": split,
        "duration_sec": "1.5",
    }


def test_prepare_curriculum_stage_manifests_merges_tts_and_frontend_hard_negatives(tmp_path: Path):
    base = tmp_path / "base"
    _write_csv(base / "train.csv", [_base_row("wake_train.wav", "wake", "s1", "train")])
    _write_csv(base / "val.csv", [_base_row("wake_val.wav", "wake", "s2", "val")])
    _write_csv(base / "test_positive.csv", [_base_row("wake_test.wav", "wake", "s3", "test_positive")])
    _write_csv(base / "long_negative.csv", [_base_row("neg_long.wav", "unknown", "n1", "long_negative")])
    _write_csv(base / "long_positive.csv", [_base_row("long_pos.wav", "wake", "s4", "")])

    tts_dir = tmp_path / "tts"
    tts_rows = []
    for index in range(12):
        tts_rows.append(
            {
                **_base_row(f"tts_{index:03d}.wav", "unknown", "tts_voice"),
                "item_id": f"tts_{index:03d}",
                "syllable_count": str((index % 4) + 1),
            }
        )
    _write_csv(tts_dir / "metadata.csv", tts_rows, BASE_FIELDS + ["item_id", "syllable_count"])

    hard_dir = tmp_path / "hard"
    hard_rows = [
        {
            **_base_row(f"hard_{index:03d}.wav", "unknown", f"frontend_{index}"),
            "transcript": "打开灯",
            "bucket": "hard_negative",
        }
        for index in range(5)
    ]
    _write_csv(hard_dir / "metadata.csv", hard_rows, BASE_FIELDS + ["transcript", "bucket"])

    manifests = prepare_curriculum_stage_manifests(
        base_train=base / "train.csv",
        base_val=base / "val.csv",
        base_test_positive=base / "test_positive.csv",
        base_long_negative=base / "long_negative.csv",
        tts_metadata=tts_dir / "metadata.csv",
        tts_root=tts_dir,
        stage_count=10,
        out_dir=tmp_path / "stage",
        frontend_hard_negative_metadata=hard_dir / "metadata.csv",
        frontend_hard_negative_root=hard_dir,
        frontend_hard_negative_repeat=3,
        long_positive_manifest=base / "long_positive.csv",
        seed=13,
    )

    train_rows = _read_csv(Path(manifests["train_manifest"]))
    val_rows = _read_csv(Path(manifests["val_manifest"]))
    tts_heldout = _read_csv(Path(manifests["tts_heldout_manifest"]))
    frontend_heldout = _read_csv(Path(manifests["frontend_hard_negative_manifest"]))

    assert manifests["stage_count"] == 10
    assert manifests["num_frontend_train_effective"] == manifests["num_frontend_train"] * 3
    assert any(row["path"] == "long_pos.wav" for row in train_rows + val_rows)
    assert any("tts_" in row["path"] for row in train_rows)
    assert any("hard_" in row["path"] for row in train_rows + val_rows)
    assert sum(1 for row in train_rows if "hard_" in row["path"]) == manifests["num_frontend_train_effective"]
    assert {row["label"] for row in frontend_heldout} == {"unknown"}
    assert {row["path"] for row in train_rows}.isdisjoint({row["path"] for row in tts_heldout})
    assert {row["path"] for row in train_rows}.isdisjoint({row["path"] for row in frontend_heldout})


def test_candidate_gate_requires_positive_retention_and_hard_negative_reduction():
    baseline = {
        "positive": {"wake_rate": 0.99},
        "long_positive": {"postprocessor_rate": 0.98},
        "frontend_hard_negative": {"false_triggers": 100, "far_per_hour": 600.0},
    }
    good = {
        "positive": {"wake_rate": 0.986},
        "long_positive": {"postprocessor_rate": 0.976},
        "frontend_hard_negative": {"false_triggers": 25, "far_per_hour": 150.0},
    }
    weak_far = {
        "positive": {"wake_rate": 0.986},
        "long_positive": {"postprocessor_rate": 0.976},
        "frontend_hard_negative": {"false_triggers": 40, "far_per_hour": 240.0},
    }
    weak_wake = {
        "positive": {"wake_rate": 0.97},
        "long_positive": {"postprocessor_rate": 0.976},
        "frontend_hard_negative": {"false_triggers": 20, "far_per_hour": 120.0},
    }

    assert candidate_is_promotable(good, baseline)
    assert not candidate_is_promotable(weak_far, baseline)
    assert not candidate_is_promotable(weak_wake, baseline)


def test_repair_missing_audio_paths_maps_mac_absolute_path_to_cloud_copy(tmp_path: Path):
    cloud_positive = tmp_path / "cloud_positive"
    cloud_positive.mkdir()
    (cloud_positive / "loona_001.wav").write_bytes(b"RIFF")
    rows = [
        _base_row(
            "/local/loona_source_wav/loona_001.wav",
            "wake",
            "s1",
        ),
        _base_row("/already/there.wav", "unknown", "n1"),
    ]

    repaired = repair_missing_audio_paths(rows, search_dirs=[cloud_positive])

    assert repaired[0]["path"] == str(cloud_positive / "loona_001.wav")
    assert repaired[1]["path"] == "/already/there.wav"


def test_select_recommended_candidate_prefers_lowest_frontend_far():
    baseline = {
        "positive": {"wake_rate": 0.99},
        "long_positive": {"postprocessor_rate": 0.98},
        "frontend_hard_negative": {"false_triggers": 100, "far_per_hour": 600.0},
    }
    candidates = [
        {
            "stage": "stage_05000",
            "checkpoint": "a.pt",
            "eval": {
                "positive": {"wake_rate": 0.986},
                "long_positive": {"postprocessor_rate": 0.976},
                "frontend_hard_negative": {"false_triggers": 25, "far_per_hour": 150.0},
            },
        },
        {
            "stage": "stage_10000",
            "checkpoint": "b.pt",
            "eval": {
                "positive": {"wake_rate": 0.987},
                "long_positive": {"postprocessor_rate": 0.977},
                "frontend_hard_negative": {"false_triggers": 10, "far_per_hour": 60.0},
            },
        },
    ]

    selected = select_recommended_candidate(candidates, baseline)

    assert selected["stage"] == "stage_10000"
    assert selected["checkpoint"] == "b.pt"
