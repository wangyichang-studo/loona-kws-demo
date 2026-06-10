import csv
from pathlib import Path

import torch

from scripts.generate_tts_negatives import (
    KOKORO_MODEL_FILE,
    build_text_plan,
    generate_tts_dataset,
    is_allowed_negative_text,
)
from scripts.make_manifest import make_manifest
from scripts.run_tts_rollback_training import prepare_stage_manifests, split_tts_rows, stage_name
from wakeword.audio import save_audio
from wakeword.dataset import load_manifest


class TinySynthesizer:
    def synthesize(self, row, wav_path: Path, sample_rate: int, clip_samples: int) -> None:
        waveform = torch.zeros(clip_samples, dtype=torch.float32)
        waveform[0::320] = 0.1
        save_audio(wav_path, waveform, sample_rate)


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "path",
        "label",
        "speaker_id",
        "environment",
        "device",
        "split",
        "duration_sec",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_text_plan_is_reproducible_short_and_excludes_target_like_terms():
    blocked = ["loona", "luna", "lunar", "lulu", "露娜", "鲁娜", "路娜"]
    for text in blocked:
        assert not is_allowed_negative_text(text)

    plan_a = build_text_plan(count=24, engines=["kokoro", "piper"], seed=7)
    plan_b = build_text_plan(count=24, engines=["kokoro", "piper"], seed=7)

    assert plan_a == plan_b
    assert len(plan_a) == 24
    assert {row["engine"] for row in plan_a} == {"kokoro", "piper"}
    assert {"zh_redup", "zh_phrase", "en_short"}.issubset({row["category"] for row in plan_a})
    assert all(is_allowed_negative_text(row["text"]) for row in plan_a)
    assert all(len(row["text"].replace(" ", "")) <= 10 for row in plan_a)
    assert all(row["engine"] == "piper" for row in plan_a if row["language"] == "zh")
    assert all(row["voice"] == "zh_CN-huayan-medium" for row in plan_a if row["language"] == "zh")
    assert all(row["engine"] == "kokoro" for row in plan_a if row["language"] == "en")


def test_kokoro_default_model_uses_stable_quantized_onnx():
    assert KOKORO_MODEL_FILE == "onnx/model_quantized.onnx"


def test_text_plan_balances_requested_syllable_curriculum():
    plan = build_text_plan(
        count=80,
        engines=["kokoro", "piper"],
        seed=9,
        syllable_curriculum=[1, 2, 3, 4],
    )

    assert len(plan) == 80
    assert [row["item_id"] for row in plan] == [f"tts_{index:06d}" for index in range(80)]
    assert {row["syllable_count"] for row in plan} == {"1", "2", "3", "4"}
    assert {row["language"] for row in plan} == {"zh", "en"}
    assert {row["engine"] for row in plan} == {"kokoro", "piper"}
    assert all(row["engine"] == "piper" for row in plan if row["language"] == "zh")
    assert any(row["engine"] == "kokoro" for row in plan if row["language"] == "en")
    assert any(row["engine"] == "piper" for row in plan if row["language"] == "en")
    assert {
        syllables: sum(1 for row in plan if row["syllable_count"] == syllables)
        for syllables in {"1", "2", "3", "4"}
    } == {"1": 20, "2": 20, "3": 20, "4": 20}
    assert len({(row["text"], row["engine"], row["voice"]) for row in plan}) >= 40
    assert all(row["phonetic_key"] for row in plan)
    assert all(row["text_family"] for row in plan)
    assert all(is_allowed_negative_text(row["text"]) for row in plan)


def test_generate_tts_dataset_writes_wavs_metadata_and_manifest_rows(tmp_path: Path):
    out_dir = tmp_path / "tts_short"
    text_plan_path = tmp_path / "tts_short_text_plan.csv"

    generate_tts_dataset(
        count=4,
        stage_size=2,
        engines=["mock"],
        seed=3,
        out_dir=out_dir,
        text_plan_path=text_plan_path,
        synthesizers={"mock": TinySynthesizer()},
    )

    metadata_rows = _read_csv(out_dir / "metadata.csv")
    text_plan_rows = _read_csv(text_plan_path)
    assert len(metadata_rows) == 4
    assert len(text_plan_rows) == 4
    assert len(list(out_dir.glob("*.wav"))) == 4
    assert {row["label"] for row in metadata_rows} == {"unknown"}
    assert all(row["speaker_id"].startswith("tts_mock_") for row in metadata_rows)

    manifest = tmp_path / "manifest.csv"
    make_manifest(None, out_dir, None, None, manifest)
    rows = load_manifest(manifest)
    assert len(rows) == 4
    assert {row["label"] for row in rows} == {"unknown"}
    assert all(row["speaker_id"].startswith("tts_mock_") for row in rows)


def test_generate_tts_dataset_persists_syllable_metadata(tmp_path: Path):
    out_dir = tmp_path / "tts_syllable"
    text_plan_path = tmp_path / "tts_syllable_text_plan.csv"

    generate_tts_dataset(
        count=8,
        stage_size=4,
        engines=["mock"],
        seed=4,
        out_dir=out_dir,
        text_plan_path=text_plan_path,
        syllable_curriculum=[1, 2, 3, 4],
        synthesizers={"mock": TinySynthesizer()},
    )

    metadata_rows = _read_csv(out_dir / "metadata.csv")
    text_plan_rows = _read_csv(text_plan_path)
    assert {row["syllable_count"] for row in metadata_rows} == {"1", "2", "3", "4"}
    assert {row["syllable_count"] for row in text_plan_rows} == {"1", "2", "3", "4"}
    assert all(row["phonetic_key"] for row in metadata_rows)
    assert all(row["text_family"] for row in metadata_rows)


def test_split_tts_rows_is_deterministic_and_path_disjoint():
    rows = [{"path": f"tts_{index:03d}.wav", "item_id": f"tts_{index:03d}"} for index in range(20)]

    split_a = split_tts_rows(rows, seed=11, train_ratio=0.7, val_ratio=0.15)
    split_b = split_tts_rows(rows, seed=11, train_ratio=0.7, val_ratio=0.15)

    assert split_a == split_b
    assert len(split_a["train"]) == 14
    assert len(split_a["val"]) == 3
    assert len(split_a["heldout"]) == 3
    train_paths = {row["path"] for row in split_a["train"]}
    val_paths = {row["path"] for row in split_a["val"]}
    heldout_paths = {row["path"] for row in split_a["heldout"]}
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(heldout_paths)
    assert val_paths.isdisjoint(heldout_paths)


def test_prepare_stage_manifests_merges_base_splits_and_tts_heldout(tmp_path: Path):
    base_dir = tmp_path / "base"
    _write_manifest(
        base_dir / "train.csv",
        [{"path": "wake_train.wav", "label": "wake", "speaker_id": "s1", "environment": "", "device": "", "split": "train", "duration_sec": "1.5"}],
    )
    _write_manifest(
        base_dir / "val.csv",
        [{"path": "wake_val.wav", "label": "wake", "speaker_id": "s2", "environment": "", "device": "", "split": "val", "duration_sec": "1.5"}],
    )
    _write_manifest(
        base_dir / "test_positive.csv",
        [{"path": "wake_test.wav", "label": "wake", "speaker_id": "s3", "environment": "", "device": "", "split": "test_positive", "duration_sec": "1.5"}],
    )
    _write_manifest(
        base_dir / "long_negative.csv",
        [{"path": "neg.wav", "label": "unknown", "speaker_id": "n1", "environment": "", "device": "", "split": "long_negative", "duration_sec": "1.5"}],
    )
    tts_dir = tmp_path / "tts"
    tts_dir.mkdir()
    with (tts_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "label", "speaker_id", "environment", "device", "duration_sec", "item_id"],
        )
        writer.writeheader()
        for index in range(10):
            writer.writerow(
                {
                    "path": f"tts_{index:03d}.wav",
                    "label": "unknown",
                    "speaker_id": "tts_mock_voice",
                    "environment": "tts_short",
                    "device": "mock",
                    "duration_sec": "1.5",
                    "item_id": f"tts_{index:03d}",
                }
            )

    result = prepare_stage_manifests(
        base_train=base_dir / "train.csv",
        base_val=base_dir / "val.csv",
        base_test_positive=base_dir / "test_positive.csv",
        base_long_negative=base_dir / "long_negative.csv",
        tts_metadata=tts_dir / "metadata.csv",
        tts_root=tts_dir,
        stage_count=10,
        out_dir=tmp_path / "stage",
        seed=5,
    )

    assert stage_name(2000) == "stage_02000"
    assert result["stage_count"] == 10
    assert Path(result["train_manifest"]).exists()
    assert Path(result["tts_heldout_manifest"]).exists()
    train_rows = _read_csv(Path(result["train_manifest"]))
    heldout_rows = _read_csv(Path(result["tts_heldout_manifest"]))
    assert any(row["path"] == "wake_train.wav" for row in train_rows)
    assert {row["label"] for row in heldout_rows} == {"unknown"}
    assert {row["path"] for row in train_rows}.isdisjoint({row["path"] for row in heldout_rows})
