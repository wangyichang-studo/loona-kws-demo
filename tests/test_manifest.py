import csv
from pathlib import Path

from wakeword.dataset import LABEL_TO_ID, load_manifest
from scripts.make_manifest import infer_speaker_id, make_manifest
from scripts.split_manifest import split_manifest
from scripts.extract_similar_negatives import _matches


def test_manifest_parser_preserves_metadata_and_maps_labels(tmp_path: Path):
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
                "path": "data/raw/positive/a.wav",
                "label": "wake",
                "speaker_id": "speaker-a",
                "environment": "office",
                "device": "usb",
                "split": "train",
                "duration_sec": "1.5",
            }
        )

    rows = load_manifest(manifest)

    assert LABEL_TO_ID == {"wake": 0, "unknown": 1, "silence": 2}
    assert rows[0]["label"] == "wake"
    assert rows[0]["label_id"] == 0
    assert rows[0]["speaker_id"] == "speaker-a"
    assert rows[0]["duration_sec"] == 1.5


def test_infer_speaker_id_parses_loona_user_id():
    path = Path(
        "loona_00567_iwrd-task_2266-userId_41324-recorder_20439-"
        "220711-bedroom-30cm-ios-000041-1657501573048-m.wav"
    )

    assert infer_speaker_id(path) == "userId_41324"


def test_infer_speaker_id_parses_librispeech_speaker_prefix():
    assert infer_speaker_id(Path("librispeech_1272_128104_000001.wav")) == "librispeech_1272"


def test_make_manifest_finds_nested_wavs_and_preserves_speakers(tmp_path: Path):
    from wakeword.audio import save_audio
    import torch

    positive = tmp_path / "positive" / "nested"
    negative = tmp_path / "negative" / "nested"
    positive.mkdir(parents=True)
    negative.mkdir(parents=True)
    save_audio(
        positive
        / "loona_00001_iwrd-task_2262-userId_44669-recorder_53635-bedroom.wav",
        torch.zeros(1600),
        16000,
    )
    save_audio(negative / "librispeech_1272_128104_000001.wav", torch.zeros(1600), 16000)
    out = tmp_path / "all.csv"

    make_manifest(positive.parent, negative.parent, tmp_path / "missing_noise", tmp_path / "missing_hn", out)
    rows = load_manifest(out)

    assert len(rows) == 2
    assert {row["speaker_id"] for row in rows} == {"userId_44669", "librispeech_1272"}


def test_split_manifest_keeps_eval_paths_out_of_train_and_speakers_disjoint(tmp_path: Path):
    manifest = tmp_path / "all.csv"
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
        for speaker in range(8):
            for item in range(2):
                writer.writerow(
                    {
                        "path": f"pos_s{speaker}_{item}.wav",
                        "label": "wake",
                        "speaker_id": f"pos_{speaker}",
                        "environment": "",
                        "device": "",
                        "split": "",
                        "duration_sec": "0.7",
                    }
                )
        for speaker in range(8):
            for item in range(2):
                writer.writerow(
                    {
                        "path": f"neg_s{speaker}_{item}.wav",
                        "label": "unknown",
                        "speaker_id": f"neg_{speaker}",
                        "environment": "",
                        "device": "",
                        "split": "",
                        "duration_sec": "1.5",
                    }
                )

    split_manifest(
        manifest,
        tmp_path / "train.csv",
        tmp_path / "val.csv",
        tmp_path / "test_positive.csv",
        tmp_path / "long_negative.csv",
        train_ratio=0.75,
        val_ratio=0.1,
        seed=7,
    )

    splits = {name: load_manifest(tmp_path / f"{name}.csv") for name in ["train", "val", "test_positive", "long_negative"]}
    train_paths = {row["path"] for row in splits["train"]}
    assert train_paths.isdisjoint({row["path"] for row in splits["test_positive"]})
    assert train_paths.isdisjoint({row["path"] for row in splits["long_negative"]})
    assert {row["label"] for row in splits["test_positive"]} == {"wake"}
    assert {row["label"] for row in splits["long_negative"]} == {"unknown"}
    train_speakers = {row["speaker_id"] for row in splits["train"]}
    eval_speakers = {row["speaker_id"] for row in splits["val"] + splits["test_positive"] + splits["long_negative"]}
    assert train_speakers.isdisjoint(eval_speakers)


def test_split_manifest_preserves_optional_localization_columns(tmp_path: Path):
    manifest = tmp_path / "all.csv"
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
        for speaker in range(4):
            writer.writerow(
                {
                    "path": f"long_pos_s{speaker}.wav",
                    "label": "wake",
                    "speaker_id": f"pos_{speaker}",
                    "environment": "",
                    "device": "",
                    "split": "",
                    "duration_sec": "2.0",
                    "wake_start_sec": "0.70",
                    "wake_end_sec": "1.30",
                    "alignment_score": "0.99",
                }
            )

    split_manifest(
        manifest,
        tmp_path / "train.csv",
        tmp_path / "val.csv",
        tmp_path / "test_positive.csv",
        tmp_path / "long_negative.csv",
        train_ratio=0.5,
        val_ratio=0.25,
        seed=3,
    )

    rows = []
    for name in ["train", "val", "test_positive"]:
        rows.extend(load_manifest(tmp_path / f"{name}.csv"))

    assert rows
    assert all("wake_start_sec" in row for row in rows)
    assert {row["wake_start_sec"] for row in rows} == {0.70}
    assert {row["wake_end_sec"] for row in rows} == {1.30}


def test_similar_negative_match_uses_whole_words():
    assert _matches("SHE SPOKE TO LUCY IN A LOW VOICE", ["lucy", "low"]) == "lucy"
    assert _matches("THIS WORD SHOULD NOT MATCH GLOWING", ["low"]) is None
