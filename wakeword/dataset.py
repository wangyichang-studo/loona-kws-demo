from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from wakeword.audio import load_audio, pad_or_trim
from wakeword.augment import AddNoise, ComposeAugment, RandomGain, RandomTimeShift, SpecAugment
from wakeword.features import LogMelExtractor

LABEL_TO_ID = {"wake": 0, "unknown": 1, "silence": 2}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
MANIFEST_COLUMNS = [
    "path",
    "label",
    "speaker_id",
    "environment",
    "device",
    "split",
    "duration_sec",
]
OPTIONAL_MANIFEST_COLUMNS = [
    "wake_start_sec",
    "wake_end_sec",
    "alignment_score",
    "source_path",
    "window_start_sec",
]


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in MANIFEST_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Manifest {path} is missing columns: {', '.join(missing)}")
        for row in reader:
            label = row["label"]
            if label not in LABEL_TO_ID:
                raise ValueError(f"Unsupported label {label!r} in manifest {path}")
            item = dict(row)
            item["label_id"] = LABEL_TO_ID[label]
            item["duration_sec"] = float(row["duration_sec"] or 0.0)
            for column in ["wake_start_sec", "wake_end_sec", "alignment_score", "window_start_sec"]:
                if column in item and item[column] != "":
                    item[column] = float(item[column])
            rows.append(item)
    return rows


def choose_wake_window_start(
    total_samples: int,
    clip_samples: int,
    sample_rate: int,
    wake_start_sec: float,
    wake_end_sec: float,
    train: bool,
    rng: random.Random | None = None,
) -> int:
    if total_samples <= clip_samples:
        return 0
    wake_start = max(0, int(round(wake_start_sec * sample_rate)))
    wake_end = min(total_samples, int(round(wake_end_sec * sample_rate)))
    if wake_end <= wake_start:
        wake_end = min(total_samples, wake_start + 1)

    min_start = max(0, wake_end - clip_samples)
    max_start = min(wake_start, total_samples - clip_samples)
    if min_start > max_start:
        center = (wake_start + wake_end) // 2
        centered = center - clip_samples // 2
        return max(0, min(centered, total_samples - clip_samples))
    if train:
        rng = rng or random
        return int(rng.randint(min_start, max_start))
    center = (wake_start + wake_end) // 2
    centered = center - clip_samples // 2
    return max(min_start, min(centered, max_start))


def crop_waveform_for_manifest_row(
    waveform: torch.Tensor,
    row: dict[str, Any],
    clip_samples: int,
    sample_rate: int,
    train: bool,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, int]:
    window_start = 0
    if (
        row.get("label") == "wake"
        and "wake_start_sec" in row
        and "wake_end_sec" in row
        and row.get("wake_start_sec") != ""
        and row.get("wake_end_sec") != ""
    ):
        window_start = choose_wake_window_start(
            waveform.numel(),
            clip_samples,
            sample_rate,
            float(row["wake_start_sec"]),
            float(row["wake_end_sec"]),
            train=train,
            rng=rng,
        )
        waveform = waveform[window_start : window_start + clip_samples]
    return pad_or_trim(waveform, clip_samples), window_start


class WakewordDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        audio_config: dict,
        feature_config: dict,
        augmentation_config: dict | None = None,
        train: bool = False,
        return_waveform: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.rows = load_manifest(self.manifest_path)
        self.train = train
        self.return_waveform = return_waveform
        seed = sum(ord(char) for char in str(self.manifest_path)) + (1 if train else 0)
        self.rng = random.Random(seed)
        self.sample_rate = int(audio_config.get("sample_rate", 16000))
        self.clip_samples = int(
            self.sample_rate * int(audio_config.get("clip_duration_ms", 1500)) / 1000
        )
        self.extractor = LogMelExtractor(
            sample_rate=self.sample_rate,
            n_mels=int(feature_config.get("n_mels", 40)),
            window_ms=int(feature_config.get("window_ms", 30)),
            hop_ms=int(feature_config.get("hop_ms", 20)),
            f_min=float(feature_config.get("f_min", 20)),
            f_max=float(feature_config.get("f_max", 7600)),
            normalize=bool(feature_config.get("normalize", True)),
        )
        self.waveform_augment = None
        self.specaugment = None
        if train and augmentation_config and augmentation_config.get("enabled", False):
            self.waveform_augment = ComposeAugment(
                [
                    RandomGain(
                        augmentation_config.get("gain_db_min", -12),
                        augmentation_config.get("gain_db_max", 6),
                    ),
                    RandomTimeShift(augmentation_config.get("time_shift_ms", 300), self.sample_rate),
                    AddNoise(
                        augmentation_config.get("noise_dir", ""),
                        self.sample_rate,
                        self.clip_samples,
                        prob=augmentation_config.get("noise_prob", 0.5),
                        snr_db_min=augmentation_config.get("noise_snr_db_min", 0),
                        snr_db_max=augmentation_config.get("noise_snr_db_max", 20),
                    ),
                ]
            )
            self.specaugment = SpecAugment(
                augmentation_config.get("freq_mask_param", 6),
                augmentation_config.get("time_mask_param", 8),
                augmentation_config.get("specaugment_prob", 0.3),
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        audio_path = Path(row["path"])
        if not audio_path.is_absolute():
            audio_path = (self.manifest_path.parent.parent.parent / audio_path).resolve()
            if not audio_path.exists():
                audio_path = Path(row["path"])
        waveform = load_audio(audio_path, sample_rate=self.sample_rate)
        waveform, window_start = crop_waveform_for_manifest_row(
            waveform,
            row,
            self.clip_samples,
            self.sample_rate,
            train=self.train,
            rng=self.rng,
        )
        if self.waveform_augment is not None:
            waveform = self.waveform_augment(waveform)
        if self.return_waveform:
            label = torch.tensor(row["label_id"], dtype=torch.long)
            metadata = {key: row[key] for key in MANIFEST_COLUMNS if key in row}
            for key in OPTIONAL_MANIFEST_COLUMNS:
                if key in row:
                    metadata[key] = row[key]
            metadata["window_start_sec"] = window_start / self.sample_rate
            return waveform, label, metadata
        features = self.extractor(waveform).squeeze(0)
        if self.specaugment is not None:
            features = self.specaugment(features)
        label = torch.tensor(row["label_id"], dtype=torch.long)
        metadata = {key: row[key] for key in MANIFEST_COLUMNS if key in row}
        for key in OPTIONAL_MANIFEST_COLUMNS:
            if key in row:
                metadata[key] = row[key]
        metadata["window_start_sec"] = window_start / self.sample_rate
        return features, label, metadata


def _collate(batch):
    features, labels, metadata = zip(*batch)
    return torch.stack(list(features)), torch.stack(list(labels)), list(metadata)


def create_dataloader(
    dataset: WakewordDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    weighted_sampler: bool = False,
) -> DataLoader:
    sampler = None
    if weighted_sampler and len(dataset) > 0:
        counts = {label_id: 0 for label_id in LABEL_TO_ID.values()}
        for row in dataset.rows:
            counts[row["label_id"]] += 1
        weights = [1.0 / max(counts[row["label_id"]], 1) for row in dataset.rows]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=_collate,
    )
