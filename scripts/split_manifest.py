from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wakeword.dataset import MANIFEST_COLUMNS


def _read(path: str | Path) -> tuple[list[dict], list[str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def _write(path: str | Path, rows: list[dict], fieldnames: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _group_rows(rows: list[dict]) -> list[list[dict]]:
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        speaker = row.get("speaker_id") or f"file-{index}"
        groups[speaker].append(row)
    return list(groups.values())


def _allocate_groups(
    groups: list[list[dict]],
    train_ratio: float,
    val_ratio: float,
    rng: random.Random,
) -> tuple[list[dict], list[dict], list[dict]]:
    groups = list(groups)
    rng.shuffle(groups)
    total = sum(len(group) for group in groups)
    test_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
    val_target = int(total * val_ratio)
    test_target = int(total * test_ratio)
    val_groups: list[list[dict]] = []
    test_groups: list[list[dict]] = []
    train_groups: list[list[dict]] = []

    for group in groups:
        val_size = sum(len(item) for item in val_groups)
        test_size = sum(len(item) for item in test_groups)
        if val_ratio > 0 and (val_size < val_target or not val_groups):
            val_groups.append(group)
        elif test_ratio > 0 and (test_size < test_target or not test_groups):
            test_groups.append(group)
        else:
            train_groups.append(group)
    return (
        [row for group in train_groups for row in group],
        [row for group in val_groups for row in group],
        [row for group in test_groups for row in group],
    )


def split_manifest(
    manifest: str | Path,
    train_out: str | Path,
    val_out: str | Path,
    test_positive_out: str | Path,
    long_negative_out: str | Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    rows, input_fieldnames = _read(manifest)
    extra_columns = [name for name in input_fieldnames if name not in MANIFEST_COLUMNS]
    fieldnames = MANIFEST_COLUMNS + extra_columns
    rng = random.Random(seed)
    wake = [row for row in rows if row["label"] == "wake"]
    non_wake = [row for row in rows if row["label"] != "wake"]
    wake_train, wake_val, test_positive = _allocate_groups(
        _group_rows(wake), train_ratio, val_ratio, rng
    )
    negative_train, negative_val, long_negative = _allocate_groups(
        _group_rows(non_wake), train_ratio, val_ratio, rng
    )
    train_rows = wake_train + negative_train
    val_rows = wake_val + negative_val
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_positive)
    rng.shuffle(long_negative)
    for split, split_rows in [
        ("train", train_rows),
        ("val", val_rows),
        ("test_positive", test_positive),
        ("long_negative", long_negative),
    ]:
        for row in split_rows:
            row["split"] = split
    _write(train_out, train_rows, fieldnames)
    _write(val_out, val_rows, fieldnames)
    _write(test_positive_out, test_positive, fieldnames)
    _write(long_negative_out, long_negative, fieldnames)
    print(
        f"train={len(train_rows)} val={len(val_rows)} "
        f"test_positive={len(test_positive)} long_negative={len(long_negative)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/all.csv")
    parser.add_argument("--train_out", default="data/manifests/train.csv")
    parser.add_argument("--val_out", default="data/manifests/val.csv")
    parser.add_argument("--test_positive_out", default="data/manifests/test_positive.csv")
    parser.add_argument("--long_negative_out", default="data/manifests/long_negative.csv")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split_manifest(
        args.manifest,
        args.train_out,
        args.val_out,
        args.test_positive_out,
        args.long_negative_out,
        args.train_ratio,
        args.val_ratio,
        args.seed,
    )


if __name__ == "__main__":
    main()
