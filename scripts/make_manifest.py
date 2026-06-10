from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wakeword.audio import get_duration_sec
from wakeword.dataset import MANIFEST_COLUMNS


def infer_speaker_id(path: Path) -> str:
    stem = path.stem
    user_match = re.search(r"userId[_-](\d+)", stem)
    if user_match:
        return f"userId_{user_match.group(1)}"
    libri_match = re.match(r"librispeech[_-](\d+)", stem)
    if libri_match:
        return f"librispeech_{libri_match.group(1)}"
    return stem.split("_")[0] if "_" in stem else ""


def _metadata_by_path(directory: Path) -> dict[str, dict]:
    metadata = {}
    for name in ("metadata.csv", "metadata.jsonl"):
        path = directory / name
        if not path.exists():
            continue
        if path.suffix == ".csv":
            with path.open("r", newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row.get("path"):
                        metadata[str((directory / row["path"]).resolve())] = row
        else:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    if row.get("path"):
                        metadata[str((directory / row["path"]).resolve())] = row
    return metadata


def _rows_for_dir(directory: str | Path | None, label: str) -> list[dict]:
    if not directory:
        return []
    directory = Path(directory)
    if not directory.exists():
        return []
    metadata = _metadata_by_path(directory)
    rows = []
    for path in sorted(directory.rglob("*.wav")):
        meta = metadata.get(str(path.resolve()), {})
        rows.append(
            {
                "path": str(path),
                "label": label,
                "speaker_id": str(meta.get("speaker_id") or infer_speaker_id(path)),
                "environment": str(meta.get("environment") or ""),
                "device": str(meta.get("device") or ""),
                "split": "",
                "duration_sec": f"{get_duration_sec(path):.6f}",
            }
        )
    return rows


def make_manifest(
    positive_dir: str | Path,
    negative_dir: str | Path,
    noise_dir: str | Path,
    hard_negative_dir: str | Path,
    out: str | Path,
) -> None:
    rows = []
    rows += _rows_for_dir(positive_dir, "wake")
    rows += _rows_for_dir(negative_dir, "unknown")
    rows += _rows_for_dir(noise_dir, "silence")
    rows += _rows_for_dir(hard_negative_dir, "unknown")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--positive_dir", default="data/raw/positive")
    parser.add_argument("--negative_dir", default="data/raw/negative")
    parser.add_argument("--noise_dir", default="data/raw/noise")
    parser.add_argument("--hard_negative_dir", default="data/raw/hard_negative")
    parser.add_argument("--out", default="data/manifests/all.csv")
    args = parser.parse_args()
    make_manifest(
        args.positive_dir,
        args.negative_dir,
        args.noise_dir,
        args.hard_negative_dir,
        args.out,
    )


if __name__ == "__main__":
    main()
