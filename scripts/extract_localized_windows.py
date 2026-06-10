from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wakeword.audio import load_audio, pad_or_trim, save_audio
from wakeword.dataset import MANIFEST_COLUMNS, load_manifest
from wakeword.utils import save_json


WINDOW_COLUMNS = MANIFEST_COLUMNS + [
    "source_path",
    "source_wake_start_sec",
    "source_wake_end_sec",
    "window_start_sec",
    "alignment_score",
]


def localized_window_starts(
    total_samples: int,
    clip_samples: int,
    sample_rate: int,
    wake_start_sec: float,
    wake_end_sec: float,
    windows_per_sample: int,
) -> list[int]:
    if total_samples <= clip_samples:
        return [0]
    wake_start = max(0, int(round(wake_start_sec * sample_rate)))
    wake_end = min(total_samples, int(round(wake_end_sec * sample_rate)))
    min_start = max(0, wake_end - clip_samples)
    max_start = min(wake_start, total_samples - clip_samples)
    if min_start > max_start:
        center = max(0, min((wake_start + wake_end) // 2 - clip_samples // 2, total_samples - clip_samples))
        return [center]
    count = max(1, windows_per_sample)
    if count == 1 or min_start == max_start:
        return [(min_start + max_start) // 2]
    starts = []
    for index in range(count):
        value = round(min_start + (max_start - min_start) * index / (count - 1))
        if value not in starts:
            starts.append(int(value))
    return starts


def extract_localized_windows(
    localized_manifest: str | Path,
    out_dir: str | Path,
    out_manifest: str | Path,
    windows_per_sample: int = 3,
    sample_rate: int = 16000,
    clip_duration_ms: int = 1500,
    progress_every: int = 1000,
) -> dict:
    rows = [row for row in load_manifest(localized_manifest) if row["label"] == "wake"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_rows: list[dict] = []
    clip_samples = int(sample_rate * clip_duration_ms / 1000)
    for row_index, row in enumerate(rows, 1):
        waveform = load_audio(row["path"], sample_rate=sample_rate)
        starts = localized_window_starts(
            waveform.numel(),
            clip_samples,
            sample_rate,
            float(row["wake_start_sec"]),
            float(row["wake_end_sec"]),
            windows_per_sample,
        )
        source_stem = Path(row["path"]).stem
        for window_index, start in enumerate(starts):
            window = pad_or_trim(waveform[start : start + clip_samples], clip_samples)
            out_path = out_dir / f"{source_stem}_window{window_index:02d}.wav"
            save_audio(out_path, window, sample_rate)
            out_rows.append(
                {
                    "path": str(out_path),
                    "label": "wake",
                    "speaker_id": row.get("speaker_id", ""),
                    "environment": row.get("environment", ""),
                    "device": row.get("device", ""),
                    "split": "",
                    "duration_sec": f"{clip_samples / sample_rate:.6f}",
                    "source_path": row["path"],
                    "source_wake_start_sec": f"{float(row['wake_start_sec']):.6f}",
                    "source_wake_end_sec": f"{float(row['wake_end_sec']):.6f}",
                    "window_start_sec": f"{start / sample_rate:.6f}",
                    "alignment_score": f"{float(row.get('alignment_score', 0.0) or 0.0):.6f}",
                }
            )
        if progress_every and row_index % progress_every == 0:
            print(f"extracted {len(out_rows)} windows from {row_index} rows")

    out_manifest = Path(out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=WINDOW_COLUMNS)
        writer.writeheader()
        writer.writerows(out_rows)
    summary = {
        "localized_manifest": str(localized_manifest),
        "out_dir": str(out_dir),
        "out_manifest": str(out_manifest),
        "source_rows": len(rows),
        "windows": len(out_rows),
        "windows_per_sample": windows_per_sample,
        "sample_rate": sample_rate,
        "clip_duration_ms": clip_duration_ms,
    }
    print(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--localized_manifest", default="data/manifests/loona_long_localized_positive.csv")
    parser.add_argument("--out_dir", default="data/raw/positive/loona_localized_windows")
    parser.add_argument("--out_manifest", default="data/manifests/loona_localized_windows_positive.csv")
    parser.add_argument("--summary_out", default="reports/loona_localized_windows_summary.json")
    parser.add_argument("--windows_per_sample", type=int, default=3)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--clip_duration_ms", type=int, default=1500)
    parser.add_argument("--progress_every", type=int, default=1000)
    args = parser.parse_args()
    summary = extract_localized_windows(
        args.localized_manifest,
        args.out_dir,
        args.out_manifest,
        windows_per_sample=args.windows_per_sample,
        sample_rate=args.sample_rate,
        clip_duration_ms=args.clip_duration_ms,
        progress_every=args.progress_every,
    )
    save_json(args.summary_out, summary)


if __name__ == "__main__":
    main()
