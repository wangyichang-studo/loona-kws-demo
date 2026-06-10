from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.make_manifest import infer_speaker_id
from wakeword.audio import get_duration_sec, load_audio
from wakeword.dataset import MANIFEST_COLUMNS, OPTIONAL_MANIFEST_COLUMNS
from wakeword.localization import find_best_alignment, normalized_reference_name
from wakeword.utils import save_json


LOCALIZED_COLUMNS = MANIFEST_COLUMNS + [
    "wake_start_sec",
    "wake_end_sec",
    "alignment_score",
    "source_path",
]


def _reference_index(reference_dir: str | Path) -> dict[str, Path]:
    reference_dir = Path(reference_dir)
    return {
        normalized_reference_name(path): path
        for path in sorted(reference_dir.rglob("*.wav"))
        if not path.name.startswith("._")
    }


def make_localized_manifest(
    raw_dir: str | Path,
    reference_dir: str | Path,
    out: str | Path,
    sample_rate: int = 16000,
    search_sample_rate: int = 2000,
    min_alignment_score: float = 0.0,
    progress_every: int = 500,
) -> dict:
    raw_dir = Path(raw_dir)
    references = _reference_index(reference_dir)
    raw_paths = [
        path
        for path in sorted(raw_dir.rglob("*.wav"))
        if "__MACOSX" not in path.parts and not path.name.startswith("._")
    ]
    rows: list[dict] = []
    skipped_unmatched = 0
    skipped_low_score = 0
    for index, raw_path in enumerate(raw_paths, 1):
        reference_path = references.get(normalized_reference_name(raw_path))
        if reference_path is None:
            skipped_unmatched += 1
            continue
        raw_waveform = load_audio(raw_path, sample_rate=sample_rate)
        reference_waveform = load_audio(reference_path, sample_rate=sample_rate)
        alignment = find_best_alignment(
            raw_waveform,
            reference_waveform,
            sample_rate=sample_rate,
            search_sample_rate=search_sample_rate,
        )
        if alignment.score < min_alignment_score:
            skipped_low_score += 1
            continue
        rows.append(
            {
                "path": str(raw_path),
                "label": "wake",
                "speaker_id": infer_speaker_id(raw_path),
                "environment": "",
                "device": "",
                "split": "",
                "duration_sec": f"{get_duration_sec(raw_path):.6f}",
                "wake_start_sec": f"{alignment.start_sec:.6f}",
                "wake_end_sec": f"{alignment.end_sec:.6f}",
                "alignment_score": f"{alignment.score:.6f}",
                "source_path": str(reference_path),
            }
        )
        if progress_every and index % progress_every == 0:
            print(f"localized {len(rows)} / {index} raw files")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOCALIZED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "raw_dir": str(raw_dir),
        "reference_dir": str(reference_dir),
        "out": str(out),
        "raw_files": len(raw_paths),
        "references": len(references),
        "matched": len(rows),
        "skipped_unmatched": skipped_unmatched,
        "skipped_low_score": skipped_low_score,
        "sample_rate": sample_rate,
        "search_sample_rate": search_sample_rate,
        "min_alignment_score": min_alignment_score,
    }
    print(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--reference_dir", required=True)
    parser.add_argument("--out", default="data/manifests/loona_long_localized_positive.csv")
    parser.add_argument("--summary_out", default="reports/loona_long_localization_summary.json")
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--search_sample_rate", type=int, default=2000)
    parser.add_argument("--min_alignment_score", type=float, default=0.0)
    parser.add_argument("--progress_every", type=int, default=500)
    args = parser.parse_args()
    summary = make_localized_manifest(
        args.raw_dir,
        args.reference_dir,
        args.out,
        sample_rate=args.sample_rate,
        search_sample_rate=args.search_sample_rate,
        min_alignment_score=args.min_alignment_score,
        progress_every=args.progress_every,
    )
    save_json(args.summary_out, summary)


if __name__ == "__main__":
    main()
