from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


DEFAULT_TERMS = [
    "luna",
    "lunar",
    "loony",
    "loon",
    "lorna",
    "lona",
    "loona",
    "lou",
    "louis",
    "lucy",
    "lulu",
    "lumen",
    "lone",
    "loan",
    "alone",
    "lonely",
    "low",
    "look",
    "loose",
    "lose",
    "lost",
    "love",
    "long",
    "loud",
    "lovely",
]


def _matches(text: str, terms: list[str]) -> str | None:
    words = {word.strip(".,;:!?()[]{}\"'").lower() for word in text.split()}
    for term in terms:
        if term.lower() in words:
            return term.lower()
    return None


def extract_similar_negatives(
    source_dir: str | Path = "data/raw/negative/librispeech_5000",
    out_dir: str | Path = "data/raw/negative/similar_words_500",
    count: int = 500,
    terms: list[str] | None = None,
) -> Path:
    source_dir = Path(source_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    terms = terms or DEFAULT_TERMS
    metadata_in = source_dir / "metadata.csv"
    if not metadata_in.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_in}")
    metadata_out = out_dir / "metadata.csv"
    written = 0
    with metadata_in.open("r", newline="", encoding="utf-8") as source_handle, metadata_out.open(
        "w", newline="", encoding="utf-8"
    ) as out_handle:
        reader = csv.DictReader(source_handle)
        writer = csv.DictWriter(
            out_handle,
            fieldnames=[
                "path",
                "source_path",
                "speaker_id",
                "matched_term",
                "dataset",
                "split",
                "text",
                "environment",
                "device",
                "duration_sec",
            ],
        )
        writer.writeheader()
        for row in reader:
            matched = _matches(row.get("text", ""), terms)
            if not matched:
                continue
            source_path = source_dir / row["path"]
            if not source_path.exists():
                continue
            filename = f"similar_{written:06d}_{source_path.name}"
            shutil.copy2(source_path, out_dir / filename)
            writer.writerow(
                {
                    "path": filename,
                    "source_path": row["path"],
                    "speaker_id": row.get("speaker_id", ""),
                    "matched_term": matched,
                    "dataset": row.get("dataset", ""),
                    "split": row.get("split", ""),
                    "text": row.get("text", ""),
                    "environment": "similar_words",
                    "device": row.get("device", "unknown"),
                    "duration_sec": row.get("duration_sec", ""),
                }
            )
            written += 1
            if written >= count:
                break
    if written == 0:
        raise RuntimeError(f"No similar-word negatives matched terms: {', '.join(terms)}")
    print(f"wrote {written} similar negatives to {out_dir}")
    return metadata_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", default="data/raw/negative/librispeech_5000")
    parser.add_argument("--out_dir", default="data/raw/negative/similar_words_500")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--terms", nargs="*", default=DEFAULT_TERMS)
    args = parser.parse_args()
    extract_similar_negatives(args.source_dir, args.out_dir, args.count, args.terms)


if __name__ == "__main__":
    main()
