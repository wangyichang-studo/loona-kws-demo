from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from wakeword.audio import pad_or_trim, save_audio


def _as_waveform(audio: dict) -> tuple[torch.Tensor, int]:
    if hasattr(audio, "get_all_samples"):
        samples = audio.get_all_samples()
        waveform = samples.data.to(torch.float32)
        if waveform.ndim == 2:
            waveform = waveform.mean(dim=0)
        return waveform.view(-1), int(samples.sample_rate)
    array = audio["array"]
    sample_rate = int(audio["sampling_rate"])
    waveform = torch.as_tensor(array, dtype=torch.float32)
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=1 if waveform.shape[0] > waveform.shape[1] else 0)
    return waveform.view(-1), sample_rate


def download_hf_negatives(
    dataset: str = "openslr/librispeech_asr",
    config: str = "clean",
    split: str = "train.100",
    count: int = 5000,
    out_dir: str | Path = "data/raw/negative/librispeech_5000",
    seed: int = 42,
    sample_rate: int = 16000,
    clip_duration_ms: int = 1500,
    shuffle_buffer: int = 1,
    max_attempts: int = 5,
) -> Path:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install Hugging Face datasets first: pip install 'datasets[audio]'") from exc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.csv"
    target_samples = int(sample_rate * clip_duration_ms / 1000)

    fieldnames = [
        "path",
        "item_id",
        "speaker_id",
        "chapter_id",
        "dataset",
        "split",
        "text",
        "environment",
        "device",
        "duration_sec",
    ]
    existing_paths = set()
    existing_ids = set()
    if metadata_path.exists():
        with metadata_path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("path") and (out_dir / row["path"]).exists():
                    existing_paths.add(row["path"])
                    if row.get("item_id"):
                        existing_ids.add(row["item_id"])
    written = len(existing_paths)
    mode = "a" if metadata_path.exists() and metadata_path.stat().st_size > 0 else "w"
    with metadata_path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        if mode == "w":
            writer.writeheader()
        for attempt in range(1, max_attempts + 1):
            try:
                try:
                    dataset_iter = load_dataset(dataset, config, split=split, streaming=True)
                except ValueError as exc:
                    if split == "train.clean.100" and "Bad split" in str(exc):
                        split = "train.100"
                        dataset_iter = load_dataset(dataset, config, split=split, streaming=True)
                    else:
                        raise
                effective_buffer = max(1, min(shuffle_buffer, count, 1000))
                if effective_buffer > 1:
                    dataset_iter = dataset_iter.shuffle(seed=seed + attempt - 1, buffer_size=effective_buffer)
                for item in dataset_iter:
                    speaker_id = str(item.get("speaker_id") or item.get("speaker") or "unknown")
                    chapter_id = str(item.get("chapter_id") or item.get("chapter") or "unknown")
                    audio_path = item.get("audio", {}).get("path") if isinstance(item.get("audio"), dict) else None
                    item_id = str(
                        item.get("id")
                        or item.get("file")
                        or audio_path
                        or f"{speaker_id}_{chapter_id}_{hash(item.get('text', ''))}"
                    )
                    if item_id in existing_ids:
                        continue
                    waveform, source_rate = _as_waveform(item["audio"])
                    if source_rate != sample_rate:
                        from wakeword.audio import resample_if_needed

                        waveform = resample_if_needed(waveform, source_rate, sample_rate)
                    waveform = pad_or_trim(waveform, target_samples)
                    filename = f"librispeech_{speaker_id}_{chapter_id}_{written:06d}.wav"
                    save_audio(out_dir / filename, waveform, sample_rate)
                    writer.writerow(
                        {
                            "path": filename,
                            "item_id": item_id,
                            "speaker_id": f"librispeech_{speaker_id}",
                            "chapter_id": chapter_id,
                            "dataset": dataset,
                            "split": split,
                            "text": item.get("text", ""),
                            "environment": "librispeech",
                            "device": "unknown",
                            "duration_sec": f"{target_samples / sample_rate:.6f}",
                        }
                    )
                    handle.flush()
                    existing_ids.add(item_id)
                    written += 1
                    if written % 100 == 0:
                        print(f"downloaded {written}/{count}")
                    if written >= count:
                        break
                if written >= count:
                    break
            except Exception as exc:
                if attempt >= max_attempts:
                    raise
                print(f"download attempt {attempt}/{max_attempts} failed: {exc}; retrying")

    if written < count:
        raise RuntimeError(f"Only wrote {written} negatives from {dataset}/{split}, expected {count}")
    print(f"wrote {written} negatives to {out_dir}")
    return metadata_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="openslr/librispeech_asr")
    parser.add_argument("--config", default="clean")
    parser.add_argument("--split", default="train.100")
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--out_dir", default="data/raw/negative/librispeech_5000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--clip_duration_ms", type=int, default=1500)
    parser.add_argument("--shuffle_buffer", type=int, default=1)
    parser.add_argument("--max_attempts", type=int, default=5)
    args = parser.parse_args()
    download_hf_negatives(
        dataset=args.dataset,
        config=args.config,
        split=args.split,
        count=args.count,
        out_dir=args.out_dir,
        seed=args.seed,
        sample_rate=args.sample_rate,
        clip_duration_ms=args.clip_duration_ms,
        shuffle_buffer=args.shuffle_buffer,
        max_attempts=args.max_attempts,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
