from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from wakeword.audio import save_audio


def _tone(sample_rate: int, duration_sec: float, freqs: list[float]) -> torch.Tensor:
    t = torch.arange(int(sample_rate * duration_sec), dtype=torch.float32) / sample_rate
    waveform = torch.zeros_like(t)
    for freq in freqs:
        waveform += torch.sin(2 * math.pi * freq * t)
    waveform = waveform / max(len(freqs), 1)
    return waveform * 0.5


def create_toy_dataset(root: str | Path = "data/raw", sample_rate: int = 16000) -> None:
    root = Path(root)
    specs = {
        "positive": ([520, 880], 6),
        "negative": ([220, 330], 6),
        "noise": ([60], 4),
        "hard_negative": ([500, 700], 3),
    }
    for folder, (freqs, count) in specs.items():
        out_dir = root / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            duration = 1.5 if folder != "noise" else 4.0
            waveform = _tone(sample_rate, duration, [freq + index * 7 for freq in freqs])
            if folder == "noise":
                waveform = waveform + 0.02 * torch.randn_like(waveform)
            save_audio(out_dir / f"{folder}_{index:03d}.wav", waveform, sample_rate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--sample_rate", type=int, default=16000)
    args = parser.parse_args()
    create_toy_dataset(args.root, args.sample_rate)
    print(f"toy dataset written under {args.root}")


if __name__ == "__main__":
    main()
