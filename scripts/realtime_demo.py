from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from wakeword.audio import save_audio
from wakeword.postprocess import WakewordPostProcessor
from wakeword.stream import StreamingWakewordDetector
from wakeword.utils import build_extractor, build_model, load_checkpoint, load_config, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--mode", choices=["sensitive", "balanced", "robust"], default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save_triggers", action="store_true")
    parser.add_argument("--trigger_dir", default="data/raw/hard_negative")
    args = parser.parse_args()

    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit("sounddevice is required for realtime demo: pip install sounddevice") from exc

    config = load_config(args.config)
    device = resolve_device(config.get("training", {}).get("device", "auto"))
    model = build_model(config).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()
    sample_rate = int(config["audio"].get("sample_rate", 16000))
    clip_samples = int(sample_rate * int(config["audio"].get("clip_duration_ms", 1500)) / 1000)
    threshold = args.threshold if args.threshold is not None else float(config["postprocess"]["threshold"])
    processor = WakewordPostProcessor(
        threshold=threshold,
        smoothing_window=int(config["postprocess"].get("smoothing_window", 5)),
        min_consecutive_hits=int(config["postprocess"].get("min_consecutive_hits", 3)),
        cooldown_ms=int(config["postprocess"].get("cooldown_ms", 2000)),
    )
    extractor = build_extractor(config).to(device)
    detector = StreamingWakewordDetector(model, extractor, processor, sample_rate, clip_samples, device)
    block_ms = int(config["postprocess"].get("score_step_ms", 80))
    block_samples = int(sample_rate * block_ms / 1000)
    trigger_dir = Path(args.trigger_dir)
    trigger_dir.mkdir(parents=True, exist_ok=True)
    print("Realtime wakeword demo started. Press Ctrl+C to stop.")

    started = time.time()
    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            blocksize=block_samples,
            dtype="float32",
            device=args.device,
        ) as stream:
            while True:
                data, overflowed = stream.read(block_samples)
                if overflowed:
                    print("audio overflow")
                chunk = torch.from_numpy(data[:, 0].copy())
                timestamp_ms = int((time.time() - started) * 1000)
                trigger, score, state = detector.push(chunk, timestamp_ms)
                print(f"score={score:.3f} trigger={trigger} cooldown={state['in_cooldown']}")
                if trigger:
                    print(f"WAKE {time.strftime('%H:%M:%S')} score={score:.3f}")
                    if args.save_triggers:
                        save_audio(trigger_dir / f"trigger_{timestamp_ms}.wav", chunk, sample_rate)
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
