import math
import wave
from pathlib import Path

import numpy as np
import torch

from wakeword.audio import load_audio, normalize_audio, pad_or_trim


def _write_wav(path: Path, sample_rate: int, samples: np.ndarray) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        channels = 1 if pcm.ndim == 1 else pcm.shape[1]
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def test_load_audio_converts_stereo_and_resamples(tmp_path: Path):
    source_sr = 8000
    duration_sec = 0.25
    t = np.arange(int(source_sr * duration_sec), dtype=np.float32) / source_sr
    mono = 0.5 * np.sin(2 * math.pi * 440 * t)
    stereo = np.stack([mono, mono], axis=1)
    wav_path = tmp_path / "stereo.wav"
    _write_wav(wav_path, source_sr, stereo)

    waveform = load_audio(wav_path, sample_rate=16000)

    assert waveform.dtype == torch.float32
    assert waveform.ndim == 1
    assert waveform.numel() == 4000
    assert float(waveform.abs().max()) <= 1.0


def test_pad_or_trim_returns_exact_target_length():
    short = torch.ones(5)
    long = torch.arange(12, dtype=torch.float32)

    assert pad_or_trim(short, 8).shape == (8,)
    trimmed = pad_or_trim(long, 8)

    assert trimmed.tolist() == list(range(8))


def test_normalize_audio_scales_peak_without_changing_silence():
    waveform = torch.tensor([0.0, -2.0, 1.0], dtype=torch.float32)
    silence = torch.zeros(4)

    normalized = normalize_audio(waveform)

    assert torch.allclose(normalized, torch.tensor([0.0, -1.0, 0.5]))
    assert torch.equal(normalize_audio(silence), silence)
