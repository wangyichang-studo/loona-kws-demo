from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def normalize_audio(waveform: torch.Tensor) -> torch.Tensor:
    """Peak-normalize a waveform into [-1, 1], preserving silence."""
    waveform = waveform.to(torch.float32)
    peak = waveform.abs().max()
    if float(peak) == 0.0:
        return waveform
    return torch.clamp(waveform / peak, -1.0, 1.0)


def resample_if_needed(
    waveform: torch.Tensor, orig_sample_rate: int, target_sample_rate: int
) -> torch.Tensor:
    if orig_sample_rate == target_sample_rate:
        return waveform.to(torch.float32)
    if waveform.ndim != 1:
        raise ValueError("resample_if_needed expects a mono 1-D waveform")
    target_len = round(waveform.numel() * target_sample_rate / orig_sample_rate)
    if target_len <= 0:
        return torch.empty(0, dtype=torch.float32)
    resampled = F.interpolate(
        waveform.view(1, 1, -1),
        size=target_len,
        mode="linear",
        align_corners=False,
    )
    return resampled.view(-1).to(torch.float32)


def pad_or_trim(waveform: torch.Tensor, target_num_samples: int) -> torch.Tensor:
    waveform = waveform.to(torch.float32).view(-1)
    if waveform.numel() == target_num_samples:
        return waveform
    if waveform.numel() > target_num_samples:
        return waveform[:target_num_samples]
    padding = target_num_samples - waveform.numel()
    return F.pad(waveform, (0, padding))


def _decode_pcm(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sample_width == 3:
        data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            data[:, 0].astype(np.int32)
            | (data[:, 1].astype(np.int32) << 8)
            | (data[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed | ~0xFFFFFF, signed)
        return signed.astype(np.float32) / 8388608.0
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")


def load_audio(path: str | Path, sample_rate: int = 16000) -> torch.Tensor:
    """Load a WAV file as mono float32 audio at the target sample rate."""
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            source_rate = handle.getframerate()
            sample_width = handle.getsampwidth()
            frames = handle.readframes(handle.getnframes())
    except wave.Error as exc:
        raise ValueError(f"Failed to read WAV file {path}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Failed to open audio file {path}: {exc}") from exc

    samples = _decode_pcm(frames, sample_width)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    waveform = torch.from_numpy(samples.copy()).to(torch.float32)
    waveform = normalize_audio(waveform)
    waveform = resample_if_needed(waveform, source_rate, sample_rate)
    return torch.clamp(waveform, -1.0, 1.0)


def save_audio(path: str | Path, waveform: torch.Tensor, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    waveform = torch.clamp(waveform.detach().cpu().to(torch.float32).view(-1), -1.0, 1.0)
    pcm = (waveform.numpy() * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def get_duration_sec(path: str | Path) -> float:
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getnframes() / float(handle.getframerate())
    except wave.Error as exc:
        raise ValueError(f"Failed to inspect WAV file {path}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Failed to open audio file {path}: {exc}") from exc
