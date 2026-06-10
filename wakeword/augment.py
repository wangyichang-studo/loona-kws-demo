from __future__ import annotations

import math
import random
from pathlib import Path

import torch

from wakeword.audio import load_audio, pad_or_trim


class RandomGain:
    def __init__(self, gain_db_min: float = -12, gain_db_max: float = 6) -> None:
        self.gain_db_min = gain_db_min
        self.gain_db_max = gain_db_max

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        gain_db = random.uniform(self.gain_db_min, self.gain_db_max)
        gain = 10 ** (gain_db / 20)
        return torch.clamp(waveform * gain, -1.0, 1.0)


class RandomTimeShift:
    def __init__(self, shift_ms: int, sample_rate: int) -> None:
        self.max_shift = int(sample_rate * shift_ms / 1000)

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if self.max_shift <= 0:
            return waveform
        shift = random.randint(-self.max_shift, self.max_shift)
        if shift == 0:
            return waveform
        shifted = torch.zeros_like(waveform)
        if shift > 0:
            shifted[shift:] = waveform[:-shift]
        else:
            shifted[:shift] = waveform[-shift:]
        return shifted


class AddNoise:
    def __init__(
        self,
        noise_dir: str | Path,
        sample_rate: int,
        target_num_samples: int,
        prob: float = 0.5,
        snr_db_min: float = 0,
        snr_db_max: float = 20,
    ) -> None:
        self.noise_paths = sorted(Path(noise_dir).glob("*.wav")) if noise_dir else []
        self.sample_rate = sample_rate
        self.target_num_samples = target_num_samples
        self.prob = prob
        self.snr_db_min = snr_db_min
        self.snr_db_max = snr_db_max

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.noise_paths or random.random() > self.prob:
            return waveform
        noise = load_audio(random.choice(self.noise_paths), sample_rate=self.sample_rate)
        if noise.numel() > self.target_num_samples:
            start = random.randint(0, noise.numel() - self.target_num_samples)
            noise = noise[start : start + self.target_num_samples]
        else:
            noise = pad_or_trim(noise, self.target_num_samples)
        signal_power = waveform.pow(2).mean().clamp_min(1e-8)
        noise_power = noise.pow(2).mean().clamp_min(1e-8)
        snr_db = random.uniform(self.snr_db_min, self.snr_db_max)
        scale = torch.sqrt(signal_power / (noise_power * (10 ** (snr_db / 10))))
        return torch.clamp(waveform + noise * scale, -1.0, 1.0)


class SpecAugment:
    def __init__(self, freq_mask_param: int = 6, time_mask_param: int = 8, prob: float = 0.3) -> None:
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.prob = prob

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        if random.random() > self.prob:
            return features
        features = features.clone()
        _, n_mels, frames = features.shape[-3:]
        if self.freq_mask_param > 0:
            width = random.randint(0, min(self.freq_mask_param, n_mels))
            start = random.randint(0, max(0, n_mels - width))
            features[..., start : start + width, :] = 0
        if self.time_mask_param > 0:
            width = random.randint(0, min(self.time_mask_param, frames))
            start = random.randint(0, max(0, frames - width))
            features[..., :, start : start + width] = 0
        return features


class ComposeAugment:
    def __init__(self, transforms: list) -> None:
        self.transforms = transforms

    def __call__(self, value: torch.Tensor) -> torch.Tensor:
        for transform in self.transforms:
            value = transform(value)
        return value


def build_waveform_augment(config: dict, sample_rate: int, target_num_samples: int):
    if not config.get("enabled", False):
        return None
    transforms = [
        RandomGain(config.get("gain_db_min", -12), config.get("gain_db_max", 6)),
        RandomTimeShift(config.get("time_shift_ms", 300), sample_rate),
        AddNoise(
            config.get("noise_dir", ""),
            sample_rate=sample_rate,
            target_num_samples=target_num_samples,
            prob=config.get("noise_prob", 0.5),
            snr_db_min=config.get("noise_snr_db_min", 0),
            snr_db_max=config.get("noise_snr_db_max", 20),
        ),
    ]
    return ComposeAugment(transforms)


def db_to_amplitude(db: float) -> float:
    return math.pow(10.0, db / 20.0)
