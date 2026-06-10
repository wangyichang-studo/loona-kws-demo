from __future__ import annotations

import torch
from torch import nn


def _hz_to_mel(freq: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + freq / 700.0)


def _mel_to_hz(mels: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


def _mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
) -> torch.Tensor:
    freqs = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    mel_min = _hz_to_mel(torch.tensor(float(f_min)))
    mel_max = _hz_to_mel(torch.tensor(float(f_max)))
    mel_points = torch.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    filters = []
    for index in range(n_mels):
        left, center, right = hz_points[index : index + 3]
        down = (freqs - left) / torch.clamp(center - left, min=1e-6)
        up = (right - freqs) / torch.clamp(right - center, min=1e-6)
        filters.append(torch.clamp(torch.minimum(down, up), min=0.0))
    filterbank = torch.stack(filters)
    norms = filterbank.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return filterbank / norms


class LogMelExtractor(nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 40,
        window_ms: int = 30,
        hop_ms: int = 20,
        f_min: float = 20,
        f_max: float = 7600,
        normalize: bool = True,
        mean: float | None = None,
        std: float | None = None,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = int(sample_rate * window_ms / 1000)
        self.hop_length = int(sample_rate * hop_ms / 1000)
        self.normalize = normalize
        self.mean = mean
        self.std = std
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        self.register_buffer(
            "mel_filters",
            _mel_filterbank(sample_rate, self.n_fft, n_mels, f_min, f_max),
            persistent=False,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError("LogMelExtractor expects [samples] or [batch, samples]")
        waveform = waveform.to(torch.float32)
        window = self.window.to(waveform.device)
        mel_filters = self.mel_filters.to(waveform.device)
        spec = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=window,
            center=True,
            return_complex=True,
        )
        power = spec.abs().pow(2)
        mel = torch.matmul(mel_filters, power)
        log_mel = torch.log(torch.clamp(mel, min=1e-10))
        if self.normalize:
            if self.mean is not None and self.std is not None:
                log_mel = (log_mel - self.mean) / max(float(self.std), 1e-8)
            else:
                mean = log_mel.mean(dim=(1, 2), keepdim=True)
                std = log_mel.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                log_mel = (log_mel - mean) / std
        return log_mel.unsqueeze(1)
