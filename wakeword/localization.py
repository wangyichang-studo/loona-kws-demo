from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Alignment:
    start_sec: float
    end_sec: float
    score: float


def normalized_reference_name(path: str | Path) -> str:
    name = Path(path).name
    return re.sub(r"^loona_\d+_", "", name)


def _resample_for_search(waveform: torch.Tensor, sample_rate: int, search_sample_rate: int) -> torch.Tensor:
    waveform = waveform.to(torch.float32).view(-1)
    if sample_rate == search_sample_rate:
        return waveform
    target_len = max(1, round(waveform.numel() * search_sample_rate / sample_rate))
    return F.interpolate(
        waveform.view(1, 1, -1),
        size=target_len,
        mode="linear",
        align_corners=False,
    ).view(-1)


def find_best_alignment(
    raw_waveform: torch.Tensor,
    reference_waveform: torch.Tensor,
    sample_rate: int,
    search_sample_rate: int = 2000,
) -> Alignment:
    raw = _resample_for_search(raw_waveform, sample_rate, search_sample_rate)
    ref = _resample_for_search(reference_waveform, sample_rate, search_sample_rate)
    raw = raw.to(torch.float32).view(-1)
    ref = ref.to(torch.float32).view(-1)
    if ref.numel() < 2:
        return Alignment(start_sec=0.0, end_sec=ref.numel() / search_sample_rate, score=0.0)
    if raw.numel() < ref.numel():
        return Alignment(start_sec=0.0, end_sec=raw.numel() / search_sample_rate, score=0.0)

    ref = ref - ref.mean()
    ref_energy = ref.square().sum().clamp_min(1e-8)
    raw_2d = raw.view(1, 1, -1)
    ones = torch.ones(1, 1, ref.numel(), dtype=raw.dtype)
    window_sum = F.conv1d(raw_2d, ones).view(-1)
    window_sum_sq = F.conv1d(raw_2d.square(), ones).view(-1)
    window_energy = (window_sum_sq - window_sum.square() / ref.numel()).clamp_min(1e-8)
    numerator = F.conv1d(raw_2d, ref.view(1, 1, -1)).view(-1)
    scores = numerator / torch.sqrt(window_energy * ref_energy)
    best_index = int(torch.argmax(scores).item())
    best_score = float(scores[best_index].clamp(-1.0, 1.0).item())
    start_sec = best_index / float(search_sample_rate)
    end_sec = start_sec + ref.numel() / float(search_sample_rate)
    return Alignment(start_sec=start_sec, end_sec=end_sec, score=best_score)
