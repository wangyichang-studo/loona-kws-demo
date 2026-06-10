from __future__ import annotations

from collections import deque

import torch

from wakeword.audio import pad_or_trim
from wakeword.dataset import LABEL_TO_ID
from wakeword.features import LogMelExtractor
from wakeword.postprocess import WakewordPostProcessor


def _waveform_rms(waveform: torch.Tensor) -> float:
    waveform = waveform.detach().to(torch.float32).view(-1)
    if waveform.numel() == 0:
        return 0.0
    return float(torch.sqrt(torch.mean(waveform * waveform)).cpu())


def _apply_target_rms_gain(
    waveform: torch.Tensor,
    *,
    target_rms: float,
    max_gain: float,
) -> tuple[torch.Tensor, float, float]:
    input_rms = _waveform_rms(waveform)
    gain = 1.0
    if target_rms > 0.0 and 0.0 < input_rms < target_rms:
        gain = min(max_gain, target_rms / input_rms)
        waveform = torch.clamp(waveform * gain, -1.0, 1.0)
    return waveform, gain, input_rms


class StreamingWakewordDetector:
    def __init__(
        self,
        model: torch.nn.Module,
        extractor: LogMelExtractor,
        processor: WakewordPostProcessor,
        sample_rate: int,
        clip_samples: int,
        device: torch.device,
        min_rms: float = 0.0,
        wake_logit_bias: float = 0.0,
        input_target_rms: float = 0.0,
        input_max_gain: float = 1.0,
        short_branch_enabled: bool = False,
        short_window_ms: int = 720,
        short_target_rms: float = 0.0,
        short_max_gain: float = 1.0,
        short_frame_ms: int = 40,
        short_min_base_score: float = 0.0,
        short_max_boost: float = 0.0,
    ) -> None:
        self.model = model
        self.extractor = extractor
        self.processor = processor
        self.sample_rate = sample_rate
        self.clip_samples = clip_samples
        self.device = device
        self.min_rms = float(min_rms)
        self.wake_logit_bias = float(wake_logit_bias)
        self.input_target_rms = max(0.0, float(input_target_rms))
        self.input_max_gain = max(1.0, float(input_max_gain))
        self.short_branch_enabled = bool(short_branch_enabled)
        self.short_window_ms = max(80, int(short_window_ms))
        self.short_target_rms = max(0.0, float(short_target_rms))
        self.short_max_gain = max(1.0, float(short_max_gain))
        self.short_frame_ms = max(10, int(short_frame_ms))
        self.short_min_base_score = max(0.0, float(short_min_base_score))
        self.short_max_boost = max(0.0, float(short_max_boost))
        self.buffer: deque[float] = deque(maxlen=clip_samples)

    def _score_waveform(self, waveform: torch.Tensor) -> float:
        with torch.no_grad():
            features = self.extractor(waveform).to(self.device)
            logits = self.model(features)
            if self.wake_logit_bias:
                logits = logits.clone()
                logits[:, LABEL_TO_ID["wake"]] += self.wake_logit_bias
            return float(torch.softmax(logits, dim=1)[0, LABEL_TO_ID["wake"]].cpu())

    def _active_short_waveform(self, waveform: torch.Tensor) -> tuple[torch.Tensor, dict]:
        source = waveform.detach().to(torch.float32).view(-1).cpu()
        short_samples = min(self.clip_samples, int(self.sample_rate * self.short_window_ms / 1000))
        frame_samples = min(short_samples, max(1, int(self.sample_rate * self.short_frame_ms / 1000)))
        hop_samples = max(1, frame_samples // 2)
        if source.numel() <= frame_samples:
            peak_center = source.numel() // 2
        else:
            frames = source.unfold(0, frame_samples, hop_samples)
            frame_rms = torch.sqrt(torch.mean(frames * frames, dim=1))
            peak_index = int(torch.argmax(frame_rms).item())
            peak_center = peak_index * hop_samples + frame_samples // 2
        max_start = max(0, self.clip_samples - short_samples)
        crop_start = max(0, min(max_start, peak_center - short_samples // 2))
        crop = source[crop_start : crop_start + short_samples]
        crop = pad_or_trim(crop, short_samples)
        crop, short_gain, short_rms = _apply_target_rms_gain(
            crop,
            target_rms=self.short_target_rms,
            max_gain=self.short_max_gain,
        )
        centered = torch.zeros(self.clip_samples, dtype=torch.float32)
        peak_offset = int(max(0, min(crop.numel() - 1, peak_center - crop_start)))
        output_start = self.clip_samples // 2 - peak_offset
        output_start = max(0, min(max(0, self.clip_samples - crop.numel()), output_start))
        output_end = min(self.clip_samples, output_start + crop.numel())
        centered[output_start:output_end] = crop[: output_end - output_start]
        centered = centered.to(self.device)
        state = {
            "short_input_rms": short_rms,
            "short_input_gain": short_gain,
            "short_crop_start_sample": int(crop_start),
            "short_crop_output_start_sample": int(output_start),
            "short_window_ms": self.short_window_ms,
        }
        return centered, state

    def push(self, chunk: torch.Tensor, timestamp_ms: int) -> tuple[bool, float, dict]:
        self.buffer.extend(chunk.detach().cpu().to(torch.float32).view(-1).tolist())
        raw_waveform = torch.tensor(list(self.buffer), dtype=torch.float32)
        raw_waveform = pad_or_trim(raw_waveform, self.clip_samples)
        waveform = raw_waveform.to(self.device)
        input_rms = _waveform_rms(waveform)
        if self.min_rms > 0.0 and input_rms < self.min_rms:
            trigger, score, state = self.processor.update(0.0, timestamp_ms)
            state = {
                **state,
                "input_rms": input_rms,
                "input_gain": 0.0,
                "base_score": 0.0,
                "short_score": 0.0,
                "final_score": 0.0,
                "smoothed_score": score,
                "short_branch_enabled": self.short_branch_enabled,
                "short_min_base_score": self.short_min_base_score,
                "short_max_boost": self.short_max_boost,
                "short_score_used": False,
            }
            return trigger, score, state

        waveform, input_gain, input_rms = _apply_target_rms_gain(
            waveform,
            target_rms=self.input_target_rms,
            max_gain=self.input_max_gain,
        )
        base_score = self._score_waveform(waveform)
        short_score = 0.0
        short_state: dict = {
            "short_input_rms": 0.0,
            "short_input_gain": 0.0,
            "short_crop_start_sample": None,
            "short_window_ms": self.short_window_ms,
        }
        if self.short_branch_enabled:
            short_waveform, short_state = self._active_short_waveform(raw_waveform)
            short_score = self._score_waveform(short_waveform)
        short_score_used = self.short_branch_enabled and base_score >= self.short_min_base_score
        gated_short_score = short_score if short_score_used else 0.0
        if short_score_used and self.short_max_boost > 0.0:
            gated_short_score = min(gated_short_score, base_score + self.short_max_boost)
        final_score = max(base_score, gated_short_score)
        trigger, smoothed, state = self.processor.update(final_score, timestamp_ms)
        state = {
            **state,
            "input_rms": input_rms,
            "input_gain": input_gain,
            "base_score": base_score,
            "short_score": short_score,
            "final_score": final_score,
            "smoothed_score": smoothed,
            "short_branch_enabled": self.short_branch_enabled,
            "short_min_base_score": self.short_min_base_score,
            "short_max_boost": self.short_max_boost,
            "gated_short_score": gated_short_score,
            "short_score_used": short_score_used,
            **short_state,
        }
        return trigger, smoothed, state
