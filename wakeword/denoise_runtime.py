from __future__ import annotations

import importlib
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import torch


DEFAULT_DENOISE_PROJECT_DIR = "external/loona-speech-denoise"
DEFAULT_DENOISE_CONFIG = "config/loona_speech_model_finetune.json"
DEFAULT_DENOISE_CHECKPOINT = "outputs/continuous_speech_fidelity_20260602_1h_lr3e5/checkpoints/best.pt"


class DenoiseRuntimeError(RuntimeError):
    """Raised when the external denoise runtime cannot be loaded."""


@dataclass(frozen=True)
class _RuntimeSettings:
    project_dir: Path
    config_path: Path
    checkpoint_path: Path
    device: torch.device
    sample_rate: int
    channels: int
    reference_channel: int
    segment_seconds: float
    runtime_mode: str
    streaming: bool
    model_type: str
    stream_delay_samples: int
    peak_limit: float
    peak_limit_mode: str

    @property
    def segment_samples(self) -> int:
        return max(1, int(round(self.sample_rate * self.segment_seconds)))


def _config_get(config: Any, key: str, default: Any) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _with_target_sample_rate(config: Any, sample_rate: int) -> Any:
    sample_rate = int(sample_rate)
    if isinstance(config, dict):
        updated = dict(config)
        updated["target_sample_rate"] = sample_rate
        return updated
    if is_dataclass(config):
        try:
            return replace(config, target_sample_rate=sample_rate)
        except TypeError:
            pass
    if hasattr(config, "target_sample_rate"):
        setattr(config, "target_sample_rate", sample_rate)
    return config


def _with_checkpoint_config(config: Any, payload: Any) -> Any:
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        return config
    checkpoint_config = payload["config"]
    updates: dict[str, Any] = {}
    for key in ("target_sample_rate", "num_channels", "reference_channel", "segment_seconds", "stft", "model"):
        if key in checkpoint_config:
            updates[key] = checkpoint_config[key]
    if not updates:
        return config
    if isinstance(config, dict):
        merged = dict(config)
        merged.update(updates)
        return merged
    if is_dataclass(config):
        try:
            return replace(config, **updates)
        except TypeError:
            pass
    for key, value in updates.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config


def _resolve_device(value: str) -> torch.device:
    if value != "auto":
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _resolve_existing_path(path: str | Path, roots: Iterable[Path], label: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        if candidate.exists():
            return candidate.resolve()
        raise DenoiseRuntimeError(f"{label} does not exist: {candidate}")
    for root in roots:
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return resolved
    root_text = ", ".join(str(root) for root in roots)
    raise DenoiseRuntimeError(f"{label} does not exist: {candidate} (searched {root_text})")


def _limit_tensor_peaks(audio: torch.Tensor, *, peak_limit: float = 0.98, mode: str = "clip") -> torch.Tensor:
    peak_limit = float(peak_limit)
    if peak_limit <= 0:
        return audio
    peak = torch.max(torch.abs(audio)) if audio.numel() else audio.new_tensor(0.0)
    if float(peak.item()) <= peak_limit:
        return audio
    mode = str(mode).lower()
    if mode == "none":
        return audio
    if mode == "scale":
        return audio * (peak_limit / peak.clamp_min(1e-12))
    if mode != "clip":
        raise DenoiseRuntimeError(f"Unsupported denoise peak limit mode: {mode}")
    return torch.clamp(audio, min=-peak_limit, max=peak_limit)


def _import_external_denoise_modules(project_dir: Path):
    stale_modules = [
        name for name in sys.modules if name == "loona_noise" or name.startswith("loona_noise.")
    ]
    for name in stale_modules:
        del sys.modules[name]
    project_text = str(project_dir)
    if project_text in sys.path:
        sys.path.remove(project_text)
    sys.path.insert(0, project_text)
    try:
        config_module = importlib.import_module("loona_noise.speech_model_config")
        model_module = importlib.import_module("loona_noise.speech_model_model")
    except Exception as exc:  # pragma: no cover - exact import failure differs by environment.
        raise DenoiseRuntimeError(
            f"failed to import loona_noise from denoise_project_dir={project_dir}: {exc}"
        ) from exc
    return config_module, model_module


class DenoiseRuntime:
    def __init__(
        self,
        *,
        model: torch.nn.Module,
        settings: _RuntimeSettings,
        latency_ms: deque[float] | None = None,
    ) -> None:
        self._model = model
        self._settings = settings
        self._buffer: deque[float] = deque(maxlen=settings.segment_samples)
        self._stream_state: dict[str, torch.Tensor] | None = None
        self._latency_ms: deque[float] = latency_ms if latency_ms is not None else deque(maxlen=120)

    @classmethod
    def load_external(
        cls,
        *,
        denoise_project_dir: str | Path = DEFAULT_DENOISE_PROJECT_DIR,
        config_path: str | Path = DEFAULT_DENOISE_CONFIG,
        checkpoint_path: str | Path = DEFAULT_DENOISE_CHECKPOINT,
        device: str = "auto",
        target_sample_rate: int = 16000,
        runtime_mode: str = "window",
        peak_limit: float = 0.98,
        peak_limit_mode: str = "clip",
    ) -> "DenoiseRuntime":
        project_dir = Path(denoise_project_dir).expanduser().resolve()
        if not project_dir.exists():
            raise DenoiseRuntimeError(f"denoise_project_dir does not exist: {project_dir}")
        if not project_dir.is_dir():
            raise DenoiseRuntimeError(f"denoise_project_dir is not a directory: {project_dir}")

        config_file = _resolve_existing_path(config_path, [project_dir, Path.cwd()], "denoise_config")
        checkpoint_file = _resolve_existing_path(
            checkpoint_path,
            [Path.cwd(), project_dir],
            "denoise_checkpoint",
        )
        torch_device = _resolve_device(device)
        config_module, model_module = _import_external_denoise_modules(project_dir)

        original_cwd = Path.cwd()
        os.chdir(project_dir)
        try:
            config = config_module.load_speech_model_config(config_file)
            config = _with_target_sample_rate(config, target_sample_rate)
        except Exception as exc:
            raise DenoiseRuntimeError(f"failed to load denoise_config={config_file}: {exc}") from exc
        finally:
            os.chdir(original_cwd)

        try:
            payload = torch.load(checkpoint_file, map_location=torch_device)
            config = _with_checkpoint_config(config, payload)
            config = _with_target_sample_rate(config, target_sample_rate)
            model = model_module.build_model(config).to(torch_device)
            state_dict = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
            model.load_state_dict(state_dict)
            model.eval()
        except Exception as exc:
            raise DenoiseRuntimeError(f"failed to load denoise_checkpoint={checkpoint_file}: {exc}") from exc

        settings = _RuntimeSettings(
            project_dir=project_dir,
            config_path=config_file,
            checkpoint_path=checkpoint_file,
            device=torch_device,
            sample_rate=int(_config_get(config, "target_sample_rate", 16000)),
            channels=int(_config_get(config, "num_channels", 4)),
            reference_channel=int(_config_get(config, "reference_channel", 0)),
            segment_seconds=float(_config_get(config, "segment_seconds", 2.0)),
            runtime_mode=str(runtime_mode),
            streaming=str(runtime_mode) == "causal_stream",
            model_type="causal" if str(runtime_mode) == "causal_stream" else "window",
            stream_delay_samples=int(getattr(model, "stream_delay_samples", 0)),
            peak_limit=float(peak_limit),
            peak_limit_mode=str(peak_limit_mode),
        )
        if settings.streaming and not hasattr(model, "forward_stream"):
            raise DenoiseRuntimeError("causal_stream denoise runtime requires model.forward_stream")
        runtime = cls(model=model, settings=settings)
        runtime.warm_up()
        return runtime

    def clone_stream(self) -> "DenoiseRuntime":
        return DenoiseRuntime(model=self._model, settings=self._settings, latency_ms=self._latency_ms)

    def warm_up(self, *, chunk_samples: int = 1280, runs: int = 1) -> None:
        if runs <= 0:
            return
        chunk_samples = max(1, int(chunk_samples))
        model_input = torch.zeros(
            1,
            self._settings.channels,
            chunk_samples if self._settings.streaming else self._settings.segment_samples,
            dtype=torch.float32,
            device=self._settings.device,
        )
        with torch.no_grad():
            if self._settings.streaming:
                state = None
                for _ in range(int(runs)):
                    _, state = self._model.forward_stream(model_input, state)
            else:
                for _ in range(int(runs)):
                    self._model(model_input)
        _synchronize_device(self._settings.device)
        self._stream_state = None

    def _latency_status(self) -> dict[str, Any]:
        values = list(self._latency_ms)
        if not values:
            return {"count": 0, "last": None, "min": None, "p50": None, "p95": None, "max": None}
        ordered = sorted(values)
        p95_index = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
        return {
            "count": len(values),
            "last": values[-1],
            "min": ordered[0],
            "p50": ordered[len(ordered) // 2],
            "p95": ordered[p95_index],
            "max": ordered[-1],
        }

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "checkpoint": str(self._settings.checkpoint_path),
            "config": str(self._settings.config_path),
            "device": str(self._settings.device),
            "sample_rate": self._settings.sample_rate,
            "channels": self._settings.channels,
            "segment_seconds": self._settings.segment_seconds,
            "runtime_mode": self._settings.runtime_mode,
            "streaming": self._settings.streaming,
            "model_type": self._settings.model_type,
            "stream_delay_ms": (self._settings.stream_delay_samples / self._settings.sample_rate) * 1000.0,
            "peak_limit": self._settings.peak_limit,
            "peak_limit_mode": self._settings.peak_limit_mode,
            "latency_ms": self._latency_status(),
        }

    def process(self, samples: torch.Tensor) -> torch.Tensor:
        waveform = torch.as_tensor(samples, dtype=torch.float32).detach().cpu().view(-1)
        if waveform.numel() == 0:
            return waveform.clone()
        started = time.perf_counter()
        if self._settings.streaming:
            model_input = waveform.repeat(self._settings.channels, 1).unsqueeze(0).to(self._settings.device)
            with torch.no_grad():
                enhanced, self._stream_state = self._model.forward_stream(model_input, self._stream_state)
            enhanced = enhanced.detach().cpu().to(torch.float32).view(-1)
            if enhanced.numel() < waveform.numel():
                enhanced = torch.cat([enhanced, torch.zeros(waveform.numel() - enhanced.numel())])
            enhanced = _limit_tensor_peaks(
                enhanced,
                peak_limit=self._settings.peak_limit,
                mode=self._settings.peak_limit_mode,
            )
            self._latency_ms.append((time.perf_counter() - started) * 1000.0)
            return enhanced[-waveform.numel() :].clone()
        if waveform.numel() > self._settings.segment_samples:
            chunks = []
            for offset in range(0, waveform.numel(), self._settings.segment_samples):
                chunks.append(self.process(waveform[offset : offset + self._settings.segment_samples]))
            return torch.cat(chunks) if chunks else waveform.clone()

        self._buffer.extend(waveform.tolist())
        segment = torch.tensor(list(self._buffer), dtype=torch.float32)
        if segment.numel() < self._settings.segment_samples:
            padding = torch.zeros(self._settings.segment_samples - segment.numel(), dtype=torch.float32)
            segment = torch.cat([padding, segment])

        model_input = segment.repeat(self._settings.channels, 1).unsqueeze(0).to(self._settings.device)
        with torch.no_grad():
            enhanced = self._model(model_input)
        enhanced = enhanced.detach().cpu().to(torch.float32).squeeze(0)
        if enhanced.ndim > 1:
            channel = min(max(self._settings.reference_channel, 0), enhanced.shape[0] - 1)
            enhanced = enhanced[channel]
        enhanced = enhanced.view(-1)
        if enhanced.numel() < waveform.numel():
            enhanced = torch.cat([torch.zeros(waveform.numel() - enhanced.numel()), enhanced])
        enhanced = _limit_tensor_peaks(
            enhanced,
            peak_limit=self._settings.peak_limit,
            mode=self._settings.peak_limit_mode,
        )
        self._latency_ms.append((time.perf_counter() - started) * 1000.0)
        return enhanced[-waveform.numel() :].clone()
