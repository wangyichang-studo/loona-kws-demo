from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from wakeword.audio import save_audio
from wakeword.asr_verifier import TargetPronunciationMatcher, looks_like_prompt_echo, verify_candidate
from wakeword.denoise_runtime import (
    DEFAULT_DENOISE_CHECKPOINT,
    DEFAULT_DENOISE_CONFIG,
    DEFAULT_DENOISE_PROJECT_DIR,
    DenoiseRuntime,
)
from wakeword.postprocess import WakewordPostProcessor
from wakeword.stream import StreamingWakewordDetector
from wakeword.utils import build_extractor, build_model, load_checkpoint, load_config, resolve_device


def update_processor_threshold(processor: WakewordPostProcessor, value: float) -> float:
    threshold = max(0.0, min(1.0, float(value)))
    processor.threshold = threshold
    return threshold


def resolve_frontend_cooldown_ms(postprocess: dict, override_ms: int | None = None) -> int:
    if override_ms is not None:
        return max(0, int(override_ms))
    return int(postprocess.get("cooldown_ms", 2000))


def normalize_runtime_version(value: str | None) -> str:
    version = str(value or "").strip()
    return version or "custom"


def should_verify_frontend_candidate(
    *,
    trigger: bool,
    score: float,
    threshold: float,
    timestamp_ms: int,
    last_candidate_ms: int | None,
    candidate_cooldown_ms: int,
) -> bool:
    if trigger:
        return True
    if float(score) < float(threshold):
        return False
    if last_candidate_ms is None:
        return True
    return int(timestamp_ms) - int(last_candidate_ms) >= max(0, int(candidate_cooldown_ms))


def _verifier_payload(result) -> dict[str, Any]:
    return {
        "accepted": bool(result.accepted),
        "score": float(result.score),
        "transcript_or_label": result.transcript_or_label,
        "reason": result.reason,
        "latency_ms": float(result.latency_ms),
    }


def _fallback_verifier_payload(primary, fallback) -> dict[str, Any]:
    payload = _verifier_payload(fallback)
    payload["fallback_used"] = True
    payload["primary_verifier"] = _verifier_payload(primary)
    return payload


class SpeechContextGuard:
    rejection_reasons = {"no_target_match", "prompt_echo", "strict_target_not_dominant"}

    def __init__(
        self,
        *,
        window_ms: int = 30_000,
        rejection_threshold: int = 3,
        strict_duration_ms: int = 60_000,
    ) -> None:
        self.window_ms = max(0, int(window_ms))
        self.rejection_threshold = max(1, int(rejection_threshold))
        self.strict_duration_ms = max(0, int(strict_duration_ms))
        self._rejections: deque[dict[str, Any]] = deque(maxlen=64)
        self._strict_until_ms = 0

    def _prune(self, timestamp_ms: int) -> None:
        cutoff = int(timestamp_ms) - self.window_ms
        while self._rejections and int(self._rejections[0]["timestamp_ms"]) < cutoff:
            self._rejections.popleft()

    def record_verifier_result(
        self,
        *,
        timestamp_ms: int,
        accepted: bool,
        reason: str,
        transcript: str,
        score: float,
    ) -> None:
        if accepted or reason not in self.rejection_reasons:
            self._prune(timestamp_ms)
            return
        self._rejections.append(
            {
                "timestamp_ms": int(timestamp_ms),
                "reason": reason,
                "transcript": transcript,
                "score": float(score),
            }
        )
        self._prune(timestamp_ms)
        if len(self._rejections) >= self.rejection_threshold:
            self._strict_until_ms = max(
                self._strict_until_ms,
                int(timestamp_ms) + self.strict_duration_ms,
            )

    def is_strict(self, timestamp_ms: int) -> bool:
        self._prune(timestamp_ms)
        return int(timestamp_ms) < self._strict_until_ms

    def status(self, timestamp_ms: int) -> dict[str, Any]:
        self._prune(timestamp_ms)
        return {
            "enabled": True,
            "strict": self.is_strict(timestamp_ms),
            "recent_rejection_count": len(self._rejections),
            "strict_until_ms": self._strict_until_ms,
            "window_ms": self.window_ms,
            "rejection_threshold": self.rejection_threshold,
            "strict_duration_ms": self.strict_duration_ms,
        }


def _looks_like_prompt_echo(text: str) -> bool:
    return looks_like_prompt_echo(text)


def prepare_verifier_waveform(
    waveform: torch.Tensor,
    *,
    input_target_rms: float,
    input_max_gain: float,
) -> tuple[torch.Tensor, float]:
    waveform = waveform.detach().cpu().to(torch.float32)
    target_rms = max(0.0, float(input_target_rms))
    max_gain = max(1.0, float(input_max_gain))
    if waveform.numel() == 0 or target_rms <= 0.0:
        return waveform, 1.0
    rms = float(torch.sqrt(torch.mean(waveform * waveform)).item())
    if rms <= 0.0 or rms >= target_rms:
        return waveform, 1.0
    gain = min(max_gain, target_rms / rms)
    return torch.clamp(waveform * gain, -1.0, 1.0), gain


def verify_frontend_candidate(
    *,
    score: float,
    waveform: torch.Tensor,
    sample_rate: int,
    transcriber,
    matcher: TargetPronunciationMatcher,
    timeout_ms: int,
    high_confidence_score: float,
    tmp_dir: str | Path,
    fallback_transcriber=None,
    fallback_reasons: tuple[str, ...] = ("empty_transcript", "no_target_match"),
    strict_target_match: bool = False,
) -> tuple[bool, dict[str, Any]]:
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    clip_path = tmp_dir / f"candidate_{int(time.time() * 1000)}.wav"
    save_audio(clip_path, waveform.detach().cpu().to(torch.float32), sample_rate)
    result = verify_candidate(
        score=score,
        clip_path=clip_path,
        transcriber=transcriber,
        matcher=matcher,
        high_confidence_score=high_confidence_score,
        timeout_ms=timeout_ms,
        strict_target_match=strict_target_match,
    )
    if result.accepted and _looks_like_prompt_echo(result.transcript_or_label):
        payload = _verifier_payload(result)
        payload["accepted"] = False
        payload["reason"] = "prompt_echo"
        return False, payload
    if (
        not result.accepted
        and fallback_transcriber is not None
        and result.reason in set(fallback_reasons)
    ):
        fallback_result = verify_candidate(
            score=score,
            clip_path=clip_path,
            transcriber=fallback_transcriber,
            matcher=matcher,
            high_confidence_score=high_confidence_score,
            timeout_ms=timeout_ms,
            strict_target_match=strict_target_match,
        )
        if fallback_result.reason == "prompt_echo":
            payload = _fallback_verifier_payload(result, fallback_result)
            payload["accepted"] = False
            payload["reason"] = "prompt_echo"
            return False, payload
        if fallback_result.accepted:
            if _looks_like_prompt_echo(fallback_result.transcript_or_label):
                payload = _fallback_verifier_payload(result, fallback_result)
                payload["accepted"] = False
                payload["reason"] = "prompt_echo"
                return False, payload
            return True, _fallback_verifier_payload(result, fallback_result)
    return bool(result.accepted), _verifier_payload(result)


def save_recording_payload(payload: dict, recording_dir: str | Path) -> dict:
    samples = payload.get("samples") or []
    sample_rate = int(payload.get("sample_rate") or 16000)
    result = str(payload.get("result") or "unlabeled")
    mode = str(payload.get("mode") or "manual")
    safe_result = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in result)
    safe_mode = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in mode)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    recording_dir = Path(recording_dir) / safe_result
    recording_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{timestamp}_{safe_mode}_{safe_result}_{int(time.time() * 1000) % 1000000:06d}"
    wav_path = recording_dir / f"{stem}.wav"
    metadata_path = recording_dir / f"{stem}.json"
    waveform = torch.tensor(samples, dtype=torch.float32)
    save_audio(wav_path, waveform, sample_rate)
    metadata = {
        "wav_path": str(wav_path),
        "result": result,
        "mode": mode,
        "sample_rate": sample_rate,
        "num_samples": int(waveform.numel()),
        "duration_sec": float(waveform.numel() / sample_rate) if sample_rate else 0.0,
        "threshold": payload.get("threshold"),
        "max_score": payload.get("max_score"),
        "trigger_count": payload.get("trigger_count"),
        "notes": payload.get("notes", ""),
        "created_at_unix": time.time(),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"wav_path": str(wav_path), "metadata_path": str(metadata_path), "metadata": metadata}


def create_app(
    config_path: str,
    checkpoint_path: str,
    threshold: float | None = None,
    recording_dir: str | Path = "data/recordings/frontend_demo",
    runtime_version: str = "custom",
    asr_transcriber=None,
    asr_fallback_transcriber=None,
    asr_timeout_ms: int = 600,
    asr_high_confidence_score: float = 1.1,
    asr_target_variants: str = "loona,luna,runa,lona,露娜,鲁娜,路娜,卢娜,璐娜",
    wake_logit_bias: float = 0.0,
    input_target_rms: float = 0.0,
    input_max_gain: float = 1.0,
    frontend_cooldown_ms: int | None = None,
    short_candidate_asr: bool = True,
    short_candidate_threshold: float | None = None,
    short_candidate_cooldown_ms: int | None = None,
    short_audio_branch: bool = False,
    short_audio_window_ms: int = 720,
    short_audio_target_rms: float = 0.03,
    short_audio_max_gain: float = 12.0,
    short_min_base_score: float = 0.0,
    short_max_boost: float = 0.0,
    enable_denoise: bool = False,
    denoise_project_dir: str | Path = DEFAULT_DENOISE_PROJECT_DIR,
    denoise_config: str | Path = DEFAULT_DENOISE_CONFIG,
    denoise_checkpoint: str | Path = DEFAULT_DENOISE_CHECKPOINT,
    denoise_device: str = "auto",
    denoise_runtime_mode: str = "window",
    denoise_runtime: DenoiseRuntime | None = None,
) -> FastAPI:
    config = load_config(config_path)
    runtime_version = normalize_runtime_version(runtime_version)
    device = resolve_device(config.get("training", {}).get("device", "auto"))
    model = build_model(config).to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    extractor = build_extractor(config).to(device)
    sample_rate = int(config["audio"].get("sample_rate", 16000))
    clip_samples = int(sample_rate * int(config["audio"].get("clip_duration_ms", 1500)) / 1000)
    postprocess = config["postprocess"]
    active_threshold = float(threshold if threshold is not None else postprocess.get("threshold", 0.65))
    active_short_candidate_threshold = float(
        active_threshold if short_candidate_threshold is None else short_candidate_threshold
    )
    active_cooldown_ms = resolve_frontend_cooldown_ms(postprocess, frontend_cooldown_ms)
    active_short_candidate_cooldown_ms = (
        active_cooldown_ms if short_candidate_cooldown_ms is None else max(0, int(short_candidate_cooldown_ms))
    )
    asr_matcher = TargetPronunciationMatcher.from_csv(asr_target_variants)
    wake_logit_bias = float(wake_logit_bias)
    input_target_rms = max(0.0, float(input_target_rms))
    input_max_gain = max(1.0, float(input_max_gain))
    short_audio_branch = bool(short_audio_branch)
    short_audio_window_ms = max(80, int(short_audio_window_ms))
    short_audio_target_rms = max(0.0, float(short_audio_target_rms))
    short_audio_max_gain = max(1.0, float(short_audio_max_gain))
    short_min_base_score = max(0.0, float(short_min_base_score))
    short_max_boost = max(0.0, float(short_max_boost))
    verifier_tmp_dir = Path(recording_dir) / "_verifier_tmp"
    verifier_samples = int(sample_rate * 2.0)
    denoise_template = None
    if enable_denoise:
        denoise_template = denoise_runtime or DenoiseRuntime.load_external(
            denoise_project_dir=denoise_project_dir,
            config_path=denoise_config,
            checkpoint_path=denoise_checkpoint,
            device=denoise_device,
            runtime_mode=denoise_runtime_mode,
        )
    app = FastAPI(title="Wakeword Frontend Demo")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:7860",
            "http://localhost:7860",
            "null",
        ],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/status")
    def status() -> JSONResponse:
        report_dir = Path(config["paths"].get("report_dir", "reports"))
        reports = {}
        for name in ["eval_positive", "eval_far", "threshold_recommendation"]:
            path = report_dir / f"{name}.json"
            if path.exists():
                reports[name] = json.loads(path.read_text(encoding="utf-8"))
        return JSONResponse(
            {
                "wake_word": config.get("project", {}).get("wake_word", "wake"),
                "sample_rate": sample_rate,
                "score_step_ms": int(postprocess.get("score_step_ms", 80)),
                "threshold": active_threshold,
                "runtime_version": runtime_version,
                "postprocess": {
                    "smoothing_window": int(postprocess.get("smoothing_window", 5)),
                    "min_consecutive_hits": int(postprocess.get("min_consecutive_hits", 3)),
                    "cooldown_ms": active_cooldown_ms,
                    "min_rms": float(postprocess.get("min_rms", 1e-4)),
                },
                "frontend_runtime": {
                    "runtime_version": runtime_version,
                    "cooldown_override_ms": active_cooldown_ms,
                    "short_candidate_asr": bool(short_candidate_asr),
                    "short_candidate_threshold": active_short_candidate_threshold,
                    "short_candidate_cooldown_ms": active_short_candidate_cooldown_ms,
                    "input_target_rms": input_target_rms,
                    "input_max_gain": input_max_gain,
                    "short_audio_branch": short_audio_branch,
                    "short_audio_window_ms": short_audio_window_ms,
                    "short_audio_target_rms": short_audio_target_rms,
                    "short_audio_max_gain": short_audio_max_gain,
                    "short_min_base_score": short_min_base_score,
                    "short_max_boost": short_max_boost,
                },
                "device": str(device),
                "checkpoint": checkpoint_path,
                "recording_dir": str(recording_dir),
                "model_calibration": {
                    "wake_logit_bias": wake_logit_bias,
                    "input_target_rms": input_target_rms,
                    "input_max_gain": input_max_gain,
                },
                "asr_verifier": {
                    "enabled": asr_transcriber is not None,
                    "vad_fallback_enabled": asr_fallback_transcriber is not None,
                    "timeout_ms": int(asr_timeout_ms),
                    "high_confidence_score": float(asr_high_confidence_score),
                    "target_variants": asr_matcher.variants,
                },
                "speech_context_guard": {
                    "enabled": True,
                    "window_ms": 30_000,
                    "rejection_threshold": 3,
                    "strict_duration_ms": 60_000,
                },
                "denoise": denoise_template.status() if denoise_template is not None else {"enabled": False},
                "reports": reports,
            }
        )

    @app.post("/api/recordings")
    async def save_recording(payload: dict) -> JSONResponse:
        return JSONResponse(save_recording_payload(payload, recording_dir))

    @app.websocket("/ws/detect")
    async def detect(websocket: WebSocket) -> None:
        await websocket.accept()
        processor = WakewordPostProcessor(
            threshold=active_threshold,
            smoothing_window=int(postprocess.get("smoothing_window", 5)),
            min_consecutive_hits=int(postprocess.get("min_consecutive_hits", 3)),
            cooldown_ms=active_cooldown_ms,
        )
        detector = StreamingWakewordDetector(
            model,
            extractor,
            processor,
            sample_rate,
            clip_samples,
            device,
            min_rms=float(postprocess.get("min_rms", 1e-4)),
            wake_logit_bias=wake_logit_bias,
            input_target_rms=input_target_rms,
            input_max_gain=input_max_gain,
            short_branch_enabled=short_audio_branch,
            short_window_ms=short_audio_window_ms,
            short_target_rms=short_audio_target_rms,
            short_max_gain=short_audio_max_gain,
            short_min_base_score=short_min_base_score,
            short_max_boost=short_max_boost,
        )
        verifier_buffer: deque[float] = deque(maxlen=verifier_samples)
        last_verifier_candidate_ms: int | None = None
        speech_guard = SpeechContextGuard()
        denoiser = denoise_template.clone_stream() if denoise_template is not None else None
        try:
            while True:
                message = await websocket.receive_json()
                if message.get("type") == "reset":
                    processor.reset()
                    detector.buffer.clear()
                    last_verifier_candidate_ms = None
                    speech_guard = SpeechContextGuard()
                    denoiser = denoise_template.clone_stream() if denoise_template is not None else None
                    await websocket.send_json({"type": "reset"})
                    continue
                if message.get("type") == "set_threshold":
                    value = update_processor_threshold(processor, float(message.get("threshold", active_threshold)))
                    processor.reset()
                    last_verifier_candidate_ms = None
                    speech_guard = SpeechContextGuard()
                    await websocket.send_json({"type": "threshold", "threshold": value})
                    continue
                samples = message.get("samples", [])
                timestamp_ms = int(message.get("timestamp_ms", 0))
                raw_waveform = torch.tensor(samples, dtype=torch.float32)
                waveform = denoiser.process(raw_waveform) if denoiser is not None else raw_waveform
                verifier_buffer.extend(waveform.detach().cpu().to(torch.float32).view(-1).tolist())
                trigger, score, state = detector.push(waveform, timestamp_ms)
                if denoiser is not None:
                    state = {**state, "denoise": {"enabled": True}}
                candidate_score = float(state.get("final_score", score))
                verify_candidate_now = asr_transcriber is not None and (
                    trigger
                    or (
                        short_candidate_asr
                        and should_verify_frontend_candidate(
                            trigger=False,
                            score=candidate_score,
                            threshold=active_short_candidate_threshold,
                            timestamp_ms=timestamp_ms,
                            last_candidate_ms=last_verifier_candidate_ms,
                            candidate_cooldown_ms=active_short_candidate_cooldown_ms,
                        )
                    )
                )
                if verify_candidate_now:
                    short_candidate = not trigger
                    last_verifier_candidate_ms = timestamp_ms
                    strict_target_match = speech_guard.is_strict(timestamp_ms)
                    verifier_waveform = torch.tensor(list(verifier_buffer), dtype=torch.float32)
                    verifier_waveform, verifier_input_gain = prepare_verifier_waveform(
                        verifier_waveform,
                        input_target_rms=input_target_rms,
                        input_max_gain=input_max_gain,
                    )
                    accepted, verifier_state = verify_frontend_candidate(
                        score=candidate_score,
                        waveform=verifier_waveform,
                        sample_rate=sample_rate,
                        transcriber=asr_transcriber,
                        matcher=asr_matcher,
                        timeout_ms=asr_timeout_ms,
                        high_confidence_score=asr_high_confidence_score,
                        tmp_dir=verifier_tmp_dir,
                        fallback_transcriber=asr_fallback_transcriber,
                        strict_target_match=strict_target_match,
                    )
                    speech_guard.record_verifier_result(
                        timestamp_ms=timestamp_ms,
                        accepted=accepted,
                        reason=str(verifier_state.get("reason") or ""),
                        transcript=str(verifier_state.get("transcript_or_label") or ""),
                        score=candidate_score,
                    )
                    if accepted and short_candidate:
                        processor.mark_trigger(timestamp_ms)
                    state = {
                        **state,
                        "kws_candidate": True,
                        "short_candidate": short_candidate,
                        "asr_input_gain": verifier_input_gain,
                        "asr_verifier": verifier_state,
                        "strict_text_verification": strict_target_match,
                    }
                    trigger = accepted
                state = {
                    **state,
                    "speech_context_guard": speech_guard.status(timestamp_ms),
                }
                await websocket.send_json(
                    {
                        "type": "score",
                        "score": score,
                        "trigger": trigger,
                        "state": state,
                        "timestamp_ms": timestamp_ms,
                    }
                )
        except WebSocketDisconnect:
            return

    static_dir = Path(__file__).resolve().parents[1] / "web_demo"
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="web_demo")
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", default="models/checkpoints/best.pt")
    parser.add_argument("--runtime_version", default="custom")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--wake_logit_bias", type=float, default=0.0)
    parser.add_argument("--input_target_rms", type=float, default=0.03)
    parser.add_argument("--input_max_gain", type=float, default=12.0)
    parser.add_argument("--frontend_cooldown_ms", type=int, default=900)
    parser.add_argument("--short_candidate_threshold", type=float, default=0.65)
    parser.add_argument("--short_candidate_cooldown_ms", type=int)
    parser.add_argument("--disable_short_candidate_asr", action="store_true")
    parser.add_argument("--enable_short_audio_branch", action="store_true")
    parser.add_argument("--short_audio_window_ms", type=int, default=720)
    parser.add_argument("--short_audio_target_rms", type=float, default=0.03)
    parser.add_argument("--short_audio_max_gain", type=float, default=12.0)
    parser.add_argument("--short_min_base_score", type=float, default=0.0)
    parser.add_argument("--short_max_boost", type=float, default=0.0)
    parser.add_argument("--enable_denoise", action="store_true")
    parser.add_argument("--denoise_project_dir", default=DEFAULT_DENOISE_PROJECT_DIR)
    parser.add_argument("--denoise_config", default=DEFAULT_DENOISE_CONFIG)
    parser.add_argument("--denoise_checkpoint", default=DEFAULT_DENOISE_CHECKPOINT)
    parser.add_argument("--denoise_device", default="auto")
    parser.add_argument("--denoise_runtime", choices=["window", "causal_stream"], default="window")
    parser.add_argument("--recording_dir", default="data/recordings/frontend_demo")
    parser.add_argument("--enable_asr_verifier", action="store_true")
    parser.add_argument("--asr_model", default="tiny")
    parser.add_argument("--asr_device", default="cpu")
    parser.add_argument("--asr_compute_type", default="int8")
    parser.add_argument("--asr_language", default="en")
    parser.add_argument("--asr_initial_prompt", default="The wake word is Luna or Loona.")
    parser.add_argument("--asr_timeout_ms", type=int, default=2500)
    parser.add_argument("--asr_high_confidence_score", type=float, default=1.1)
    parser.add_argument("--asr_target_variants", default="loona,luna,runa,lona,露娜,鲁娜,路娜,卢娜,璐娜")
    parser.add_argument("--disable_asr_vad_fallback", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    import uvicorn

    transcriber = None
    fallback_transcriber = None
    if args.enable_asr_verifier:
        from scripts.transcribe_frontend_recordings import WhisperTranscriber

        transcriber = WhisperTranscriber(
            args.asr_model,
            device=args.asr_device,
            compute_type=args.asr_compute_type,
            language=args.asr_language,
            initial_prompt=args.asr_initial_prompt,
        )
        if not args.disable_asr_vad_fallback:
            fallback_transcriber = WhisperTranscriber(
                args.asr_model,
                device=args.asr_device,
                compute_type=args.asr_compute_type,
                language=args.asr_language,
                initial_prompt=args.asr_initial_prompt,
                vad_filter=False,
            )

    app = create_app(
        args.config,
        args.checkpoint,
        args.threshold,
        args.recording_dir,
        runtime_version=args.runtime_version,
        asr_transcriber=transcriber,
        asr_fallback_transcriber=fallback_transcriber,
        asr_timeout_ms=args.asr_timeout_ms,
        asr_high_confidence_score=args.asr_high_confidence_score,
        asr_target_variants=args.asr_target_variants,
        wake_logit_bias=args.wake_logit_bias,
        input_target_rms=args.input_target_rms,
        input_max_gain=args.input_max_gain,
        frontend_cooldown_ms=args.frontend_cooldown_ms,
        short_candidate_asr=not args.disable_short_candidate_asr,
        short_candidate_threshold=args.short_candidate_threshold,
        short_candidate_cooldown_ms=args.short_candidate_cooldown_ms,
        short_audio_branch=args.enable_short_audio_branch,
        short_audio_window_ms=args.short_audio_window_ms,
        short_audio_target_rms=args.short_audio_target_rms,
        short_audio_max_gain=args.short_audio_max_gain,
        short_min_base_score=args.short_min_base_score,
        short_max_boost=args.short_max_boost,
        enable_denoise=args.enable_denoise,
        denoise_project_dir=args.denoise_project_dir,
        denoise_config=args.denoise_config,
        denoise_checkpoint=args.denoise_checkpoint,
        denoise_device=args.denoise_device,
        denoise_runtime_mode=args.denoise_runtime,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
