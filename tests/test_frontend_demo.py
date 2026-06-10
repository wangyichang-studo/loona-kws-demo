import json
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch
import scripts.frontend_demo as frontend_demo
from fastapi.testclient import TestClient

from scripts.frontend_demo import (
    resolve_frontend_cooldown_ms,
    save_recording_payload,
    should_verify_frontend_candidate,
    SpeechContextGuard,
    prepare_verifier_waveform,
    update_processor_threshold,
    verify_frontend_candidate,
)
from wakeword.asr_verifier import TargetPronunciationMatcher
from wakeword.postprocess import WakewordPostProcessor
from wakeword.stream import StreamingWakewordDetector


def _patch_create_app_dependencies(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class FakeExtractor:
        def to(self, _device):
            return self

    monkeypatch.setattr(
        frontend_demo,
        "load_config",
        lambda _path: {
            "project": {"wake_word": "loona"},
            "audio": {"sample_rate": 16000, "clip_duration_ms": 1500},
            "training": {"device": "cpu"},
            "paths": {"report_dir": str(tmp_path / "reports")},
            "postprocess": {
                "threshold": 0.85,
                "smoothing_window": 3,
                "min_consecutive_hits": 2,
                "cooldown_ms": 1200,
                "min_rms": 0.0001,
                "score_step_ms": 80,
            },
        },
    )
    monkeypatch.setattr(frontend_demo, "resolve_device", lambda _value: torch.device("cpu"))
    monkeypatch.setattr(frontend_demo, "build_model", lambda _config: torch.nn.Identity())
    monkeypatch.setattr(frontend_demo, "load_checkpoint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(frontend_demo, "build_extractor", lambda _config: FakeExtractor())


class FakeFrontendDenoiser:
    def __init__(self) -> None:
        self.calls: list[torch.Tensor] = []

    def clone_stream(self):
        return self

    def process(self, waveform: torch.Tensor) -> torch.Tensor:
        self.calls.append(waveform.detach().cpu().clone())
        return waveform * 2.0

    def status(self) -> dict:
        return {
            "enabled": True,
            "checkpoint": "/tmp/best.pt",
            "config": "/tmp/config.json",
            "device": "cpu",
            "sample_rate": 16000,
            "channels": 4,
            "segment_seconds": 2.0,
        }


def test_create_app_status_reports_enabled_denoise(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _patch_create_app_dependencies(monkeypatch, tmp_path)

    app = frontend_demo.create_app(
        "config.yaml",
        "checkpoint.pt",
        recording_dir=tmp_path / "recordings",
        enable_denoise=True,
        denoise_runtime=FakeFrontendDenoiser(),
    )
    payload = TestClient(app).get("/api/status").json()

    assert payload["denoise"] == {
        "enabled": True,
        "checkpoint": "/tmp/best.pt",
        "config": "/tmp/config.json",
        "device": "cpu",
        "sample_rate": 16000,
        "channels": 4,
        "segment_seconds": 2.0,
    }


def test_create_app_passes_causal_denoise_runtime_mode_to_loader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _patch_create_app_dependencies(monkeypatch, tmp_path)
    captured: dict = {}

    def fake_load_external(**kwargs):
        captured.update(kwargs)
        denoiser = FakeFrontendDenoiser()
        denoiser.status = lambda: {
            **FakeFrontendDenoiser().status(),
            "runtime_mode": "causal_stream",
            "streaming": True,
            "model_type": "causal",
            "latency_ms": {"count": 0},
        }
        return denoiser

    monkeypatch.setattr(frontend_demo.DenoiseRuntime, "load_external", fake_load_external)

    app = frontend_demo.create_app(
        "config.yaml",
        "checkpoint.pt",
        recording_dir=tmp_path / "recordings",
        enable_denoise=True,
        denoise_runtime_mode="causal_stream",
    )

    assert captured["runtime_mode"] == "causal_stream"
    payload = TestClient(app).get("/api/status").json()
    assert payload["denoise"]["runtime_mode"] == "causal_stream"
    assert payload["denoise"]["streaming"] is True
    assert payload["denoise"]["model_type"] == "causal"


def test_websocket_denoises_audio_before_wake_detection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _patch_create_app_dependencies(monkeypatch, tmp_path)

    class FakeDetector:
        latest_waveform = torch.tensor([])

        def __init__(self, *_args, **_kwargs) -> None:
            self.buffer = SimpleNamespace(clear=lambda: None)

        def push(self, waveform: torch.Tensor, timestamp_ms: int):
            FakeDetector.latest_waveform = waveform.detach().cpu()
            return False, 0.0, {"final_score": 0.0}

    denoiser = FakeFrontendDenoiser()
    monkeypatch.setattr(frontend_demo, "StreamingWakewordDetector", FakeDetector)
    app = frontend_demo.create_app(
        "config.yaml",
        "checkpoint.pt",
        recording_dir=tmp_path / "recordings",
        enable_denoise=True,
        denoise_runtime=denoiser,
    )

    with TestClient(app).websocket_connect("/ws/detect") as websocket:
        websocket.send_json({"samples": [0.1, -0.2], "timestamp_ms": 80})
        message = websocket.receive_json()

    assert message["type"] == "score"
    assert torch.allclose(denoiser.calls[0], torch.tensor([0.1, -0.2]))
    assert torch.allclose(FakeDetector.latest_waveform, torch.tensor([0.2, -0.4]))


def test_web_frontend_title_marks_kws_only_version():
    html = (Path(__file__).resolve().parents[1] / "web_demo" / "index.html").read_text(encoding="utf-8")

    assert "<title>Loona 纯唤醒测试</title>" in html
    assert "<h1>Loona 纯唤醒</h1>" in html


def test_save_recording_payload_writes_wav_and_metadata(tmp_path: Path):
    result = save_recording_payload(
        {
            "samples": [0.0, 0.5, -0.5],
            "sample_rate": 16000,
            "result": "wake_success",
            "mode": "single",
            "threshold": 0.3,
            "max_score": 0.91,
        },
        tmp_path,
    )

    wav_path = Path(result["wav_path"])
    metadata_path = Path(result["metadata_path"])
    assert wav_path.exists()
    assert metadata_path.exists()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["result"] == "wake_success"
    assert metadata["sample_rate"] == 16000
    assert metadata["num_samples"] == 3


def test_update_processor_threshold_clamps_and_returns_value():
    processor = WakewordPostProcessor(threshold=0.65)

    value = update_processor_threshold(processor, -1)

    assert value == 0.0
    assert processor.threshold == 0.0


def test_resolve_frontend_cooldown_prefers_runtime_override():
    value = resolve_frontend_cooldown_ms({"cooldown_ms": 2000}, override_ms=900)

    assert value == 900


def test_short_high_score_candidate_enters_asr_verification():
    assert should_verify_frontend_candidate(
        trigger=False,
        score=0.82,
        threshold=0.8,
        timestamp_ms=2000,
        last_candidate_ms=None,
        candidate_cooldown_ms=900,
    )


def test_short_high_score_candidate_respects_candidate_cooldown():
    assert not should_verify_frontend_candidate(
        trigger=False,
        score=0.91,
        threshold=0.8,
        timestamp_ms=2400,
        last_candidate_ms=2000,
        candidate_cooldown_ms=900,
    )


def test_short_weak_candidate_can_use_lower_asr_candidate_threshold():
    assert should_verify_frontend_candidate(
        trigger=False,
        score=0.66,
        threshold=0.65,
        timestamp_ms=2000,
        last_candidate_ms=None,
        candidate_cooldown_ms=900,
    )


def test_v3_candidate_threshold_accepts_0_40_score_for_asr():
    assert should_verify_frontend_candidate(
        trigger=False,
        score=0.40,
        threshold=0.40,
        timestamp_ms=2000,
        last_candidate_ms=None,
        candidate_cooldown_ms=2000,
    )


def test_speech_context_guard_enters_strict_after_repeated_non_target_rejections():
    guard = SpeechContextGuard(window_ms=30_000, rejection_threshold=3, strict_duration_ms=60_000)

    guard.record_verifier_result(
        timestamp_ms=1_000,
        accepted=False,
        reason="no_target_match",
        transcript="normal talking",
        score=0.4,
    )
    guard.record_verifier_result(
        timestamp_ms=12_000,
        accepted=False,
        reason="prompt_echo",
        transcript="The wake word is Luna or Loona.",
        score=0.6,
    )

    assert guard.is_strict(20_000) is False

    guard.record_verifier_result(
        timestamp_ms=20_000,
        accepted=False,
        reason="no_target_match",
        transcript="more talking",
        score=0.5,
    )

    assert guard.is_strict(20_000) is True
    assert guard.status(20_000)["recent_rejection_count"] == 3
    assert guard.is_strict(79_999) is True
    assert guard.is_strict(80_001) is False


def test_speech_context_guard_ignores_accepted_target_and_old_rejections():
    guard = SpeechContextGuard(window_ms=30_000, rejection_threshold=3, strict_duration_ms=60_000)

    guard.record_verifier_result(
        timestamp_ms=1_000,
        accepted=False,
        reason="no_target_match",
        transcript="normal talking",
        score=0.4,
    )
    guard.record_verifier_result(
        timestamp_ms=32_000,
        accepted=True,
        reason="target_match",
        transcript="Luna.",
        score=0.9,
    )
    guard.record_verifier_result(
        timestamp_ms=33_000,
        accepted=False,
        reason="no_target_match",
        transcript="normal talking",
        score=0.4,
    )
    guard.record_verifier_result(
        timestamp_ms=34_000,
        accepted=False,
        reason="no_target_match",
        transcript="normal talking",
        score=0.4,
    )

    assert guard.is_strict(34_000) is False


def test_runtime_version_is_normalized_for_status_display():
    assert frontend_demo.normalize_runtime_version("  V3  ") == "V3"
    assert frontend_demo.normalize_runtime_version("") == "custom"


def test_prepare_verifier_waveform_uses_same_weak_audio_gain():
    waveform = torch.ones(16000, dtype=torch.float32) * 0.002

    boosted, gain = prepare_verifier_waveform(waveform, input_target_rms=0.03, input_max_gain=12.0)

    boosted_rms = float(torch.sqrt(torch.mean(boosted * boosted)).item())
    assert gain == 12.0
    assert 0.023 < boosted_rms < 0.025


def test_frontend_streaming_detector_short_branch_centers_short_audio():
    class CenterSensitiveModel(torch.nn.Module):
        def forward(self, features):
            value = features[:, 0, 0, 0]
            return torch.stack([value * 8.0, torch.zeros_like(value), torch.zeros_like(value)], dim=1)

    class CenterEnergyExtractor:
        def __init__(self):
            self.rms_values = []

        def __call__(self, waveform):
            waveform = waveform.detach().cpu().to(torch.float32).view(-1)
            center = waveform.numel() // 2
            half = 1600
            center_slice = waveform[max(0, center - half) : min(waveform.numel(), center + half)]
            rms = torch.sqrt(torch.mean(center_slice * center_slice)).view(1, 1, 1, 1)
            self.rms_values.append(float(rms.item()))
            return rms

    waveform = torch.zeros(24000, dtype=torch.float32)
    waveform[1200:3000] = 0.08
    extractor = CenterEnergyExtractor()
    processor = WakewordPostProcessor(threshold=0.99, smoothing_window=1, min_consecutive_hits=1)
    detector = StreamingWakewordDetector(
        CenterSensitiveModel(),
        extractor,
        processor,
        sample_rate=16000,
        clip_samples=24000,
        device=torch.device("cpu"),
        short_branch_enabled=True,
        short_window_ms=720,
        short_target_rms=0.03,
        short_max_gain=12.0,
    )

    _trigger, score, state = detector.push(waveform, timestamp_ms=0)

    assert len(extractor.rms_values) == 2
    assert state["short_score"] > state["base_score"]
    assert score == state["final_score"]
    assert state["short_input_gain"] >= 1.0
    assert state["short_crop_start_sample"] >= 0


def test_frontend_streaming_detector_short_branch_needs_base_support():
    class ThresholdModel(torch.nn.Module):
        def forward(self, features):
            value = features[:, 0, 0, 0]
            wake = torch.where(value > 0.02, torch.full_like(value, 10.0), torch.full_like(value, -10.0))
            unknown = torch.where(value > 0.02, torch.zeros_like(value), torch.full_like(value, 10.0))
            return torch.stack([wake, unknown, torch.zeros_like(value)], dim=1)

    class CenterEnergyExtractor:
        def __call__(self, waveform):
            waveform = waveform.detach().cpu().to(torch.float32).view(-1)
            center = waveform.numel() // 2
            center_slice = waveform[max(0, center - 1600) : min(waveform.numel(), center + 1600)]
            return torch.sqrt(torch.mean(center_slice * center_slice)).view(1, 1, 1, 1)

    waveform = torch.zeros(24000, dtype=torch.float32)
    waveform[1200:3000] = 0.08
    processor = WakewordPostProcessor(threshold=0.99, smoothing_window=1, min_consecutive_hits=1)
    detector = StreamingWakewordDetector(
        ThresholdModel(),
        CenterEnergyExtractor(),
        processor,
        sample_rate=16000,
        clip_samples=24000,
        device=torch.device("cpu"),
        short_branch_enabled=True,
        short_window_ms=720,
        short_target_rms=0.03,
        short_max_gain=12.0,
        short_min_base_score=0.05,
    )

    _trigger, score, state = detector.push(waveform, timestamp_ms=0)

    assert state["base_score"] < 0.001
    assert state["short_score"] > 0.99
    assert state["short_score_used"] is False
    assert score == state["base_score"]


def test_frontend_streaming_detector_short_branch_uses_short_score_with_base_support():
    class ThresholdModel(torch.nn.Module):
        def forward(self, features):
            value = features[:, 0, 0, 0]
            wake = torch.where(value > 0.02, torch.full_like(value, 10.0), torch.full_like(value, -2.0))
            unknown = torch.where(value > 0.02, torch.zeros_like(value), torch.full_like(value, 1.0))
            return torch.stack([wake, unknown, torch.zeros_like(value)], dim=1)

    class CenterEnergyExtractor:
        def __call__(self, waveform):
            waveform = waveform.detach().cpu().to(torch.float32).view(-1)
            center = waveform.numel() // 2
            center_slice = waveform[max(0, center - 1600) : min(waveform.numel(), center + 1600)]
            return torch.sqrt(torch.mean(center_slice * center_slice)).view(1, 1, 1, 1)

    waveform = torch.zeros(24000, dtype=torch.float32)
    waveform[1200:3000] = 0.08
    processor = WakewordPostProcessor(threshold=0.99, smoothing_window=1, min_consecutive_hits=1)
    detector = StreamingWakewordDetector(
        ThresholdModel(),
        CenterEnergyExtractor(),
        processor,
        sample_rate=16000,
        clip_samples=24000,
        device=torch.device("cpu"),
        short_branch_enabled=True,
        short_window_ms=720,
        short_target_rms=0.03,
        short_max_gain=12.0,
        short_min_base_score=0.03,
    )

    _trigger, score, state = detector.push(waveform, timestamp_ms=0)

    assert state["base_score"] > 0.03
    assert state["short_score"] > 0.99
    assert state["short_score_used"] is True
    assert score == state["short_score"]


def test_frontend_streaming_detector_short_branch_boost_cap_prevents_score_spike():
    class SpikyShortModel(torch.nn.Module):
        def forward(self, features):
            value = features[:, 0, 0, 0]
            wake = torch.where(value > 0.02, torch.full_like(value, 10.0), torch.full_like(value, -1.4))
            unknown = torch.where(value > 0.02, torch.zeros_like(value), torch.full_like(value, 1.0))
            return torch.stack([wake, unknown, torch.zeros_like(value)], dim=1)

    class CenterEnergyExtractor:
        def __call__(self, waveform):
            waveform = waveform.detach().cpu().to(torch.float32).view(-1)
            center = waveform.numel() // 2
            center_slice = waveform[max(0, center - 1600) : min(waveform.numel(), center + 1600)]
            return torch.sqrt(torch.mean(center_slice * center_slice)).view(1, 1, 1, 1)

    waveform = torch.zeros(24000, dtype=torch.float32)
    waveform[1200:3000] = 0.08
    processor = WakewordPostProcessor(threshold=0.99, smoothing_window=1, min_consecutive_hits=1)
    detector = StreamingWakewordDetector(
        SpikyShortModel(),
        CenterEnergyExtractor(),
        processor,
        sample_rate=16000,
        clip_samples=24000,
        device=torch.device("cpu"),
        short_branch_enabled=True,
        short_window_ms=720,
        short_target_rms=0.03,
        short_max_gain=12.0,
        short_min_base_score=0.05,
        short_max_boost=0.15,
    )

    _trigger, score, state = detector.push(waveform, timestamp_ms=0)

    assert state["short_score"] > 0.99
    assert state["short_score_used"] is True
    assert score == state["final_score"]
    assert state["final_score"] <= state["base_score"] + 0.151
    assert state["final_score"] < 0.35


def test_frontend_streaming_detector_gates_digital_silence():
    class HighWakeModel(torch.nn.Module):
        def forward(self, features):
            return torch.tensor([[10.0, 0.0, 0.0]])

    class CountingExtractor:
        calls = 0

        def __call__(self, waveform):
            self.calls += 1
            return torch.zeros(1, 1, 40, 76)

    extractor = CountingExtractor()
    processor = WakewordPostProcessor(threshold=0.8, smoothing_window=1, min_consecutive_hits=1)
    detector = StreamingWakewordDetector(
        HighWakeModel(),
        extractor,
        processor,
        sample_rate=16000,
        clip_samples=24000,
        device=torch.device("cpu"),
        min_rms=1e-4,
    )

    trigger, score, _state = detector.push(torch.zeros(1280), timestamp_ms=0)

    assert trigger is False
    assert score == 0.0
    assert extractor.calls == 0


def test_frontend_streaming_detector_auto_gain_boosts_weak_audio():
    class NeutralModel(torch.nn.Module):
        def forward(self, features):
            return torch.tensor([[0.0, 0.0, 0.0]])

    class CapturingExtractor:
        def __init__(self):
            self.rms = 0.0

        def __call__(self, waveform):
            self.rms = float(torch.sqrt(torch.mean(waveform.detach().cpu() * waveform.detach().cpu())).item())
            return torch.zeros(1, 1, 40, 76)

    extractor = CapturingExtractor()
    processor = WakewordPostProcessor(threshold=0.99, smoothing_window=1, min_consecutive_hits=1)
    detector = StreamingWakewordDetector(
        NeutralModel(),
        extractor,
        processor,
        sample_rate=16000,
        clip_samples=24000,
        device=torch.device("cpu"),
        min_rms=1e-4,
        input_target_rms=0.02,
        input_max_gain=5.0,
    )

    detector.push(torch.ones(24000, dtype=torch.float32) * 0.002, timestamp_ms=0)

    assert extractor.rms > 0.009
    assert extractor.rms < 0.011


def test_frontend_streaming_detector_wake_logit_bias_raises_wake_score():
    class NeutralModel(torch.nn.Module):
        def forward(self, features):
            return torch.tensor([[0.0, 0.0, 0.0]])

    class ZeroExtractor:
        def __call__(self, waveform):
            return torch.zeros(1, 1, 40, 76)

    waveform = torch.ones(1280, dtype=torch.float32) * 0.01
    processor = WakewordPostProcessor(threshold=0.99, smoothing_window=1, min_consecutive_hits=1)
    baseline = StreamingWakewordDetector(
        NeutralModel(),
        ZeroExtractor(),
        processor,
        sample_rate=16000,
        clip_samples=24000,
        device=torch.device("cpu"),
    )
    _trigger, baseline_score, _state = baseline.push(waveform, timestamp_ms=0)

    biased_processor = WakewordPostProcessor(threshold=0.99, smoothing_window=1, min_consecutive_hits=1)
    biased = StreamingWakewordDetector(
        NeutralModel(),
        ZeroExtractor(),
        biased_processor,
        sample_rate=16000,
        clip_samples=24000,
        device=torch.device("cpu"),
        wake_logit_bias=0.5,
    )
    _trigger, biased_score, _state = biased.push(waveform, timestamp_ms=0)

    assert biased_score > baseline_score


def test_verify_frontend_candidate_rejects_non_target_transcript(tmp_path: Path):
    class FakeTranscriber:
        def transcribe(self, wav_path: Path):
            return {"text": "打开灯", "confidence": 0.9, "elapsed_ms": 30.0}

    accepted, payload = verify_frontend_candidate(
        score=0.82,
        waveform=torch.zeros(16000),
        sample_rate=16000,
        transcriber=FakeTranscriber(),
        matcher=TargetPronunciationMatcher.default(),
        timeout_ms=600,
        high_confidence_score=1.1,
        tmp_dir=tmp_path,
    )

    assert accepted is False
    assert payload["reason"] == "no_target_match"
    assert payload["transcript_or_label"] == "打开灯"


def test_verify_frontend_candidate_rejects_primary_prompt_echo(tmp_path: Path):
    class PromptEchoTranscriber:
        def transcribe(self, wav_path: Path):
            return {
                "text": "The wake word is Luna or Loona.",
                "confidence": 0.9,
                "elapsed_ms": 30.0,
            }

    accepted, payload = verify_frontend_candidate(
        score=0.82,
        waveform=torch.zeros(16000),
        sample_rate=16000,
        transcriber=PromptEchoTranscriber(),
        matcher=TargetPronunciationMatcher.default(),
        timeout_ms=600,
        high_confidence_score=1.1,
        tmp_dir=tmp_path,
    )

    assert accepted is False
    assert payload["reason"] == "prompt_echo"


def test_verify_frontend_candidate_accepts_short_weak_vad_fallback(tmp_path: Path):
    class EmptyPrimaryTranscriber:
        def transcribe(self, wav_path: Path):
            return {"text": "", "confidence": 0.0, "elapsed_ms": 30.0}

    class NoVadFallbackTranscriber:
        def transcribe(self, wav_path: Path):
            return {"text": "Luna.", "confidence": 0.8, "elapsed_ms": 80.0}

    accepted, payload = verify_frontend_candidate(
        score=0.82,
        waveform=torch.zeros(16000),
        sample_rate=16000,
        transcriber=EmptyPrimaryTranscriber(),
        matcher=TargetPronunciationMatcher.default(),
        timeout_ms=600,
        high_confidence_score=1.1,
        tmp_dir=tmp_path,
        fallback_transcriber=NoVadFallbackTranscriber(),
    )

    assert accepted is True
    assert payload["reason"] == "target_match"
    assert payload["transcript_or_label"] == "Luna."
    assert payload["fallback_used"] is True


def test_verify_frontend_candidate_rejects_fallback_prompt_echo(tmp_path: Path):
    class EmptyPrimaryTranscriber:
        def transcribe(self, wav_path: Path):
            return {"text": "", "confidence": 0.0, "elapsed_ms": 30.0}

    class PromptEchoFallbackTranscriber:
        def transcribe(self, wav_path: Path):
            return {"text": "The wake word is Luna or Loona.", "confidence": 0.8, "elapsed_ms": 80.0}

    accepted, payload = verify_frontend_candidate(
        score=0.82,
        waveform=torch.zeros(16000),
        sample_rate=16000,
        transcriber=EmptyPrimaryTranscriber(),
        matcher=TargetPronunciationMatcher.default(),
        timeout_ms=600,
        high_confidence_score=1.1,
        tmp_dir=tmp_path,
        fallback_transcriber=PromptEchoFallbackTranscriber(),
    )

    assert accepted is False
    assert payload["reason"] == "prompt_echo"
