from pathlib import Path

from wakeword.asr_verifier import (
    TargetPronunciationMatcher,
    VerifierResult,
    looks_like_prompt_echo,
    verify_candidate,
)


class FakeTranscriber:
    def __init__(self, transcript: str, confidence: float = 0.91, elapsed_ms: float = 80.0) -> None:
        self.transcript = transcript
        self.confidence = confidence
        self.elapsed_ms = elapsed_ms
        self.calls = 0

    def transcribe(self, wav_path: Path) -> dict:
        self.calls += 1
        return {
            "text": self.transcript,
            "confidence": self.confidence,
            "model": "fake-asr",
            "elapsed_ms": self.elapsed_ms,
        }


def test_target_pronunciation_matcher_accepts_loona_variants():
    matcher = TargetPronunciationMatcher.from_csv("loona,luna,runa,lona,露娜,鲁娜,路娜,卢娜,璐娜")

    for text in ["Runa", "Luna.", "Loona", "hey loona", "hi luna", "露娜", "鲁娜", "路娜", "卢娜", "璐娜"]:
        assert matcher.matches(text)

    for text in ["打开客厅灯", "please say Luna", "露娜过来", "I talked about lunar calendar today"]:
        assert not matcher.matches(text)


def test_target_pronunciation_matcher_strict_mode_rejects_polite_prefixes():
    matcher = TargetPronunciationMatcher.default()

    assert matcher.matches_target_dominant("Luna.", strict=True)
    assert matcher.matches_target_dominant("露娜", strict=True)
    assert not matcher.matches_target_dominant("hey loona", strict=True)
    assert not matcher.matches_target_dominant("hi luna", strict=True)


def test_prompt_echo_detection_rejects_instruction_like_asr():
    for text in [
        "The wake word is Luna or Loona.",
        "The wake word is Luna and Loona.",
        "Luna or Loona",
        "Luna and Loona",
    ]:
        assert looks_like_prompt_echo(text)


def test_verify_candidate_bypasses_asr_for_high_confidence_score(tmp_path: Path):
    transcriber = FakeTranscriber("打开客厅灯")

    result = verify_candidate(
        score=0.98,
        clip_path=tmp_path / "candidate.wav",
        transcriber=transcriber,
        matcher=TargetPronunciationMatcher.default(),
        high_confidence_score=0.97,
        timeout_ms=400,
    )

    assert result == VerifierResult(
        accepted=True,
        score=0.98,
        transcript_or_label="high_confidence_kws",
        reason="high_confidence_bypass",
        latency_ms=0.0,
    )
    assert transcriber.calls == 0


def test_verify_candidate_accepts_target_asr_and_rejects_timeout(tmp_path: Path):
    matcher = TargetPronunciationMatcher.default()

    accepted = verify_candidate(
        score=0.72,
        clip_path=tmp_path / "candidate.wav",
        transcriber=FakeTranscriber("Luna.", elapsed_ms=120.0),
        matcher=matcher,
        high_confidence_score=0.97,
        timeout_ms=400,
    )
    timed_out = verify_candidate(
        score=0.72,
        clip_path=tmp_path / "candidate.wav",
        transcriber=FakeTranscriber("Luna.", elapsed_ms=450.0),
        matcher=matcher,
        high_confidence_score=0.97,
        timeout_ms=400,
    )

    assert accepted.accepted is True
    assert accepted.transcript_or_label == "Luna."
    assert accepted.reason == "target_match"
    assert timed_out.accepted is False
    assert timed_out.reason == "timeout"


def test_verify_candidate_rejects_prompt_echo_and_long_target_leakage(tmp_path: Path):
    matcher = TargetPronunciationMatcher.default()

    prompt_echo = verify_candidate(
        score=0.72,
        clip_path=tmp_path / "candidate.wav",
        transcriber=FakeTranscriber("The wake word is Luna or Loona.", elapsed_ms=120.0),
        matcher=matcher,
        high_confidence_score=0.97,
        timeout_ms=400,
    )
    long_leakage = verify_candidate(
        score=0.72,
        clip_path=tmp_path / "candidate.wav",
        transcriber=FakeTranscriber("I talked about lunar calendar today", elapsed_ms=120.0),
        matcher=matcher,
        high_confidence_score=0.97,
        timeout_ms=400,
    )

    assert prompt_echo.accepted is False
    assert prompt_echo.reason == "prompt_echo"
    assert long_leakage.accepted is False
    assert long_leakage.reason == "no_target_match"


def test_verify_candidate_uses_strict_target_dominance_when_requested(tmp_path: Path):
    matcher = TargetPronunciationMatcher.default()

    non_strict = verify_candidate(
        score=0.72,
        clip_path=tmp_path / "candidate.wav",
        transcriber=FakeTranscriber("hey loona", elapsed_ms=120.0),
        matcher=matcher,
        high_confidence_score=0.97,
        timeout_ms=400,
    )
    strict = verify_candidate(
        score=0.72,
        clip_path=tmp_path / "candidate.wav",
        transcriber=FakeTranscriber("hey loona", elapsed_ms=120.0),
        matcher=matcher,
        high_confidence_score=0.97,
        timeout_ms=400,
        strict_target_match=True,
    )

    assert non_strict.accepted is True
    assert strict.accepted is False
    assert strict.reason == "strict_target_not_dominant"
