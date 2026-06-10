from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


DEFAULT_TARGET_VARIANTS = (
    "loona",
    "luna",
    "runa",
    "lona",
    "露娜",
    "鲁娜",
    "路娜",
    "卢娜",
    "璐娜",
)

DEFAULT_PINYIN_KEYS = (
    "lu-na",
    "lv-na",
    "lü-na",
    "luo-na",
    "lou-na",
)

PROMPT_ECHO_FRAGMENTS = (
    "wakeword",
    "thewakewordis",
    "lunaorloona",
    "lunaandloona",
)

POLITE_ENGLISH_PREFIXES = ("hey", "hi")


class CandidateTranscriber(Protocol):
    def transcribe(self, wav_path: Path) -> dict:
        ...


@dataclass(frozen=True)
class VerifierResult:
    accepted: bool
    score: float
    transcript_or_label: str
    reason: str
    latency_ms: float


def _normalize_english(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _english_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def looks_like_prompt_echo(text: str) -> bool:
    normalized = _normalize_english(text)
    return any(fragment in normalized for fragment in PROMPT_ECHO_FRAGMENTS)


def _compact_target_text(text: str) -> str:
    return "".join(ch for ch in text.strip() if ch.isalnum())


def _pinyin_key(text: str) -> str:
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return ""
    syllables = [item.lower().replace("v", "ü") for item in lazy_pinyin(text, style=Style.NORMAL, errors="ignore")]
    return "-".join(syllables)


@dataclass(frozen=True)
class TargetPronunciationMatcher:
    variants: tuple[str, ...] = DEFAULT_TARGET_VARIANTS
    pinyin_keys: tuple[str, ...] = DEFAULT_PINYIN_KEYS

    @classmethod
    def default(cls) -> "TargetPronunciationMatcher":
        return cls()

    @classmethod
    def from_csv(cls, text: str) -> "TargetPronunciationMatcher":
        variants = tuple(item.strip() for item in text.split(",") if item.strip())
        return cls(variants=variants or DEFAULT_TARGET_VARIANTS)

    def matches(self, text: str) -> bool:
        return self.matches_target_dominant(text, strict=False)

    def matches_target_dominant(self, text: str, strict: bool = False) -> bool:
        compact = _compact_target_text(text)
        if not compact or looks_like_prompt_echo(text):
            return False

        english_variants = {
            _normalize_english(variant)
            for variant in self.variants
            if variant and all(ord(ch) < 128 for ch in variant)
        }
        tokens = _english_tokens(text)
        if tokens:
            if len(tokens) == 1 and tokens[0] in english_variants:
                return True
            if (
                not strict
                and len(tokens) == 2
                and tokens[0] in POLITE_ENGLISH_PREFIXES
                and tokens[1] in english_variants
            ):
                return True
            return False

        for variant in self.variants:
            if any(ord(ch) > 127 for ch in variant) and compact == variant:
                return True
        pinyin = _pinyin_key(compact)
        return any(key == pinyin for key in self.pinyin_keys)


def verify_candidate(
    *,
    score: float,
    clip_path: str | Path,
    transcriber: CandidateTranscriber,
    matcher: TargetPronunciationMatcher,
    high_confidence_score: float = 0.97,
    timeout_ms: int = 400,
    min_asr_confidence: float = 0.0,
    strict_target_match: bool = False,
) -> VerifierResult:
    score = float(score)
    if score >= float(high_confidence_score):
        return VerifierResult(
            accepted=True,
            score=score,
            transcript_or_label="high_confidence_kws",
            reason="high_confidence_bypass",
            latency_ms=0.0,
        )

    started = time.perf_counter()
    transcript = transcriber.transcribe(Path(clip_path))
    measured_ms = (time.perf_counter() - started) * 1000.0
    latency_ms = float(transcript.get("elapsed_ms") or measured_ms)
    text = str(transcript.get("text") or "").strip()
    confidence = float(transcript.get("confidence") or 0.0)

    if latency_ms > float(timeout_ms):
        return VerifierResult(False, score, text, "timeout", latency_ms)
    if not text:
        return VerifierResult(False, score, text, "empty_transcript", latency_ms)
    if confidence < float(min_asr_confidence):
        return VerifierResult(False, score, text, "low_confidence", latency_ms)
    if looks_like_prompt_echo(text):
        return VerifierResult(False, score, text, "prompt_echo", latency_ms)
    if matcher.matches_target_dominant(text, strict=strict_target_match):
        return VerifierResult(True, score, text, "target_match", latency_ms)
    if strict_target_match and matcher.matches_target_dominant(text, strict=False):
        return VerifierResult(False, score, text, "strict_target_not_dominant", latency_ms)
    return VerifierResult(False, score, text, "no_target_match", latency_ms)
