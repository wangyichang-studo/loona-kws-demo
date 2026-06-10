from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class WakewordPostProcessor:
    threshold: float = 0.65
    smoothing_window: int = 5
    min_consecutive_hits: int = 3
    cooldown_ms: int = 2000
    _scores: deque[float] = field(init=False)
    _consecutive_hits: int = field(default=0, init=False)
    _last_trigger_ms: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.smoothing_window < 1:
            raise ValueError("smoothing_window must be >= 1")
        if self.min_consecutive_hits < 1:
            raise ValueError("min_consecutive_hits must be >= 1")
        self._scores = deque(maxlen=self.smoothing_window)

    def reset(self) -> None:
        self._scores.clear()
        self._consecutive_hits = 0
        self._last_trigger_ms = None

    def mark_trigger(self, timestamp_ms: int) -> None:
        self._last_trigger_ms = int(timestamp_ms)
        self._consecutive_hits = 0

    def update(self, score: float, timestamp_ms: int) -> tuple[bool, float, dict]:
        score = float(score)
        self._scores.append(score)
        smoothed = sum(self._scores) / len(self._scores)
        if smoothed >= self.threshold:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0

        in_cooldown = (
            self._last_trigger_ms is not None
            and timestamp_ms - self._last_trigger_ms < self.cooldown_ms
        )
        trigger = self._consecutive_hits >= self.min_consecutive_hits and not in_cooldown
        if trigger:
            self._last_trigger_ms = timestamp_ms
            self._consecutive_hits = 0

        state = {
            "consecutive_hits": self._consecutive_hits,
            "last_trigger_ms": self._last_trigger_ms,
            "in_cooldown": in_cooldown,
            "threshold": self.threshold,
        }
        return trigger, smoothed, state
