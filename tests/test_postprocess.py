from wakeword.postprocess import WakewordPostProcessor


def test_single_high_score_does_not_trigger():
    processor = WakewordPostProcessor(
        threshold=0.5,
        smoothing_window=1,
        min_consecutive_hits=2,
        cooldown_ms=1000,
    )

    trigger, score, state = processor.update(0.9, timestamp_ms=0)

    assert trigger is False
    assert score == 0.9
    assert state["consecutive_hits"] == 1


def test_consecutive_high_scores_trigger_once():
    processor = WakewordPostProcessor(
        threshold=0.5,
        smoothing_window=1,
        min_consecutive_hits=2,
        cooldown_ms=1000,
    )

    first = processor.update(0.8, timestamp_ms=0)
    second = processor.update(0.9, timestamp_ms=80)

    assert first[0] is False
    assert second[0] is True
    assert second[2]["last_trigger_ms"] == 80


def test_cooldown_blocks_repeated_trigger():
    processor = WakewordPostProcessor(
        threshold=0.5,
        smoothing_window=1,
        min_consecutive_hits=1,
        cooldown_ms=1000,
    )

    first = processor.update(0.9, timestamp_ms=0)
    second = processor.update(0.9, timestamp_ms=500)
    third = processor.update(0.9, timestamp_ms=1200)

    assert first[0] is True
    assert second[0] is False
    assert third[0] is True


def test_mark_trigger_starts_cooldown_for_external_verifier_acceptance():
    processor = WakewordPostProcessor(
        threshold=0.5,
        smoothing_window=1,
        min_consecutive_hits=1,
        cooldown_ms=1000,
    )

    processor.mark_trigger(timestamp_ms=100)
    trigger, _score, state = processor.update(0.9, timestamp_ms=500)

    assert trigger is False
    assert state["in_cooldown"] is True
    assert state["last_trigger_ms"] == 100


def test_higher_threshold_prevents_trigger():
    processor = WakewordPostProcessor(
        threshold=0.95,
        smoothing_window=2,
        min_consecutive_hits=2,
        cooldown_ms=1000,
    )

    processor.update(0.9, timestamp_ms=0)
    trigger, score, state = processor.update(0.9, timestamp_ms=80)

    assert trigger is False
    assert score == 0.9
    assert state["consecutive_hits"] == 0
