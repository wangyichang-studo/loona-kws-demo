from scripts.eval_asr_verifier import collapse_candidate_events, parse_thresholds


def test_parse_thresholds_accepts_comma_separated_values():
    assert parse_thresholds("0.65,0.70,0.80") == [0.65, 0.7, 0.8]


def test_collapse_candidate_events_keeps_best_window_per_cooldown():
    rows = [
        {"time_sec": 0.0, "score": 0.66, "start_sample": 0},
        {"time_sec": 0.08, "score": 0.74, "start_sample": 1280},
        {"time_sec": 1.5, "score": 0.82, "start_sample": 24000},
        {"time_sec": 2.2, "score": 0.71, "start_sample": 35200},
    ]

    events = collapse_candidate_events(rows, threshold=0.65, cooldown_ms=2000)

    assert events == [
        {"time_sec": 0.08, "score": 0.74, "start_sample": 1280},
        {"time_sec": 2.2, "score": 0.71, "start_sample": 35200},
    ]
