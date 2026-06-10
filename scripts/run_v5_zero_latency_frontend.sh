#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

.venv/bin/python scripts/frontend_demo.py \
  --runtime_version V5-zero-latency-kws-only \
  --config configs/baseline.yaml \
  --checkpoint models/checkpoints/v4_short_recovery_micro_20260601_165000/best.pt \
  --threshold 0.85 \
  --wake_logit_bias 1.55 \
  --input_target_rms 0.035 \
  --input_max_gain 18 \
  --frontend_cooldown_ms 1200 \
  --short_candidate_threshold 0.18 \
  --short_candidate_cooldown_ms 1200 \
  --enable_short_audio_branch \
  --short_audio_window_ms 820 \
  --short_audio_target_rms 0.035 \
  --short_audio_max_gain 18 \
  --short_min_base_score 0.060 \
  --short_max_boost 0.28 \
  --enable_asr_verifier \
  --disable_asr_vad_fallback \
  --asr_model tiny \
  --asr_device cpu \
  --asr_compute_type int8 \
  --asr_language en \
  --asr_initial_prompt "The wake word is Luna or Loona." \
  --asr_timeout_ms 2500 \
  --asr_high_confidence_score 1.1 \
  --recording_dir data/recordings/frontend_demo \
  --host 127.0.0.1 \
  --port 7860
