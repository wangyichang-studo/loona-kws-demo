# V5 Zero-Latency KWS-Only Release

## Version

- Runtime version: `V5-zero-latency-kws-only`
- Wake word: Loona
- Model checkpoint: `models/checkpoints/v4_short_recovery_micro_20260601_165000/best.pt`
- Frontend: `scripts/frontend_demo.py` + `web_demo/`
- Denoise: not enabled. This public release is wake-word detection only.

## Runtime Parameters

These are the parameters used by the public frontend command:

```text
threshold:                  0.85
short_candidate_threshold:  0.18
input_target_rms:           0.035
input_max_gain:             18
wake_logit_bias:            1.55
short_audio_window_ms:      820
short_audio_target_rms:     0.035
short_audio_max_gain:       18
short_min_base_score:       0.060
short_max_boost:            0.28
frontend_cooldown_ms:       1200
asr_high_confidence_score:  1.1
asr_vad_fallback:           disabled
```

## What V5 Changes

V5 keeps the latest trained KWS model and sensitivity parameters, then reduces false wakes with zero added ASR latency:

- accepts only target-dominant ASR outputs such as `Luna`, `Loona`, `Runa`, and Chinese target variants;
- rejects ASR prompt echo such as `The wake word is Luna or Loona`;
- rejects long conversational transcripts that merely contain target-like substrings;
- tracks repeated non-target ASR rejections in a 30 second window and enters a stricter text-verification mode for 60 seconds.

V5 does not add a second ASR pass and does not enable denoising.

## Selected Training And Evaluation Summary

The latest public checkpoint comes from the `v4_short_recovery_micro_20260601_165000` boundary-recovery run.

Relevant local summary sources:

- `reports/v4_short_recovery_micro_20260601_165000/boundary_recovery_summary.json`
- `reports/full_retrain_wake_recover_stage05000_20260529_112844/full_retrain_summary.json`

Selected previously recorded metrics from the full retrain summary at threshold `0.80`:

```text
short positive wake_rate:       99.78%
long positive postprocess rate: 98.90%
long negative FAR/hour:         0.0
TTS heldout FAR/hour:           0.0
frontend hard negative triggers: 1
```

The V5 frontend should be evaluated separately because its false-wake reduction is a runtime verifier change around the model, not a retrained checkpoint.

## Privacy Notes

Raw recordings, verifier temp clips, downloaded datasets, manifests, and full generated report folders are intentionally excluded from this public repository. Only this textual summary and the small public model checkpoint are included.
