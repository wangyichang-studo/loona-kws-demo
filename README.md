# Loona KWS Demo

Loona wake-word / keyword-spotting demo built with PyTorch, log-mel features, a small DS-CNN model, and a browser frontend for microphone testing.

## Public Release

- Release: `V5-zero-latency-kws-only`
- Wake word: `loona` / `luna` / `runa` style variants
- Latest bundled KWS model: `models/checkpoints/v4_short_recovery_micro_20260601_165000/best.pt`
- Frontend: `web_demo/` served by `scripts/frontend_demo.py`
- Denoise status: **not enabled** in this release. The frontend status endpoint reports `denoise.enabled=false`.
- Privacy status: raw recordings, training audio, manifests, logs, and generated reports are intentionally ignored and are not part of the public repository.

`V5-zero-latency` is a runtime verifier update around the latest trained KWS checkpoint. It does not retrain the model and does not add a second ASR pass. It tightens ASR text acceptance after a KWS candidate so false wakes from prompt echo or long conversational speech are rejected without adding extra inference latency.

## Runtime Pipeline

```text
16 kHz mono audio
  -> optional weak-audio gain for KWS input
  -> log-mel features
  -> DS-CNN wake probability
  -> short-audio branch candidate score
  -> streaming postprocess
  -> one-pass ASR verifier for candidate text
  -> final wake / reject
```

The V5 frontend keeps the current sensitivity-facing settings:

```text
main threshold:        0.85
short candidate ASR:  0.18
weak audio gain:      x18
Loona wake bias:      +1.55
short window:         820 ms
short base gate:      0.06
short boost cap:      +0.28
cooldown:             1200 ms
```

## Install

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

For the browser demo with ASR verification:

```bash
.venv/bin/python -m pip install "faster-whisper>=1.1"
```

For microphone-only CLI testing:

```bash
.venv/bin/python -m pip install "sounddevice>=0.4"
```

## Run The V5 Frontend

Quick start:

```bash
bash scripts/run_v5_zero_latency_frontend.sh
```

Equivalent explicit command:

```bash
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
```

Open:

```text
http://127.0.0.1:7860/?fresh=v5-zero-latency-kws-only
```

The status line should include:

```text
V5-zero-latency-kws-only · ASR二验 · 严格文本二验 · 连续说话保护
```

## Train And Evaluate

The manifest schema is:

```csv
path,label,speaker_id,environment,device,split,duration_sec
```

Labels are fixed:

```text
wake, unknown, silence
```

Create a manifest:

```bash
.venv/bin/python scripts/make_manifest.py \
  --positive_dir data/raw/positive \
  --negative_dir data/raw/negative \
  --noise_dir data/raw/noise \
  --hard_negative_dir data/raw/hard_negative \
  --out data/manifests/all.csv
```

Split it:

```bash
.venv/bin/python scripts/split_manifest.py \
  --manifest data/manifests/all.csv \
  --train_out data/manifests/train.csv \
  --val_out data/manifests/val.csv \
  --test_positive_out data/manifests/test_positive.csv \
  --long_negative_out data/manifests/long_negative.csv
```

Train:

```bash
.venv/bin/python scripts/train.py --config configs/baseline.yaml
```

Evaluate positive wake rate:

```bash
.venv/bin/python scripts/eval_positive.py \
  --config configs/baseline.yaml \
  --checkpoint models/checkpoints/best.pt \
  --manifest data/manifests/test_positive.csv \
  --threshold 0.85
```

Evaluate false wakes per hour:

```bash
.venv/bin/python scripts/eval_far.py \
  --config configs/baseline.yaml \
  --checkpoint models/checkpoints/best.pt \
  --manifest data/manifests/long_negative.csv \
  --threshold 0.85
```

## Included Result Summaries

Selected result summaries are included under `docs/reports/`. They are text summaries only and do not contain raw audio or private recordings.

## Tests

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest tests -q
```

Core coverage includes audio loading, manifest parsing, log-mel feature shapes, DS-CNN forward shape, postprocess behavior, ASR verifier text matching, frontend candidate logic, and V5 zero-latency false-wake guard behavior.

## Privacy

Do not commit real user recordings, generated manifests, downloaded datasets, training logs, or report artifacts containing local paths or audio-derived private information. The `.gitignore` is configured to keep those files out of the public repository by default.
