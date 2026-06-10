import torch

from wakeword.features import LogMelExtractor


def test_log_mel_extractor_returns_batched_channel_first_features():
    extractor = LogMelExtractor(
        sample_rate=16000,
        n_mels=40,
        window_ms=30,
        hop_ms=20,
        f_min=20,
        f_max=7600,
        normalize=True,
    )
    waveform = torch.randn(2, 16000)

    features = extractor(waveform)

    assert features.ndim == 4
    assert features.shape[0] == 2
    assert features.shape[1] == 1
    assert features.shape[2] == 40
    assert features.shape[3] > 0
    assert torch.isfinite(features).all()
