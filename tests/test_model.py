import torch

from wakeword.models.dscnn import DSCNN


def test_dscnn_forward_returns_class_logits():
    model = DSCNN(num_classes=3, width_multiplier=0.5, dropout=0.0)
    batch = torch.randn(2, 1, 40, 76)

    logits = model(batch)

    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()


def test_dscnn_avgmax_pooling_forward_returns_class_logits():
    model = DSCNN(num_classes=3, width_multiplier=0.5, dropout=0.0, pooling="avgmax")
    batch = torch.randn(2, 1, 40, 76)

    logits = model(batch)

    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()
