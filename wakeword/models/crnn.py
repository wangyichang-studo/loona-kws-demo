from __future__ import annotations

from torch import nn


class CRNN(nn.Module):
    """Small CRNN placeholder for future experiments.

    The first supported baseline for this demo is DS-CNN. This class exists so
    config/model selection can reject CRNN explicitly instead of failing by
    import error.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        raise NotImplementedError("CRNN is reserved for a later iteration; use model.type=dscnn")
