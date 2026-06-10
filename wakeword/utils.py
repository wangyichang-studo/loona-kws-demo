from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from wakeword.models.dscnn import DSCNN
from wakeword.features import LogMelExtractor


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str = "auto") -> torch.device:
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(value)


def build_model(config: dict[str, Any]) -> torch.nn.Module:
    model_config = config.get("model", config)
    model_type = model_config.get("type", "dscnn")
    if model_type != "dscnn":
        raise ValueError(f"Unsupported model type {model_type!r}; only 'dscnn' is implemented")
    return DSCNN(
        num_classes=int(model_config.get("num_classes", 3)),
        width_multiplier=float(model_config.get("width_multiplier", 1.0)),
        dropout=float(model_config.get("dropout", 0.1)),
        pooling=str(model_config.get("pooling", "avg")),
    )


def build_extractor(config: dict[str, Any]) -> LogMelExtractor:
    feature_config = dict(config["features"])
    feature_type = feature_config.pop("type", "log_mel")
    if feature_type != "log_mel":
        raise ValueError(f"Unsupported feature type {feature_type!r}; only 'log_mel' is implemented")
    return LogMelExtractor(
        sample_rate=int(config["audio"].get("sample_rate", 16000)),
        n_mels=int(feature_config.get("n_mels", 40)),
        window_ms=int(feature_config.get("window_ms", 30)),
        hop_ms=int(feature_config.get("hop_ms", 20)),
        f_min=float(feature_config.get("f_min", 20)),
        f_max=float(feature_config.get("f_max", 7600)),
        normalize=bool(feature_config.get("normalize", True)),
    )


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path, device: torch.device) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint["model_state"] if "model_state" in checkpoint else checkpoint
    model_keys = set(model.state_dict().keys())
    if any(key.startswith("net.") for key in state) and any(key.startswith("features.") for key in model_keys):
        migrated = {}
        for key, value in state.items():
            if key.startswith("net.0."):
                migrated["features.0." + key.removeprefix("net.0.")] = value
            elif key.startswith("net.1."):
                migrated["features.1." + key.removeprefix("net.1.")] = value
            elif key.startswith("net.3."):
                migrated["features.3." + key.removeprefix("net.3.")] = value
            elif key.startswith("net.4."):
                migrated["features.4." + key.removeprefix("net.4.")] = value
            elif key.startswith("net.5."):
                migrated["features.5." + key.removeprefix("net.5.")] = value
            elif key.startswith("net.8."):
                migrated["classifier." + key.removeprefix("net.8.")] = value
            else:
                migrated[key] = value
        state = migrated
    model.load_state_dict(state)
    return checkpoint


def copy_config(config_path: str | Path, destination_dir: str | Path) -> Path:
    source = Path(config_path)
    destination = Path(destination_dir) / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return destination
