from __future__ import annotations

import argparse
from pathlib import Path

import torch

from wakeword.utils import build_model, load_checkpoint, load_config, resolve_device, save_json


def export_onnx(config_path: str | Path, checkpoint_path: str | Path, out_path: str | Path) -> dict:
    config = load_config(config_path)
    device = resolve_device(config.get("training", {}).get("device", "auto"))
    model = build_model(config).to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    n_mels = int(config["features"].get("n_mels", 40))
    clip_ms = int(config["audio"].get("clip_duration_ms", 1500))
    hop_ms = int(config["features"].get("hop_ms", 20))
    time_frames = clip_ms // hop_ms + 1
    dummy = torch.randn(1, 1, n_mels, time_frames, device=device)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch", 3: "time"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
        external_data=False,
    )

    info = {
        "onnx_path": str(out_path),
        "input_shape": list(dummy.shape),
        "verified_with_onnxruntime": False,
        "max_abs_diff": None,
    }
    try:
        import onnxruntime as ort

        with torch.no_grad():
            torch_logits = model(dummy).detach().cpu().numpy()
        session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        onnx_logits = session.run(None, {"features": dummy.detach().cpu().numpy()})[0]
        info["verified_with_onnxruntime"] = True
        info["max_abs_diff"] = float(abs(torch_logits - onnx_logits).max())
    except Exception as exc:  # pragma: no cover - depends on optional runtime.
        info["onnxruntime_warning"] = str(exc)
    save_json(out_path.parent / "export_info.json", info)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="models/exported/wakeword_dscnn.onnx")
    args = parser.parse_args()
    print(export_onnx(args.config, args.checkpoint, args.out))


if __name__ == "__main__":
    main()
