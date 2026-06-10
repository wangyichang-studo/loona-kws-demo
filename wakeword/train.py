from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch import nn

from wakeword.dataset import LABEL_TO_ID, WakewordDataset, create_dataloader
from wakeword.features import LogMelExtractor
from wakeword.utils import build_model, copy_config, load_checkpoint, load_config, resolve_device, save_json, set_seed


def _class_weight_tensor(config: dict, device: torch.device) -> torch.Tensor:
    weights = config.get("training", {}).get("class_weights", {})
    values = [float(weights.get(label, 1.0)) for label in LABEL_TO_ID]
    return torch.tensor(values, dtype=torch.float32, device=device)


def _metrics(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict[str, float]:
    preds = logits.argmax(dim=1)
    correct = (preds == labels).sum().item()
    total = max(labels.numel(), 1)
    per_class_f1 = []
    for class_id in range(num_classes):
        tp = ((preds == class_id) & (labels == class_id)).sum().item()
        fp = ((preds == class_id) & (labels != class_id)).sum().item()
        fn = ((preds != class_id) & (labels == class_id)).sum().item()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        per_class_f1.append(2 * precision * recall / max(precision + recall, 1e-8))
    wake_id = LABEL_TO_ID["wake"]
    wake_tp = ((preds == wake_id) & (labels == wake_id)).sum().item()
    wake_fp = ((preds == wake_id) & (labels != wake_id)).sum().item()
    wake_fn = ((preds != wake_id) & (labels == wake_id)).sum().item()
    return {
        "acc": correct / total,
        "wake_recall": wake_tp / max(wake_tp + wake_fn, 1),
        "wake_precision": wake_tp / max(wake_tp + wake_fp, 1),
        "macro_f1": sum(per_class_f1) / len(per_class_f1),
    }


def _build_extractor(config: dict, device: torch.device) -> LogMelExtractor:
    feature_config = config["features"]
    return LogMelExtractor(
        sample_rate=int(config["audio"].get("sample_rate", 16000)),
        n_mels=int(feature_config.get("n_mels", 40)),
        window_ms=int(feature_config.get("window_ms", 30)),
        hop_ms=int(feature_config.get("hop_ms", 20)),
        f_min=float(feature_config.get("f_min", 20)),
        f_max=float(feature_config.get("f_max", 7600)),
        normalize=bool(feature_config.get("normalize", True)),
    ).to(device)


def _prepare_features(
    batch: torch.Tensor,
    device: torch.device,
    extractor: LogMelExtractor | None = None,
    specaugment=None,
) -> torch.Tensor:
    batch = batch.to(device)
    if extractor is None:
        return batch
    features = extractor(batch)
    if specaugment is not None:
        features = specaugment(features)
    return features


def evaluate(
    model,
    loader,
    criterion,
    device,
    num_classes: int,
    extractor: LogMelExtractor | None = None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch, labels, _metadata in loader:
            features = _prepare_features(batch, device, extractor=extractor)
            labels = labels.to(device)
            logits = model(features)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.numel()
            total_items += labels.numel()
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
    if not all_logits:
        return {"loss": 0.0, "acc": 0.0, "wake_recall": 0.0, "wake_precision": 0.0, "macro_f1": 0.0}
    metrics = _metrics(torch.cat(all_logits), torch.cat(all_labels), num_classes)
    metrics["loss"] = total_loss / max(total_items, 1)
    return metrics


def train(
    config_path: str | Path,
    resume: str | Path | None = None,
    overrides: dict | None = None,
    resume_model_only: bool = False,
) -> dict:
    config = load_config(config_path)
    overrides = overrides or {}
    if "epochs" in overrides and overrides["epochs"] is not None:
        config.setdefault("training", {})["epochs"] = overrides["epochs"]
    if "batch_size" in overrides and overrides["batch_size"] is not None:
        config.setdefault("training", {})["batch_size"] = overrides["batch_size"]
    if "device" in overrides and overrides["device"] is not None:
        config.setdefault("training", {})["device"] = overrides["device"]
    set_seed(int(config.get("project", {}).get("seed", 42)))
    paths = config["paths"]
    training = config["training"]
    checkpoint_dir = Path(paths["checkpoint_dir"])
    report_dir = Path(paths["report_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    copy_config(config_path, checkpoint_dir)

    device = resolve_device(config.get("training", {}).get("device", "auto"))
    aug_config = dict(config.get("augmentation", {}))
    aug_config["noise_dir"] = paths.get("noise_dir", "")
    batch_feature_extraction = bool(training.get("batch_feature_extraction", False))
    train_dataset = WakewordDataset(
        paths["train_manifest"],
        config["audio"],
        config["features"],
        aug_config,
        train=True,
        return_waveform=batch_feature_extraction,
    )
    val_dataset = WakewordDataset(
        paths["val_manifest"],
        config["audio"],
        config["features"],
        train=False,
        return_waveform=batch_feature_extraction,
    )
    torch_num_threads = int(training.get("torch_num_threads", 0) or 0)
    if torch_num_threads > 0:
        torch.set_num_threads(torch_num_threads)
    batch_extractor = _build_extractor(config, device) if batch_feature_extraction else None
    train_loader = create_dataloader(
        train_dataset,
        batch_size=int(training.get("batch_size", 64)),
        shuffle=True,
        num_workers=int(training.get("num_workers", 0)),
        weighted_sampler=bool(training.get("weighted_sampler", True)),
    )
    val_loader = create_dataloader(
        val_dataset,
        batch_size=int(training.get("batch_size", 64)),
        shuffle=False,
        num_workers=int(training.get("num_workers", 0)),
    )

    model = build_model(config).to(device)
    num_classes = int(config["model"].get("num_classes", 3))
    criterion = nn.CrossEntropyLoss(weight=_class_weight_tensor(config, device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("lr", 0.001)),
        weight_decay=float(training.get("weight_decay", 0.0001)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2)
    start_epoch = 1
    best_loss = float("inf")
    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"
    if resume:
        checkpoint = load_checkpoint(model, resume, device)
        if not resume_model_only:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            best_loss = float(checkpoint.get("best_val_loss", best_loss))

    log_path = report_dir / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["epoch", "train_loss", "val_loss", "val_acc", "val_wake_recall", "lr"],
        )
        writer.writeheader()
        handle.flush()
        patience = int(training.get("early_stopping_patience", 8))
        log_every_batches = int(training.get("log_every_batches", 0) or 0)
        max_train_batches = int(training.get("max_train_batches_per_epoch", 0) or 0)
        total_batches = len(train_loader)
        stale_epochs = 0
        for epoch in range(start_epoch, int(training.get("epochs", 50)) + 1):
            model.train()
            total_loss = 0.0
            total_items = 0
            for batch_index, (batch, labels, _metadata) in enumerate(train_loader, start=1):
                features = _prepare_features(
                    batch,
                    device,
                    extractor=batch_extractor,
                    specaugment=train_dataset.specaugment if batch_feature_extraction else None,
                )
                labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * labels.numel()
                total_items += labels.numel()
                if log_every_batches and batch_index % log_every_batches == 0:
                    running_loss = total_loss / max(total_items, 1)
                    print(
                        f"epoch={epoch} batch={batch_index}/{total_batches} "
                        f"running_loss={running_loss:.4f}",
                        flush=True,
                    )
                if max_train_batches and batch_index >= max_train_batches:
                    break
            train_loss = total_loss / max(total_items, 1)
            val = evaluate(model, val_loader, criterion, device, num_classes, extractor=batch_extractor)
            scheduler.step(val["loss"])
            lr = optimizer.param_groups[0]["lr"]
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val["loss"],
                    "val_acc": val["acc"],
                    "val_wake_recall": val["wake_recall"],
                    "lr": lr,
                }
            )
            handle.flush()
            checkpoint = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": config,
                "best_val_loss": min(best_loss, val["loss"]),
            }
            torch.save(checkpoint, last_path)
            if val["loss"] < best_loss:
                best_loss = val["loss"]
                stale_epochs = 0
                torch.save(checkpoint, best_path)
            else:
                stale_epochs += 1
            print(
                f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val['loss']:.4f} "
                f"val_acc={val['acc']:.3f} wake_recall={val['wake_recall']:.3f} lr={lr:.6f}"
            )
            if stale_epochs >= patience:
                break

    summary = {
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_val_loss": best_loss,
        "device": str(device),
        "num_train": len(train_dataset),
        "num_val": len(val_dataset),
    }
    save_json(report_dir / "train_summary.json", summary)
    print(f"best_checkpoint={best_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--resume")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    train(
        args.config,
        resume=args.resume,
        overrides={"epochs": args.epochs, "batch_size": args.batch_size, "device": args.device},
    )


if __name__ == "__main__":
    main()
