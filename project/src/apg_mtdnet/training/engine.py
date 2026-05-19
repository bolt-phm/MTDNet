from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from .metrics import classification_metrics, confusion_matrix


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: GradScaler | None = None,
    amp: bool = False,
) -> dict:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    sample_count = 0
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                assert optimizer is not None
                if scaler is not None and amp and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        batch_size = int(y.shape[0])
        loss_sum += float(loss.detach().cpu()) * batch_size
        sample_count += batch_size
        pred = torch.argmax(logits.detach().cpu(), dim=1)
        cm += confusion_matrix(pred, y.detach().cpu(), num_classes)

    metrics = classification_metrics(cm)
    metrics["loss"] = loss_sum / max(sample_count, 1)
    metrics["samples"] = sample_count
    metrics["confusion_matrix"] = cm.tolist()
    return metrics


def fit(model: nn.Module, loaders: dict[str, DataLoader], cfg: dict, run_dir: Path) -> list[dict]:
    train_cfg = cfg["train"]
    device_name = train_cfg.get("device", "cuda")
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    amp = bool(train_cfg.get("amp", False))
    scaler = GradScaler(device="cuda", enabled=amp and device.type == "cuda")

    num_classes = int(cfg["model"]["num_classes"])
    history: list[dict] = []
    best_val = -1.0

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        record = {"epoch": epoch}
        record["train"] = _run_epoch(model, loaders["train"], criterion, device, num_classes, optimizer, scaler, amp)
        for split in ["val", "test"]:
            if split in loaders and len(loaders[split].dataset) > 0:
                record[split] = _run_epoch(model, loaders[split], criterion, device, num_classes, None, None, amp)
        history.append(record)

        val_score = record.get("val", record["train"])["macro_f1"]
        if val_score > best_val:
            best_val = val_score
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "best_val_macro_f1": best_val}, run_dir / "best.pt")

        (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"epoch={epoch} "
            f"train_loss={record['train']['loss']:.4f} "
            f"train_f1={record['train']['macro_f1']:.4f} "
            f"val_f1={record.get('val', {}).get('macro_f1', 0.0):.4f}"
        )

    return history
