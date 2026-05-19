from __future__ import annotations

import torch


def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for t, p in zip(target.view(-1), pred.view(-1)):
        cm[int(t), int(p)] += 1
    return cm


def classification_metrics(cm: torch.Tensor) -> dict[str, float]:
    cm = cm.float()
    correct = torch.diag(cm).sum()
    total = cm.sum().clamp_min(1.0)
    precision = torch.diag(cm) / cm.sum(dim=0).clamp_min(1.0)
    recall = torch.diag(cm) / cm.sum(dim=1).clamp_min(1.0)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-8)
    return {
        "accuracy": float(correct / total),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
    }
