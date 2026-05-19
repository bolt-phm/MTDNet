from __future__ import annotations

from torch import nn

from .resnet1d import ResNet1D


def build_model(cfg: dict) -> nn.Module:
    model_cfg = cfg["model"]
    name = model_cfg["name"]
    if name == "resnet1d":
        return ResNet1D(
            in_channels=int(model_cfg.get("in_channels", 1)),
            num_classes=int(model_cfg["num_classes"]),
            base_channels=int(model_cfg.get("base_channels", 32)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    raise ValueError(f"Unsupported model: {name}")
