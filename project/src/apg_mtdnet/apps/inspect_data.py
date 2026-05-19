from __future__ import annotations

import json

from apg_mtdnet.data import build_dataloaders
from apg_mtdnet.utils import load_config


def inspect_from_config(config_path: str) -> None:
    cfg = load_config(config_path)
    loaders, meta = build_dataloaders(cfg)
    print(json.dumps(meta, ensure_ascii=False, indent=2)[:4000])
    for split, loader in loaders.items():
        print(f"{split}: samples={len(loader.dataset)} batches={len(loader)}")
        if len(loader.dataset):
            x, y = next(iter(loader))
            print(f"  batch_x={tuple(x.shape)} batch_y={tuple(y.shape)} labels={sorted(set(y.tolist()))[:20]}")
