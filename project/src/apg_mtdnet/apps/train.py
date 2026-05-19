from __future__ import annotations

import json
from pathlib import Path

from apg_mtdnet.data import build_dataloaders
from apg_mtdnet.models import build_model
from apg_mtdnet.training import fit
from apg_mtdnet.training.seed import seed_everything
from apg_mtdnet.utils.config import load_config, save_config


def train_from_config(config_path: str) -> None:
    cfg = load_config(config_path)
    seed_everything(int(cfg["train"]["seed"]))
    run_dir = Path(cfg["output"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir)

    loaders, meta = build_dataloaders(cfg)
    (run_dir / "data_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    model = build_model(cfg)
    fit(model, loaders, cfg, run_dir)
    print(f"[DONE] run_dir={run_dir}")
