from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_project_src_to_path

add_project_src_to_path()

from apg_mtdnet.data import build_dataloaders
from apg_mtdnet.models import build_model
from apg_mtdnet.training import fit
from apg_mtdnet.training.seed import seed_everything
from apg_mtdnet.utils.config import load_config, save_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run first-test training.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["train"]["seed"]))
    run_dir = Path(cfg["output"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir)

    loaders, meta = build_dataloaders(cfg)
    (run_dir / "data_meta.json").write_text(__import__("json").dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    model = build_model(cfg)
    fit(model, loaders, cfg, run_dir)
    print(f"[DONE] run_dir={run_dir}")


if __name__ == "__main__":
    main()
