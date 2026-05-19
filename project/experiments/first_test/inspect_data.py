from __future__ import annotations

import argparse
import json

from _bootstrap import add_project_src_to_path

add_project_src_to_path()

from apg_mtdnet.data import build_dataloaders
from apg_mtdnet.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect first-test dataloaders.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    loaders, meta = build_dataloaders(cfg)
    print(json.dumps(meta, ensure_ascii=False, indent=2)[:4000])
    for split, loader in loaders.items():
        print(f"{split}: samples={len(loader.dataset)} batches={len(loader)}")
        if len(loader.dataset):
            x, y = next(iter(loader))
            print(f"  batch_x={tuple(x.shape)} batch_y={tuple(y.shape)} labels={sorted(set(y.tolist()))[:20]}")


if __name__ == "__main__":
    main()
