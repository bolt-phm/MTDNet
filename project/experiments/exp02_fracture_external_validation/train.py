from __future__ import annotations

import argparse

from _bootstrap import add_project_src_to_path

add_project_src_to_path()

from apg_mtdnet.apps.train import train_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fracture external validation training.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train_from_config(args.config)


if __name__ == "__main__":
    main()
