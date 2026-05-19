from __future__ import annotations

import argparse

from _bootstrap import add_project_src_to_path

add_project_src_to_path()

from apg_mtdnet.apps.inspect_data import inspect_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect fracture external validation dataloaders.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    inspect_from_config(args.config)


if __name__ == "__main__":
    main()
