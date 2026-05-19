from __future__ import annotations

import sys
from pathlib import Path


def add_project_src_to_path() -> Path:
    project_dir = Path(__file__).resolve().parents[2]
    src_dir = project_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return project_dir
