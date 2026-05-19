from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np


PROJECT_ROOT = Path(r"F:\APG-Sim2Real-MTDNet")
PROJECT_DIR = PROJECT_ROOT / "project"
SOURCE_LOOSEN = PROJECT_DIR / "datasets" / "raw" / "loosen_real_npy"
PREPARED_FRACTURE = PROJECT_DIR / "datasets" / "processed" / "fracture_binary" / "fracture_binary_w7000_s7000"
OUT_ROOT = PROJECT_DIR / "datasets" / "unified" / "npy"

LOOSEN_DIR = OUT_ROOT / "loosen_real"
REAL_FRACTURE_DIR = OUT_ROOT / "fracture_real"
SIM_FRACTURE_DIR = OUT_ROOT / "fracture_sim"


def natural_case_key(path: Path) -> tuple[int, str]:
    name = path.name.lower()
    if name.startswith("case"):
        try:
            return int(name.replace("case", "")), name
        except ValueError:
            return 999999, name
    return 999999, name


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def array_info(path: Path) -> dict:
    arr = np.load(path, mmap_mode="r")
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "n_samples": 1 if arr.ndim == 1 else int(arr.shape[0]),
        "sample_length": int(arr.shape[-1]) if arr.ndim else 1,
    }


def copy_if_needed(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    shutil.copy2(src, dst)


def write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def copy_real_loosen() -> list[dict]:
    rows: list[dict] = []
    for case_dir in sorted([p for p in SOURCE_LOOSEN.iterdir() if p.is_dir()], key=natural_case_key):
        out_case_dir = LOOSEN_DIR / case_dir.name
        for src in sorted(case_dir.glob("*.npy")):
            dst = out_case_dir / src.name
            copy_if_needed(src, dst)
            info = array_info(dst)
            rows.append(
                {
                    "domain": "loosen_real",
                    "task": "loosen_16class",
                    "class_name": case_dir.name,
                    "semantic_label": case_dir.name,
                    "file": str(dst),
                    "source_file": str(src),
                    "n_samples": info["n_samples"],
                    "sample_length": info["sample_length"],
                    "shape": json.dumps(info["shape"], ensure_ascii=False),
                    "dtype": info["dtype"],
                    "note": "long_raw_recording_use_mmap_and_windowing",
                }
            )
    return rows


def split_prepared_binary(prefix: str, target_dir: Path, domain_name: str) -> list[dict]:
    X_path = PREPARED_FRACTURE / f"{prefix}_X.npy"
    y_path = PREPARED_FRACTURE / f"{prefix}_y.npy"
    metadata_path = PREPARED_FRACTURE / f"{prefix}_metadata.csv"
    summary_path = PREPARED_FRACTURE / f"{prefix}_summary.json"

    X = np.load(X_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    label_names = {0: "No", 1: "Yes"}
    rows: list[dict] = []

    for label_value, label_name in label_names.items():
        idx = np.flatnonzero(np.asarray(y) == label_value)
        class_dir = target_dir / label_name
        ensure_dir(class_dir)
        out_file = class_dir / "samples.npy"

        out = np.lib.format.open_memmap(
            out_file,
            mode="w+",
            dtype=np.float32,
            shape=(int(len(idx)), int(X.shape[1])),
        )
        chunk = 1024
        for start in range(0, len(idx), chunk):
            end = min(start + chunk, len(idx))
            out[start:end] = X[idx[start:end]]
        del out

        rows.append(
            {
                "domain": domain_name,
                "task": "fracture_binary",
                "class_name": label_name,
                "semantic_label": "intact" if label_name == "No" else "fracture",
                "file": str(out_file),
                "source_file": str(X_path),
                "n_samples": int(len(idx)),
                "sample_length": int(X.shape[1]),
                "shape": json.dumps([int(len(idx)), int(X.shape[1])], ensure_ascii=False),
                "dtype": "float32",
                "note": "folder_name_is_label",
            }
        )

    ensure_dir(target_dir)
    if metadata_path.exists():
        shutil.copy2(metadata_path, target_dir / "source_metadata.csv")
    if summary_path.exists():
        shutil.copy2(summary_path, target_dir / "source_summary.json")
    return rows


def write_loader_script() -> None:
    loader = OUT_ROOT / "load_unified_dataset.py"
    loader.write_text(
        r'''from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np


ROOT = Path(__file__).resolve().parent


def _class_key(path: Path) -> tuple[int, str]:
    name = path.name.lower()
    if name.startswith("case"):
        try:
            return int(name.replace("case", "")), name
        except ValueError:
            pass
    return 999999, name


def iter_folder_samples(
    subset: str,
    window_len: int | None = None,
    stride: int | None = None,
    mmap: bool = True,
) -> Iterator[tuple[np.ndarray, str, Path]]:
    """Yield (sample, label_name, source_path).

    subset must be one of:
    - "loosen_real"
    - "fracture_real"
    - "fracture_sim"
    """

    root = ROOT / subset
    stride = stride or window_len
    for class_dir in sorted([p for p in root.iterdir() if p.is_dir()], key=_class_key):
        label_name = class_dir.name
        for npy_path in sorted(class_dir.glob("*.npy")):
            arr = np.load(npy_path, mmap_mode="r" if mmap else None)
            if arr.ndim == 2:
                for i in range(arr.shape[0]):
                    yield np.asarray(arr[i]), label_name, npy_path
            elif arr.ndim == 1 and window_len is not None:
                for start in range(0, arr.shape[0] - window_len + 1, stride):
                    yield np.asarray(arr[start:start + window_len]), label_name, npy_path
            elif arr.ndim == 1:
                yield np.asarray(arr), label_name, npy_path
            else:
                raise ValueError(f"Unsupported array shape {arr.shape} in {npy_path}")


def class_names(subset: str) -> list[str]:
    root = ROOT / subset
    return [p.name for p in sorted([p for p in root.iterdir() if p.is_dir()], key=_class_key)]


def label_map(subset: str) -> dict[str, int]:
    names = class_names(subset)
    if set(names) == {"No", "Yes"}:
        return {"No": 0, "Yes": 1}
    return {name: i for i, name in enumerate(names)}


if __name__ == "__main__":
    for subset in ["loosen_real", "fracture_real", "fracture_sim"]:
        print(subset, class_names(subset), label_map(subset))
''',
        encoding="utf-8",
    )


def write_readme(all_rows: list[dict]) -> None:
    loosen_rows = [r for r in all_rows if r["domain"] == "loosen_real"]
    real_no = next(r for r in all_rows if r["domain"] == "fracture_real" and r["class_name"] == "No")
    real_yes = next(r for r in all_rows if r["domain"] == "fracture_real" and r["class_name"] == "Yes")
    sim_no = next(r for r in all_rows if r["domain"] == "fracture_sim" and r["class_name"] == "No")
    sim_yes = next(r for r in all_rows if r["domain"] == "fracture_sim" and r["class_name"] == "Yes")

    lines = [
        "# Unified NPY Dataset",
        "",
        f"Root: `{OUT_ROOT}`",
        "",
        "## Structure",
        "",
        "```text",
        "npy/",
        "  loosen_real/",
        "    case1/",
        "    ...",
        "    case16/",
        "  fracture_real/",
        "    No/samples.npy",
        "    Yes/samples.npy",
        "  fracture_sim/",
        "    No/samples.npy",
        "    Yes/samples.npy",
        "  dataset_manifest.csv",
        "  dataset_summary.json",
        "  load_unified_dataset.py",
        "```",
        "",
        "## Distribution",
        "",
        f"`loosen_real`: from `project/datasets/raw/loosen_real_npy`, 16 cases, 3 long runs per case, {len(loosen_rows)} `.npy` files. Each run is a 1-D `uint8` sequence with length 240000000.",
        "",
        f"`fracture_real`: from `project/datasets/raw/fracture_real_txt`, organized as `No` and `Yes`. `No/samples.npy` shape is `{real_no['shape']}`; `Yes/samples.npy` shape is `{real_yes['shape']}`. Sample length is 7000 and dtype is float32.",
        "",
        f"`fracture_sim`: from COMSOL long simulation windows. `No/samples.npy` shape is `{sim_no['shape']}`; `Yes/samples.npy` shape is `{sim_yes['shape']}`. Sample length is 7000 and dtype is float32.",
        "",
        "## Labels",
        "",
        "`fracture_real` and `fracture_sim`: `No -> 0`, `Yes -> 1`. `loosen_real`: `case1` to `case16` are mapped by class-folder order.",
        "",
        "## Read Example",
        "",
        "```python",
        "from pathlib import Path",
        "import numpy as np",
        "",
        "root = Path(r\"F:\\APG-Sim2Real-MTDNet\\project\\datasets\\unified\\npy\")",
        "X_no = np.load(root / \"fracture_real\" / \"No\" / \"samples.npy\", mmap_mode=\"r\")",
        "arr = np.load(root / \"loosen_real\" / \"case1\" / \"case1_run01.npy\", mmap_mode=\"r\")",
        "window = arr[0:40960]",
        "```",
        "",
    ]
    (OUT_ROOT / "README_dataset.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dir(OUT_ROOT)
    rows: list[dict] = []
    rows.extend(copy_real_loosen())
    rows.extend(split_prepared_binary("real_data2", REAL_FRACTURE_DIR, "fracture_real"))
    rows.extend(split_prepared_binary("sim_comsol", SIM_FRACTURE_DIR, "fracture_sim"))

    fields = [
        "domain",
        "task",
        "class_name",
        "semantic_label",
        "file",
        "source_file",
        "n_samples",
        "sample_length",
        "shape",
        "dtype",
        "note",
    ]
    write_csv(OUT_ROOT / "dataset_manifest.csv", rows, fields)
    summary = {
        "root": str(OUT_ROOT),
        "domains": {
            "loosen_real": {
                "classes": sorted({r["class_name"] for r in rows if r["domain"] == "loosen_real"}, key=lambda x: int(x.replace("case", ""))),
                "files": len([r for r in rows if r["domain"] == "loosen_real"]),
                "raw_recording_length": 240000000,
                "dtype": "uint8",
            },
            "fracture_real": {
                "classes": {"No": "intact", "Yes": "fracture"},
                "samples": {
                    "No": int(next(r for r in rows if r["domain"] == "fracture_real" and r["class_name"] == "No")["n_samples"]),
                    "Yes": int(next(r for r in rows if r["domain"] == "fracture_real" and r["class_name"] == "Yes")["n_samples"]),
                },
                "sample_length": 7000,
                "dtype": "float32",
            },
            "fracture_sim": {
                "classes": {"No": "intact", "Yes": "fracture"},
                "samples": {
                    "No": int(next(r for r in rows if r["domain"] == "fracture_sim" and r["class_name"] == "No")["n_samples"]),
                    "Yes": int(next(r for r in rows if r["domain"] == "fracture_sim" and r["class_name"] == "Yes")["n_samples"]),
                },
                "sample_length": 7000,
                "dtype": "float32",
            },
        },
    }
    (OUT_ROOT / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_loader_script()
    write_readme(rows)
    print(f"[DONE] unified dataset written to: {OUT_ROOT}")
    print(json.dumps(summary["domains"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
