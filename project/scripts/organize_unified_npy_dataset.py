from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np


PROJECT_ROOT = Path(r"F:\APG-Sim2Real-MTDNet")
PROJECT_DIR = PROJECT_ROOT / "project"
SOURCE_LOOSEN = PROJECT_DIR / "data"
PREPARED_FRACTURE = PROJECT_DIR / "prepared_data" / "fracture_binary_w7000_s7000"
OUT_ROOT = PROJECT_DIR / "统一数据集_npy"

LOOSEN_DIR = OUT_ROOT / "真实松脱"
REAL_FRACTURE_DIR = OUT_ROOT / "真实断裂"
SIM_FRACTURE_DIR = OUT_ROOT / "仿真断裂"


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
                    "domain": "真实松脱",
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
                "semantic_label": "未断裂" if label_name == "No" else "断裂",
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
    - "真实松脱"
    - "真实断裂"
    - "仿真断裂"

    Folder names are the labels. For fracture data they are "No" and "Yes".
    The real loosen files are long 1-D recordings, so pass window_len/stride
    to produce trainable windows without loading the whole file into RAM.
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
    for subset in ["真实松脱", "真实断裂", "仿真断裂"]:
        print(subset, class_names(subset), label_map(subset))
''',
        encoding="utf-8",
    )


def write_readme(all_rows: list[dict]) -> None:
    loosen_rows = [r for r in all_rows if r["domain"] == "真实松脱"]
    real_no = next(r for r in all_rows if r["domain"] == "真实断裂" and r["class_name"] == "No")
    real_yes = next(r for r in all_rows if r["domain"] == "真实断裂" and r["class_name"] == "Yes")
    sim_no = next(r for r in all_rows if r["domain"] == "仿真断裂" and r["class_name"] == "No")
    sim_yes = next(r for r in all_rows if r["domain"] == "仿真断裂" and r["class_name"] == "Yes")

    lines = [
        "# 统一 NPY 数据集说明",
        "",
        f"根目录：`{OUT_ROOT}`",
        "",
        "## 目录结构",
        "",
        "```text",
        "统一数据集_npy/",
        "  真实松脱/",
        "    case1/",
        "    ...",
        "    case16/",
        "  真实断裂/",
        "    No/",
        "      samples.npy",
        "    Yes/",
        "      samples.npy",
        "  仿真断裂/",
        "    No/",
        "      samples.npy",
        "    Yes/",
        "      samples.npy",
        "  dataset_manifest.csv",
        "  dataset_summary.json",
        "  load_unified_dataset.py",
        "```",
        "",
        "## 当前数据分布",
        "",
        f"真实松脱：来自 `project/data`，共 16 个 case，每个 case 3 条长时 run，共 {len(loosen_rows)} 个 `.npy` 文件。每条 run 是一维 `uint8` 原始长序列，长度为 240000000 点。算法训练时建议用内存映射读取，并按窗口切片。",
        "",
        f"真实断裂：来自 `project/data2`，已经整理成 `No` 和 `Yes` 两个文件夹。`No/samples.npy` 形状为 `{real_no['shape']}`，表示未断裂；`Yes/samples.npy` 形状为 `{real_yes['shape']}`，表示断裂。每个样本长度为 7000 点，dtype 为 float32。",
        "",
        f"仿真断裂：来自 COMSOL 长时仿真切片。`No/samples.npy` 形状为 `{sim_no['shape']}`，`Yes/samples.npy` 形状为 `{sim_yes['shape']}`。其中断裂和未断裂各 10 组长时记录，每组按 7000 点非重叠切片得到 14 段，因此每类 140 段。",
        "",
        "## 标签规则",
        "",
        "后续算法统一使用文件夹名作为类别标志。断裂二分类固定为：`No -> 未断裂 -> 0`，`Yes -> 断裂 -> 1`。松脱任务使用 `case1` 到 `case16` 作为 16 个类别名，具体数值标签可在训练时由读取脚本按文件夹名生成。",
        "",
        "## Python 读取方式",
        "",
        "```python",
        "from pathlib import Path",
        "import numpy as np",
        "",
        "root = Path(r\"F:\\APG-Sim2Real-MTDNet\\project\\统一数据集_npy\")",
        "",
        "# 真实断裂，直接按类别文件夹读取",
        "X_no = np.load(root / \"真实断裂\" / \"No\" / \"samples.npy\", mmap_mode=\"r\")",
        "X_yes = np.load(root / \"真实断裂\" / \"Yes\" / \"samples.npy\", mmap_mode=\"r\")",
        "",
        "# 仿真断裂，同样用 No / Yes",
        "X_sim_no = np.load(root / \"仿真断裂\" / \"No\" / \"samples.npy\", mmap_mode=\"r\")",
        "X_sim_yes = np.load(root / \"仿真断裂\" / \"Yes\" / \"samples.npy\", mmap_mode=\"r\")",
        "",
        "# 真实松脱是长序列，先内存映射，再滑窗",
        "arr = np.load(root / \"真实松脱\" / \"case1\" / \"case1_run01.npy\", mmap_mode=\"r\")",
        "window = arr[0:7000]",
        "```",
        "",
        "也可以直接使用本目录的 `load_unified_dataset.py`。它会按子文件夹名返回标签名，并对真实松脱长序列支持滑窗读取。",
        "",
        "```python",
        "from load_unified_dataset import iter_folder_samples, label_map",
        "",
        "labels = label_map(\"真实断裂\")",
        "for x, label_name, path in iter_folder_samples(\"真实断裂\"):",
        "    y = labels[label_name]",
        "    break",
        "",
        "loosen_labels = label_map(\"真实松脱\")",
        "for x, label_name, path in iter_folder_samples(\"真实松脱\", window_len=7000, stride=7000):",
        "    y = loosen_labels[label_name]",
        "    break",
        "```",
        "",
        "## 整理建议",
        "",
        "当前这种整理方式保留了三类数据的来源边界，训练时可以明确地区分真实松脱、真实断裂和仿真断裂。对于断裂 sim2real 实验，建议把 `仿真断裂` 作为源域，把 `真实断裂` 作为目标域或测试域；对于松脱 16 分类实验，只使用 `真实松脱`，不要和断裂二分类混在一个标签空间里。",
        "",
    ]
    (OUT_ROOT / "README_数据组织与读取说明.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dir(OUT_ROOT)
    rows: list[dict] = []
    rows.extend(copy_real_loosen())
    rows.extend(split_prepared_binary("real_data2", REAL_FRACTURE_DIR, "真实断裂"))
    rows.extend(split_prepared_binary("sim_comsol", SIM_FRACTURE_DIR, "仿真断裂"))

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
            "真实松脱": {
                "classes": sorted({r["class_name"] for r in rows if r["domain"] == "真实松脱"}, key=lambda x: int(x.replace("case", ""))),
                "files": len([r for r in rows if r["domain"] == "真实松脱"]),
                "raw_recording_length": 240000000,
                "dtype": "uint8",
            },
            "真实断裂": {
                "classes": {"No": "未断裂", "Yes": "断裂"},
                "samples": {
                    "No": int(next(r for r in rows if r["domain"] == "真实断裂" and r["class_name"] == "No")["n_samples"]),
                    "Yes": int(next(r for r in rows if r["domain"] == "真实断裂" and r["class_name"] == "Yes")["n_samples"]),
                },
                "sample_length": 7000,
                "dtype": "float32",
            },
            "仿真断裂": {
                "classes": {"No": "未断裂", "Yes": "断裂"},
                "samples": {
                    "No": int(next(r for r in rows if r["domain"] == "仿真断裂" and r["class_name"] == "No")["n_samples"]),
                    "Yes": int(next(r for r in rows if r["domain"] == "仿真断裂" and r["class_name"] == "Yes")["n_samples"]),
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
