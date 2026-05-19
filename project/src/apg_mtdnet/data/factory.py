from __future__ import annotations

from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from apg_mtdnet.data.datasets import FractureArrayDataset, LoosenWindowDataset
from apg_mtdnet.data.splits import class_key, split_by_class_files, stratified_indices
from apg_mtdnet.transforms import SignalTransform


def _label_dirs(root: Path, subset: str) -> list[Path]:
    subset_root = root / subset
    return sorted([p for p in subset_root.iterdir() if p.is_dir()], key=lambda p: class_key(p.name))


def _build_loosen_loaders(cfg: dict, transform: SignalTransform) -> tuple[dict[str, DataLoader], dict]:
    data_cfg = cfg["dataset"]
    root = Path(data_cfg["root"])
    subset = data_cfg["subset"]
    label_dirs = _label_dirs(root, subset)
    label_map = {path.name: idx for idx, path in enumerate(label_dirs)}
    files_by_label: dict[int, list[Path]] = {}
    for class_dir in label_dirs:
        label = label_map[class_dir.name]
        files_by_label[label] = sorted(class_dir.glob("*.npy"))

    split_cfg = data_cfg["split"]
    split_files = split_by_class_files(
        files_by_label=files_by_label,
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        seed=int(cfg["train"]["seed"]),
    )

    datasets = {
        split: LoosenWindowDataset(
            file_label_pairs=pairs,
            window_len=int(data_cfg["window_len"]),
            stride=int(data_cfg["stride"]),
            transform=transform,
            max_windows_per_file=data_cfg.get("max_windows_per_file"),
        )
        for split, pairs in split_files.items()
    }
    meta = {
        "task": cfg["task"],
        "dataset_root": str(root),
        "subset": subset,
        "label_map": label_map,
        "split_files": {k: [(str(p), y) for p, y in v] for k, v in split_files.items()},
    }
    return _make_loaders(datasets, cfg), meta


def _build_fracture_loaders(cfg: dict, transform: SignalTransform) -> tuple[dict[str, DataLoader], dict]:
    data_cfg = cfg["dataset"]
    root = Path(data_cfg["root"])
    subset = data_cfg["subset"]
    class_dirs = _label_dirs(root, subset)
    name_to_label = {"No": 0, "Yes": 1}
    arrays_by_label: dict[int, Path] = {}
    labels: list[int] = []
    rows_by_global: list[tuple[int, int]] = []

    for class_dir in class_dirs:
        label = name_to_label[class_dir.name]
        arr_path = class_dir / "samples.npy"
        arr = np.load(arr_path, mmap_mode="r")
        max_samples = data_cfg.get("max_samples_per_class")
        n = min(int(arr.shape[0]), int(max_samples)) if max_samples is not None else int(arr.shape[0])
        arrays_by_label[label] = arr_path
        for row in range(n):
            labels.append(label)
            rows_by_global.append((label, row))

    split_cfg = data_cfg["split"]
    split_indices = stratified_indices(
        labels=labels,
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        seed=int(cfg["train"]["seed"]),
    )
    datasets = {
        split: FractureArrayDataset(arrays_by_label, [rows_by_global[i] for i in indices], transform)
        for split, indices in split_indices.items()
    }
    meta = {"task": cfg["task"], "dataset_root": str(root), "subset": subset, "label_map": name_to_label}
    return _make_loaders(datasets, cfg), meta


def _make_loaders(datasets: dict, cfg: dict) -> dict[str, DataLoader]:
    train_cfg = cfg["train"]
    return {
        split: DataLoader(
            dataset,
            batch_size=int(train_cfg["batch_size"]),
            shuffle=(split == "train"),
            num_workers=int(train_cfg.get("num_workers", 0)),
            pin_memory=True,
        )
        for split, dataset in datasets.items()
    }


def build_dataloaders(cfg: dict) -> tuple[dict[str, DataLoader], dict]:
    transform = SignalTransform.from_config(cfg.get("preprocess", {}))
    if cfg["task"] == "loosen16":
        return _build_loosen_loaders(cfg, transform)
    if cfg["task"] == "fracture_binary":
        return _build_fracture_loaders(cfg, transform)
    raise ValueError(f"Unsupported task: {cfg['task']}")
