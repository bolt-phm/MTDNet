from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable


def class_key(name: str) -> tuple[int, str]:
    lower = name.lower()
    if lower.startswith("case"):
        try:
            return int(lower.replace("case", "")), lower
        except ValueError:
            pass
    return 999999, lower


def split_by_class_files(
    files_by_label: dict[int, list[Path]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[tuple[Path, int]]]:
    rng = random.Random(seed)
    splits: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}

    for label, files in sorted(files_by_label.items()):
        files = list(files)
        rng.shuffle(files)
        n = len(files)
        if n >= 3:
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
        else:
            n_train = max(1, int(round(n * train_ratio)))
            n_val = int(round(n * val_ratio))
        if n_train + n_val >= n and n >= 3:
            n_train = max(1, n - 2)
            n_val = 1
        train_files = files[:n_train]
        val_files = files[n_train:n_train + n_val]
        test_files = files[n_train + n_val:]
        if not test_files and val_files:
            test_files = [val_files.pop()]
        for split_name, split_files in [("train", train_files), ("val", val_files), ("test", test_files)]:
            splits[split_name].extend((path, label) for path in split_files)
    return splits


def stratified_indices(
    labels: Iterable[int],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[int]]:
    rng = random.Random(seed)
    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_label[int(label)].append(idx)

    splits = {"train": [], "val": [], "test": []}
    for _, indices in sorted(by_label.items()):
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        if n_train + n_val >= n and n >= 3:
            n_train = max(1, n - 2)
            n_val = 1
        splits["train"].extend(indices[:n_train])
        splits["val"].extend(indices[n_train:n_train + n_val])
        splits["test"].extend(indices[n_train + n_val:])
    for split_indices in splits.values():
        rng.shuffle(split_indices)
    return splits
