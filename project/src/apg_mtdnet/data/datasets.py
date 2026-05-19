from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from apg_mtdnet.transforms import SignalTransform


@dataclass(frozen=True)
class WindowItem:
    path: Path
    label: int
    start: int
    length: int


class LoosenWindowDataset(Dataset):
    def __init__(
        self,
        file_label_pairs: list[tuple[Path, int]],
        window_len: int,
        stride: int,
        transform: SignalTransform,
        max_windows_per_file: int | None = None,
    ) -> None:
        self.transform = transform
        self.items: list[WindowItem] = []
        for path, label in file_label_pairs:
            arr = np.load(path, mmap_mode="r")
            starts = range(0, int(arr.shape[0]) - window_len + 1, stride)
            for count, start in enumerate(starts):
                if max_windows_per_file is not None and count >= max_windows_per_file:
                    break
                self.items.append(WindowItem(path=path, label=int(label), start=int(start), length=int(window_len)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.items[index]
        arr = np.load(item.path, mmap_mode="r")
        x = np.asarray(arr[item.start:item.start + item.length], dtype=np.float32)
        x = self.transform(x)
        return torch.from_numpy(x).unsqueeze(0), torch.tensor(item.label, dtype=torch.long)


class FractureArrayDataset(Dataset):
    def __init__(
        self,
        arrays_by_label: dict[int, Path],
        indices: list[tuple[int, int]],
        transform: SignalTransform,
    ) -> None:
        self.arrays = {label: np.load(path, mmap_mode="r") for label, path in arrays_by_label.items()}
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        label, row = self.indices[index]
        x = np.asarray(self.arrays[label][row], dtype=np.float32)
        x = self.transform(x)
        return torch.from_numpy(x).unsqueeze(0), torch.tensor(label, dtype=torch.long)
