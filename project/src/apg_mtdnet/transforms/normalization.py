from __future__ import annotations

import numpy as np


def _finalize(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=8.0, neginf=-8.0)
    return np.clip(x, -8.0, 8.0).astype(np.float32, copy=False)


def normalize_signal(x: np.ndarray, method: str) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    if method == "none":
        return _finalize(x)
    if method == "zscore":
        mean = float(np.mean(x))
        std = float(np.std(x))
        if std < 1e-3:
            return _finalize(x - mean)
        return _finalize((x - mean) / std)
    if method == "minmax":
        lo = float(np.min(x))
        hi = float(np.max(x))
        if hi - lo < 1e-6:
            return np.zeros_like(x, dtype=np.float32)
        return _finalize((x - lo) / (hi - lo))
    if method == "robust":
        median = float(np.median(x))
        q75, q25 = np.percentile(x, [75, 25])
        iqr = float(q75 - q25)
        if iqr >= 1e-3:
            return _finalize((x - median) / iqr)
        std = float(np.std(x))
        if std >= 1e-3:
            return _finalize((x - float(np.mean(x))) / std)
        return np.zeros_like(x, dtype=np.float32)
    raise ValueError(f"Unsupported normalization method: {method}")
