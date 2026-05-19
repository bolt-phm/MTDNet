from __future__ import annotations

import numpy as np


def uniform_resample(x: np.ndarray, output_len: int) -> np.ndarray:
    if output_len is None or output_len <= 0 or output_len == len(x):
        return x.astype(np.float32, copy=False)
    if output_len > len(x):
        src = np.arange(len(x), dtype=np.float32)
        dst = np.linspace(0, len(x) - 1, output_len, dtype=np.float32)
        return np.interp(dst, src, x).astype(np.float32)
    indices = np.linspace(0, len(x) - 1, output_len).round().astype(np.int64)
    return x[indices].astype(np.float32, copy=False)


def adaptive_gradient_resample(x: np.ndarray, output_len: int, uniform_fraction: float = 0.35) -> np.ndarray:
    if output_len is None or output_len <= 0 or output_len >= len(x):
        return x.astype(np.float32, copy=False)

    n_uniform = max(2, int(output_len * uniform_fraction))
    n_adaptive = max(0, output_len - n_uniform)

    uniform_idx = np.linspace(0, len(x) - 1, n_uniform).round().astype(np.int64)
    first = np.abs(np.diff(x, prepend=x[0]))
    second = np.abs(np.diff(first, prepend=first[0]))
    score = first + 0.5 * second
    score[0] = score[-1] = score.max() + 1.0

    if n_adaptive > 0:
        adaptive_idx = np.argpartition(score, -n_adaptive)[-n_adaptive:]
        indices = np.unique(np.concatenate([uniform_idx, adaptive_idx]))
    else:
        indices = np.unique(uniform_idx)

    if len(indices) < output_len:
        filler = np.linspace(0, len(x) - 1, output_len * 2).round().astype(np.int64)
        indices = np.unique(np.concatenate([indices, filler]))[:output_len]
    elif len(indices) > output_len:
        ranked = indices[np.argsort(score[indices])[-output_len:]]
        indices = np.sort(ranked)

    return x[np.sort(indices)].astype(np.float32, copy=False)


def resample_signal(x: np.ndarray, method: str, output_len: int | None, uniform_fraction: float = 0.35) -> np.ndarray:
    if method == "none" or output_len is None:
        return x.astype(np.float32, copy=False)
    if method == "uniform":
        return uniform_resample(x, int(output_len))
    if method == "adaptive_gradient":
        return adaptive_gradient_resample(x, int(output_len), uniform_fraction=uniform_fraction)
    raise ValueError(f"Unsupported resampling method: {method}")
