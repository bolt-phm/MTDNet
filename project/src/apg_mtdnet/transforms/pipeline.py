from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .normalization import normalize_signal
from .resampling import resample_signal


@dataclass(frozen=True)
class SignalTransform:
    normalization: str = "robust"
    resampling_method: str = "none"
    output_len: int | None = None
    uniform_fraction: float = 0.35

    @classmethod
    def from_config(cls, cfg: dict) -> "SignalTransform":
        resampling = cfg.get("resampling", {})
        return cls(
            normalization=cfg.get("normalization", "robust"),
            resampling_method=resampling.get("method", "none"),
            output_len=resampling.get("output_len"),
            uniform_fraction=float(resampling.get("uniform_fraction", 0.35)),
        )

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = normalize_signal(x, self.normalization)
        x = resample_signal(x, self.resampling_method, self.output_len, self.uniform_fraction)
        return x.astype(np.float32, copy=False)
