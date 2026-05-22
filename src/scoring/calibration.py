"""Score calibration utilities (median / MAD)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class MedianMADCalibrator:
    median: float = 0.0
    mad: float = 1.0

    @classmethod
    def fit(cls, scores: Iterable[float]) -> "MedianMADCalibrator":
        arr = np.asarray(list(scores), dtype=np.float64)
        if arr.size == 0:
            raise ValueError("cannot fit calibrator on empty score list")
        m = float(np.median(arr))
        mad = float(np.median(np.abs(arr - m)))
        return cls(median=m, mad=mad)

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return (scores - self.median) / (1.4826 * self.mad + 1e-8)


__all__ = ["MedianMADCalibrator"]
