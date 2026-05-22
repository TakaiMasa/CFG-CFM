"""Causal / non-causal smoothing options for frame-level scores."""
from __future__ import annotations

import numpy as np


def causal_ema(scores: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    out = np.zeros_like(scores)
    if scores.size == 0:
        return out
    out[0] = scores[0]
    for t in range(1, scores.size):
        out[t] = alpha * scores[t] + (1.0 - alpha) * out[t - 1]
    return out


def causal_median(scores: np.ndarray, window: int = 5) -> np.ndarray:
    out = np.zeros_like(scores)
    for t in range(scores.size):
        start = max(0, t - window + 1)
        out[t] = np.median(scores[start : t + 1])
    return out


def gaussian_smooth(scores: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    radius = int(max(1, np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-(x**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    return np.convolve(scores, kernel, mode="same")


__all__ = ["causal_ema", "causal_median", "gaussian_smooth"]
