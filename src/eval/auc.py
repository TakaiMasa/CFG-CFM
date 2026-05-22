"""Frame-level AUROC / Average Precision implementations (no sklearn dependency)."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def _binary_clf_curve(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    desc_score_indices = np.argsort(-y_score, kind="mergesort")
    y_score = y_score[desc_score_indices]
    y_true = y_true[desc_score_indices]
    distinct_value_indices = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]
    tps = np.cumsum(y_true)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    return fps, tps, y_score[threshold_idxs]


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.size == 0:
        return float("nan")
    if y_true.sum() == 0 or y_true.sum() == y_true.size:
        return float("nan")
    fps, tps, _ = _binary_clf_curve(y_true, y_score)
    if fps[-1] == 0 or tps[-1] == 0:
        return float("nan")
    fpr = fps / fps[-1]
    tpr = tps / tps[-1]
    fpr = np.r_[0.0, fpr]
    tpr = np.r_[0.0, tpr]
    return float(np.trapezoid(tpr, fpr))


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.sum() == 0:
        return float("nan")
    fps, tps, _ = _binary_clf_curve(y_true, y_score)
    precision = tps / np.maximum(tps + fps, 1.0)
    recall = tps / tps[-1] if tps[-1] > 0 else tps * 0.0
    precision = np.r_[1.0, precision]
    recall = np.r_[0.0, recall]
    return float(np.sum(np.diff(recall) * precision[1:]))


__all__ = ["roc_auc", "average_precision"]
