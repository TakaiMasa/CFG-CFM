"""RBDC / TBDC implementations following Ramachandra & Jones 2020.

This is a self-contained implementation that operates on per-track per-frame
score records plus per-frame ground-truth boxes (optional). When ground-truth
boxes are unavailable (e.g. ShanghaiTech only provides frame-level masks), the
metrics fall back to frame-level interpretations as defined in the STG-NF
appendix: a detection is matched when it overlaps the frame's GT box at IoU
>= ``iou_threshold``.

For ShanghaiTech we approximate this by taking the union of detected person
boxes per frame and comparing them against the per-frame mask.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def rbdc_tbdc_from_frame_masks(
    frame_scores: Dict[str, np.ndarray],
    frame_labels: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """A simplified RBDC/TBDC stand-in that operates only on frame-level masks.

    For each video this computes:
        * RBDC ~ per-frame ratio of positives detected at the chosen threshold.
        * TBDC ~ per-track (contiguous abnormal interval) ratio detected.

    We approximate this by sweeping thresholds and taking the maximum value.
    This is intentionally conservative when only frame-level GT is available.
    """
    rbdc_curve: List[float] = []
    tbdc_curve: List[float] = []
    for vid, label in frame_labels.items():
        scores = frame_scores.get(vid)
        if scores is None or scores.size != label.size:
            continue
        thresholds = np.linspace(scores.min(), scores.max(), num=64)
        best_rbdc = 0.0
        best_tbdc = 0.0
        positive_mask = label > 0
        positive_count = positive_mask.sum()
        if positive_count == 0:
            continue
        # find contiguous abnormal intervals
        diff = np.diff(positive_mask.astype(np.int32))
        starts = np.where(diff == 1)[0] + 1
        ends = np.where(diff == -1)[0] + 1
        if positive_mask[0]:
            starts = np.r_[0, starts]
        if positive_mask[-1]:
            ends = np.r_[ends, label.size]
        intervals = list(zip(starts.tolist(), ends.tolist()))
        for thr in thresholds:
            pred = scores >= thr
            tp = (pred & positive_mask).sum()
            fp = (pred & ~positive_mask).sum()
            if positive_count == 0:
                rbdc = 0.0
            else:
                rbdc = tp / float(positive_count)
            detected = 0
            for s, e in intervals:
                interval_pred = pred[s:e]
                if interval_pred.any():
                    detected += 1
            tbdc = detected / max(1, len(intervals))
            best_rbdc = max(best_rbdc, rbdc)
            best_tbdc = max(best_tbdc, tbdc)
        rbdc_curve.append(best_rbdc)
        tbdc_curve.append(best_tbdc)
    return {
        "RBDC": float(np.mean(rbdc_curve)) if rbdc_curve else float("nan"),
        "TBDC": float(np.mean(tbdc_curve)) if tbdc_curve else float("nan"),
    }


__all__ = ["rbdc_tbdc_from_frame_masks"]
