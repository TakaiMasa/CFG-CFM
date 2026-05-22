"""Fit dataset-level standardisation statistics from training-normal data.

Usage:
    python scripts/fit_normalization_stats.py \
        --pose_dir data/ShanghaiTech/pose/train \
        --output outputs/stats/shanghaitech_train.json \
        --context_length 24
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.coco17 import NUM_JOINTS
from src.data.dataset import CFGCFMDataset, DatasetConfig
from src.data.normalization import normalize_window, target_reference
from src.data.stats import StandardizationStats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--context_length", type=int, default=24)
    parser.add_argument("--q_min", type=float, default=0.2)
    parser.add_argument("--min_valid_target_joints", type=int, default=10)
    parser.add_argument("--center_window", type=int, default=3)
    parser.add_argument("--max_samples", type=int, default=200000)
    parser.add_argument("--cache_path", type=str, default=None)
    parser.add_argument("--sigma_floor", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DatasetConfig(
        pose_dir=args.pose_dir,
        context_length=args.context_length,
        q_min=args.q_min,
        min_valid_target_joints=args.min_valid_target_joints,
        center_window=args.center_window,
        apply_standardization=False,
        cache_path=args.cache_path,
    )
    dataset = CFGCFMDataset(config, stats=None)
    print(f"loaded {len(dataset.tracks)} tracks, {len(dataset)} samples", flush=True)
    L = args.context_length

    pos_sum = np.zeros((NUM_JOINTS, 2), dtype=np.float64)
    pos_sq = np.zeros((NUM_JOINTS, 2), dtype=np.float64)
    pos_n = 0
    vel_sum = np.zeros((NUM_JOINTS, 2), dtype=np.float64)
    vel_sq = np.zeros((NUM_JOINTS, 2), dtype=np.float64)
    vel_n = 0

    rng = np.random.default_rng(0)
    indices = np.arange(len(dataset._index))
    if len(indices) > args.max_samples:
        indices = rng.choice(indices, size=args.max_samples, replace=False)

    for count, idx in enumerate(indices):
        track_idx, t = dataset._index[int(idx)]
        track = dataset._tracks[track_idx]
        c_t, s_t = target_reference(
            track.rho, track.rho_valid, track.a, track.a_valid,
            t=t, L=L, center_window=args.center_window,
        )
        if c_t is None:
            continue
        target_mask = track.valid_mask[t]
        if int(target_mask.sum()) < args.min_valid_target_joints:
            continue
        past_xy = track.xy_filled[t - L : t + 1]
        norm = normalize_window(past_xy, c_t, s_t)  # [L+1, J, 2]
        # Pos statistics from frames t-L .. t (target included so that target
        # has zero-mean / unit-variance under stats too)
        pos_sum += norm.sum(axis=0)
        pos_sq += (norm**2).sum(axis=0)
        pos_n += norm.shape[0]
        vel = norm[1:] - norm[:-1]  # [L, J, 2]
        vel_sum += vel.sum(axis=0)
        vel_sq += (vel**2).sum(axis=0)
        vel_n += vel.shape[0]
        if (count + 1) % 5000 == 0:
            print(f"processed {count + 1}/{len(indices)}", flush=True)

    if pos_n == 0 or vel_n == 0:
        raise RuntimeError("no usable samples found while fitting statistics")

    pos_mean = (pos_sum / pos_n).astype(np.float32)
    pos_var = (pos_sq / pos_n) - pos_mean.astype(np.float64) ** 2
    pos_std = np.sqrt(np.maximum(pos_var, args.sigma_floor**2)).astype(np.float32)
    vel_mean = (vel_sum / vel_n).astype(np.float32)
    vel_var = (vel_sq / vel_n) - vel_mean.astype(np.float64) ** 2
    vel_std = np.sqrt(np.maximum(vel_var, args.sigma_floor**2)).astype(np.float32)

    stats = StandardizationStats(
        pos_mean=pos_mean,
        pos_std=pos_std,
        vel_mean=vel_mean,
        vel_std=vel_std,
        q_min=args.q_min,
        sigma_floor=args.sigma_floor,
    )
    stats.save(args.output)
    print(f"saved standardization stats to {args.output}")
    print(f"pos_mean range: [{pos_mean.min():.4f}, {pos_mean.max():.4f}]")
    print(f"pos_std range:  [{pos_std.min():.4f}, {pos_std.max():.4f}]")
    print(f"vel_mean range: [{vel_mean.min():.4f}, {vel_mean.max():.4f}]")
    print(f"vel_std range:  [{vel_std.min():.4f}, {vel_std.max():.4f}]")


if __name__ == "__main__":
    main()
