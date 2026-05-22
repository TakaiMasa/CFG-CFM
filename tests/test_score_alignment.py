"""Verify that target frame ``t`` produces a sample whose frame_idx is ``t``."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.coco17 import NUM_JOINTS
from src.data.normalization import NormalizationConfig
from src.data.pose_io import PoseTrack
from src.data.track import prepare_track


def test_target_frame_id_alignment() -> None:
    rng = np.random.default_rng(0)
    T = 40
    xy = rng.normal(loc=100.0, scale=10.0, size=(T, NUM_JOINTS, 2)).astype(np.float32)
    conf = np.full((T, NUM_JOINTS), 0.9, dtype=np.float32)
    track = PoseTrack(
        video_id="test_video",
        track_id=1,
        frame_idx=np.arange(T, dtype=np.int64),
        xy=xy,
        conf=conf,
    )
    prepared = prepare_track(track, NormalizationConfig())
    # ensure the dense frame ids are contiguous and start at 0
    assert prepared.frames[0] == 0
    assert prepared.frames[-1] == T - 1
    # if we pick t == 24 (the 25th frame in the dense grid), the frame id is 24
    assert prepared.frames[24] == 24


if __name__ == "__main__":
    test_target_frame_id_alignment()
    print("test_score_alignment: OK")
