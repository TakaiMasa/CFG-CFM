"""Verify that the COCO17 ordering matches the AlphaPose default."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.coco17 import (
    JOINT_INDEX,
    JOINT_NAMES,
    NUM_JOINTS,
)


def test_joint_count() -> None:
    assert NUM_JOINTS == 17
    assert len(JOINT_NAMES) == 17


def test_known_indices() -> None:
    expected = {
        "nose": 0,
        "left_eye": 1,
        "right_eye": 2,
        "left_ear": 3,
        "right_ear": 4,
        "left_shoulder": 5,
        "right_shoulder": 6,
        "left_elbow": 7,
        "right_elbow": 8,
        "left_wrist": 9,
        "right_wrist": 10,
        "left_hip": 11,
        "right_hip": 12,
        "left_knee": 13,
        "right_knee": 14,
        "left_ankle": 15,
        "right_ankle": 16,
    }
    for name, idx in expected.items():
        assert JOINT_INDEX[name] == idx, f"{name} -> {JOINT_INDEX[name]} != {idx}"


if __name__ == "__main__":
    test_joint_count()
    test_known_indices()
    print("test_joint_order: OK")
