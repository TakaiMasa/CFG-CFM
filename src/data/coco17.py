"""COCO 17-keypoint definitions for the CFG-CFM skeleton pipeline."""
from __future__ import annotations

from typing import List, Tuple

NUM_JOINTS: int = 17

JOINT_NAMES: List[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

JOINT_INDEX = {name: i for i, name in enumerate(JOINT_NAMES)}

LEFT_HIP = JOINT_INDEX["left_hip"]
RIGHT_HIP = JOINT_INDEX["right_hip"]
LEFT_SHOULDER = JOINT_INDEX["left_shoulder"]
RIGHT_SHOULDER = JOINT_INDEX["right_shoulder"]

TORSO_JOINTS: List[int] = [
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_HIP,
    RIGHT_HIP,
]

# Anatomical edges (undirected). Each tuple is (joint_a_name, joint_b_name).
EDGES_NAMED: List[Tuple[str, str]] = [
    # head
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    # upper body
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    # torso
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    # lower body
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    # optional shoulder-nose connections to stabilise head
    ("nose", "left_shoulder"),
    ("nose", "right_shoulder"),
]


def edge_index_pairs() -> List[Tuple[int, int]]:
    return [(JOINT_INDEX[a], JOINT_INDEX[b]) for a, b in EDGES_NAMED]
