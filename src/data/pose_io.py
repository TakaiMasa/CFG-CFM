"""AlphaPose tracked JSON loading utilities."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .coco17 import NUM_JOINTS


@dataclass
class PoseTrack:
    """Per-track pose sequence with possibly missing frames."""

    video_id: str
    track_id: int
    frame_idx: np.ndarray  # [T]
    xy: np.ndarray  # [T, J, 2]
    conf: np.ndarray  # [T, J]


def _parse_keypoints(flat: List[float], num_joints: int = NUM_JOINTS) -> Tuple[np.ndarray, np.ndarray]:
    """AlphaPose stores keypoints as [x0, y0, c0, x1, y1, c1, ...]."""
    arr = np.asarray(flat, dtype=np.float32)
    if arr.size != num_joints * 3:
        raise ValueError(
            f"expected {num_joints * 3} keypoint values, got {arr.size}"
        )
    arr = arr.reshape(num_joints, 3)
    xy = arr[:, :2]
    conf = arr[:, 2]
    return xy, conf


def load_tracked_pose_json(path: str, video_id: str | None = None) -> List[PoseTrack]:
    """Load a tracked AlphaPose JSON and return one PoseTrack per track id.

    The JSON layout is {track_id: {frame_id: {'keypoints': [...], 'scores': float}}}.
    Frames inside a track may be sparse - we keep them in sorted frame order and
    expose the actual frame indices so that downstream code can detect gaps.
    """
    if video_id is None:
        video_id = os.path.splitext(os.path.basename(path))[0]
        for suffix in ("_alphapose_tracked_person", "_alphapose-results"):
            if video_id.endswith(suffix):
                video_id = video_id[: -len(suffix)]
    with open(path, "r") as f:
        data = json.load(f)

    tracks: List[PoseTrack] = []
    for track_id_str, frames in data.items():
        try:
            track_id = int(track_id_str)
        except ValueError:
            continue
        sorted_frames = sorted(frames.items(), key=lambda kv: int(kv[0]))
        frame_idx = np.array([int(k) for k, _ in sorted_frames], dtype=np.int64)
        if frame_idx.size == 0:
            continue
        xy = np.zeros((frame_idx.size, NUM_JOINTS, 2), dtype=np.float32)
        conf = np.zeros((frame_idx.size, NUM_JOINTS), dtype=np.float32)
        for i, (_, frame_data) in enumerate(sorted_frames):
            xy_i, c_i = _parse_keypoints(frame_data["keypoints"])
            xy[i] = xy_i
            conf[i] = c_i
        tracks.append(
            PoseTrack(
                video_id=str(video_id),
                track_id=track_id,
                frame_idx=frame_idx,
                xy=xy,
                conf=conf,
            )
        )
    return tracks


def iter_pose_files(pose_dir: str, suffix: str = "_alphapose_tracked_person.json") -> Iterable[str]:
    for fn in sorted(os.listdir(pose_dir)):
        if fn.endswith(suffix):
            yield os.path.join(pose_dir, fn)


def gather_tracks(pose_dir: str, suffix: str = "_alphapose_tracked_person.json") -> List[PoseTrack]:
    """Load all tracked JSONs under a directory."""
    out: List[PoseTrack] = []
    for path in iter_pose_files(pose_dir, suffix=suffix):
        out.extend(load_tracked_pose_json(path))
    return out


__all__ = [
    "PoseTrack",
    "load_tracked_pose_json",
    "iter_pose_files",
    "gather_tracks",
]
