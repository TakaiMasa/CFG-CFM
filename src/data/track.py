"""Track preparation utilities."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .coco17 import NUM_JOINTS
from .imputation import fill_full_track
from .normalization import NormalizationConfig, per_frame_center_scale
from .pose_io import PoseTrack


@dataclass
class PreparedTrack:
    """Densified track with imputed coords and per-frame normalisation refs."""

    video_id: str
    track_id: int
    frames: np.ndarray  # [F] absolute frame ids (contiguous)
    xy_filled: np.ndarray  # [F, J, 2]
    conf: np.ndarray  # [F, J] (zeros for missing)
    valid_mask: np.ndarray  # [F, J] original validity
    rho: np.ndarray  # [F, 2]
    rho_valid: np.ndarray  # [F] bool
    a: np.ndarray  # [F]
    a_valid: np.ndarray  # [F] bool

    @property
    def length(self) -> int:
        return int(self.frames.size)


def prepare_track(track: PoseTrack, config: NormalizationConfig) -> PreparedTrack:
    xy_filled, dense_conf, dense_mask, dense_frames = fill_full_track(
        track.xy, track.conf, track.frame_idx, q_min=config.q_min
    )
    rho, rho_valid, a, a_valid = per_frame_center_scale(xy_filled, dense_mask, config)
    return PreparedTrack(
        video_id=track.video_id,
        track_id=track.track_id,
        frames=dense_frames,
        xy_filled=xy_filled,
        conf=dense_conf,
        valid_mask=dense_mask,
        rho=rho,
        rho_valid=rho_valid,
        a=a,
        a_valid=a_valid,
    )


__all__ = ["PreparedTrack", "prepare_track"]
