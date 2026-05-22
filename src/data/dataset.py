"""CFG-CFM dataset.

One sample == (person track ``p``, target frame ``t``). The past window is
``[t-L .. t-1]`` and the centre / scale are computed from this window only.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .coco17 import NUM_JOINTS
from .normalization import NormalizationConfig, normalize_window, target_reference
from .pose_io import PoseTrack, gather_tracks
from .stats import StandardizationStats
from .track import PreparedTrack, prepare_track


@dataclass
class DatasetConfig:
    pose_dir: str
    context_length: int = 24
    q_min: float = 0.2
    min_valid_target_joints: int = 10
    min_scale_px: float = 20.0
    center_window: int = 3
    use_velocity_imputation: bool = False
    pose_suffix: str = "_alphapose_tracked_person.json"
    clip_context: float = 8.0
    clip_target: bool = False
    apply_standardization: bool = True
    cache_path: Optional[str] = None


class CFGCFMDataset(Dataset):
    def __init__(
        self,
        config: DatasetConfig,
        stats: Optional[StandardizationStats] = None,
    ) -> None:
        self.config = config
        self.norm_config = NormalizationConfig(
            q_min=config.q_min,
            a_min=config.min_scale_px,
            center_window=config.center_window,
        )
        self.stats = stats
        self._tracks: List[PreparedTrack] = []
        self._index: List[tuple] = []  # (track_idx, target_frame_offset)
        self._load()

    # ------------------------------------------------------------------
    # construction
    def _load(self) -> None:
        cache_path = self.config.cache_path
        if cache_path and os.path.isfile(cache_path):
            with open(cache_path, "rb") as f:
                payload = pickle.load(f)
            self._tracks = payload["tracks"]
            self._index = payload["index"]
            return
        raw_tracks: List[PoseTrack] = gather_tracks(
            self.config.pose_dir, suffix=self.config.pose_suffix
        )
        self._tracks = []
        self._index = []
        L = self.config.context_length
        for track in raw_tracks:
            prepared = prepare_track(track, self.norm_config)
            if prepared.length < L + 1:
                continue
            self._tracks.append(prepared)
            track_idx = len(self._tracks) - 1
            for t in range(L, prepared.length):
                self._index.append((track_idx, t))
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "wb") as f:
                pickle.dump({"tracks": self._tracks, "index": self._index}, f)

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._index)

    @property
    def tracks(self) -> List[PreparedTrack]:
        return self._tracks

    # ------------------------------------------------------------------
    def _build_sample(self, track: PreparedTrack, t: int) -> Optional[Dict[str, torch.Tensor]]:
        L = self.config.context_length
        c_t, s_t = target_reference(
            track.rho,
            track.rho_valid,
            track.a,
            track.a_valid,
            t=t,
            L=L,
            center_window=self.config.center_window,
        )
        if c_t is None:
            return None
        target_mask = track.valid_mask[t]
        if int(target_mask.sum()) < self.config.min_valid_target_joints:
            return None
        past_xy_raw = track.xy_filled[t - L : t]
        target_xy_raw = track.xy_filled[t]
        past_norm = normalize_window(past_xy_raw, c_t, s_t)  # [L, J, 2]
        target_norm = (target_xy_raw - c_t.reshape(1, 2)) / (s_t + self.norm_config.eps)
        # velocity in normalised space; pad the first velocity with zeros so
        # that ``dx, dy`` at the very first past frame is well-defined.
        velocity = np.zeros_like(past_norm)
        velocity[1:] = past_norm[1:] - past_norm[:-1]

        past_conf = track.conf[t - L : t]  # [L, J]
        past_valid_mask = track.valid_mask[t - L : t].astype(np.float32)  # [L, J]
        target_conf = track.conf[t]

        if self.stats is not None and self.config.apply_standardization:
            past_norm = (past_norm - self.stats.pos_mean) / (
                np.maximum(self.stats.pos_std, self.stats.sigma_floor)
            )
            target_norm = (target_norm - self.stats.pos_mean) / (
                np.maximum(self.stats.pos_std, self.stats.sigma_floor)
            )
            velocity = (velocity - self.stats.vel_mean) / (
                np.maximum(self.stats.vel_std, self.stats.sigma_floor)
            )

        if self.config.clip_context is not None:
            past_norm = np.clip(past_norm, -self.config.clip_context, self.config.clip_context)
            velocity = np.clip(velocity, -self.config.clip_context, self.config.clip_context)
        if self.config.clip_target:
            target_norm = np.clip(target_norm, -self.config.clip_context, self.config.clip_context)

        x_past = np.concatenate(
            [
                past_norm,  # x, y
                velocity,  # dx, dy
                past_conf[..., None],
                past_valid_mask[..., None],
            ],
            axis=-1,
        ).astype(np.float32)  # [L, J, 6]

        reliability = float(target_mask.sum()) / float(NUM_JOINTS)

        return {
            "x_past": torch.from_numpy(x_past),
            "y_target": torch.from_numpy(target_norm.astype(np.float32)),
            "past_conf": torch.from_numpy(past_conf.astype(np.float32)),
            "target_conf": torch.from_numpy(target_conf.astype(np.float32)),
            "target_mask": torch.from_numpy(target_mask.astype(bool)),
            "reliability": torch.tensor(reliability, dtype=torch.float32),
            "video_id": track.video_id,
            "track_id": int(track.track_id),
            "frame_idx": int(track.frames[t]),
            "center": torch.from_numpy(np.asarray(c_t, dtype=np.float32)),
            "scale": torch.tensor(float(s_t), dtype=torch.float32),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        track_idx, t = self._index[idx]
        track = self._tracks[track_idx]
        sample = self._build_sample(track, t)
        if sample is None:
            # walk forward until we find a usable sample; this keeps __len__ truthful
            for k in range(1, len(self._index)):
                idx2 = (idx + k) % len(self._index)
                track_idx, t = self._index[idx2]
                sample = self._build_sample(self._tracks[track_idx], t)
                if sample is not None:
                    return sample
            raise RuntimeError("no usable samples in dataset")
        return sample


def collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    keys = batch[0].keys()
    for k in keys:
        if isinstance(batch[0][k], torch.Tensor):
            out[k] = torch.stack([b[k] for b in batch], dim=0)
        else:
            out[k] = [b[k] for b in batch]  # type: ignore[assignment]
    return out


__all__ = ["CFGCFMDataset", "DatasetConfig", "collate"]
