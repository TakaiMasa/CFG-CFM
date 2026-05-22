"""Causal imputation must never look at future frames."""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.coco17 import NUM_JOINTS
from src.data.imputation import causal_forward_fill


def test_future_changes_do_not_propagate() -> None:
    rng = np.random.default_rng(42)
    T = 20
    xy = rng.normal(size=(T, NUM_JOINTS, 2)).astype(np.float32)
    conf = np.full((T, NUM_JOINTS), 0.9, dtype=np.float32)
    # make a gap at frames 5..7 for joint 3
    conf[5:8, 3] = 0.0
    filled, _ = causal_forward_fill(xy, conf)

    # perturb the future of joint 3 at frames 9..19; the fills at 5..7 must
    # remain identical
    xy_future = xy.copy()
    xy_future[9:, 3] += 100.0
    conf_future = conf.copy()
    filled_future, _ = causal_forward_fill(xy_future, conf_future)
    assert np.allclose(filled[5:8, 3], filled_future[5:8, 3])


if __name__ == "__main__":
    test_future_changes_do_not_propagate()
    print("test_no_future_imputation: OK")
