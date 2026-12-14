"""pose_v1 - the model currently in production.

Conservative: ignores low-confidence joints, smooths the signal and needs a
clear movement before it counts a rep. Robust to noisy video, but it misses
shallow reps, flags some good reps as incomplete, and its box leaves out
the head.
"""

from __future__ import annotations

from typing import Sequence

from . import BBox, Frame, ModelConfig, PoseModel, keypoint_extent


class PoseV1(PoseModel):
    config = ModelConfig(
        name="v1",
        min_conf=0.40,
        smooth_window=7,
        rep_enter=0.60,
        rep_exit=0.25,
        full_range=0.80,
    )

    def bbox(self, keypoints: Sequence[Frame]) -> BBox:
        ext = keypoint_extent(keypoints, self.config.min_conf)
        if ext is None:
            return (0.0, 0.0, 0.0, 0.0)
        x0, y0, x1, y1 = ext
        pad = 0.10 * (y1 - y0)
        return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
