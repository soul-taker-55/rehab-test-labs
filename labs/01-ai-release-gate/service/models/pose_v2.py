"""pose_v2 - the release candidate.

More sensitive: keeps low-confidence joints (helps when a limb is partly
hidden), reads the raw signal for a faster response, counts shallow reps
and adds the head to the box. Better on clean video. In dark video,
low-confidence joints are where the detector glitches, and the raw signal
turns that noise into extra reps and inflated rep depth.
"""

from __future__ import annotations

from typing import Sequence

from . import BBox, Frame, ModelConfig, PoseModel, keypoint_extent, torso_length


class PoseV2(PoseModel):
    config = ModelConfig(
        name="v2",
        min_conf=0.10,
        smooth_window=1,
        rep_enter=0.35,
        rep_exit=0.20,
        full_range=0.80,
    )

    def bbox(self, keypoints: Sequence[Frame]) -> BBox:
        ext = keypoint_extent(keypoints, self.config.min_conf, trim=1.0)
        if ext is None:
            return (0.0, 0.0, 0.0, 0.0)
        x0, y0, x1, y1 = ext
        height = y1 - y0
        head = 0.60 * torso_length(keypoints, self.config.min_conf)
        side = 0.08 * height
        return (x0 - side, y0 - head, x1 + side, y1 + 0.03 * height)
