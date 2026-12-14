"""Mock pose models for AI physiotherapy pose analysis.

Input contract (shared by the service, the models and the test set):
    keypoints: a list of frames; each frame maps a joint name to
    [x, y, confidence] in pixels (origin top-left, y grows downward,
    640x480 image, 10 fps). A joint the detector missed is absent.

    [{"left_shoulder": [301.2, 140.8, 0.93], "left_hip": [305.0, 250.1, 0.91], ...}, ...]

Both models run the same deterministic three-stage pipeline with different
settings (what a real model update changes: confidence thresholds,
smoothing, sensitivity):
  1. bounding box of the person from the keypoints,
  2. rep count from a 0..1 "progress" signal with a hysteresis counter,
  3. form verdict: "correct" if most reps reached full range of motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

KEYPOINT_NAMES: Tuple[str, ...] = (
    "left_shoulder", "right_shoulder",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
)
EXERCISES: Tuple[str, ...] = ("squat", "arm_raise")
MODEL_NAMES: Tuple[str, ...] = ("v1", "v2")

Frame = Dict[str, List[float]]
BBox = Tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max)
Point = Optional[Tuple[float, float]]


# ---------------------------------------------------------------- contract
def validate_keypoints(keypoints: Sequence[Frame]) -> None:
    """Raise ValueError if the clip does not follow the input contract."""
    if not keypoints:
        raise ValueError("keypoints must contain at least one frame")
    for i, frame in enumerate(keypoints):
        if not isinstance(frame, dict):
            raise ValueError(f"frame {i} must be an object")
        for name, kp in frame.items():
            if name not in KEYPOINT_NAMES:
                raise ValueError(f"frame {i}: unknown keypoint '{name}'")
            if not isinstance(kp, (list, tuple)) or len(kp) != 3:
                raise ValueError(f"frame {i}: '{name}' must be [x, y, confidence]")
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in kp):
                raise ValueError(f"frame {i}: '{name}' values must be numbers")
            if not 0.0 <= kp[2] <= 1.0:
                raise ValueError(f"frame {i}: '{name}' confidence must be in [0, 1]")


@dataclass(frozen=True)
class Prediction:
    model: str
    bbox: BBox
    rep_count: int
    form_verdict: str  # "correct" | "incorrect"

    def to_dict(self) -> dict:
        x0, y0, x1, y1 = (round(v, 1) for v in self.bbox)
        return {
            "model": self.model,
            "bbox": {"x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1},
            "rep_count": self.rep_count,
            "form_verdict": self.form_verdict,
        }


# ---------------------------------------------------------------- signals
def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of empty sequence")
    k = max(0, min(len(ordered) - 1, round(q / 100 * (len(ordered) - 1))))
    return ordered[k]


def joint_track(keypoints: Sequence[Frame], names: Sequence[str], min_conf: float) -> List[Point]:
    """Mean (x, y) of the named joints per frame, using only joints with
    confidence >= min_conf. Frames with no usable joint are filled from
    the nearest earlier (or first later) frame."""
    track: List[Point] = []
    for frame in keypoints:
        pts = [frame[n] for n in names if n in frame and frame[n][2] >= min_conf]
        track.append((sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) if pts else None)
    last = None
    for i, p in enumerate(track):
        if p is None:
            track[i] = last
        else:
            last = p
    first = next((p for p in track if p is not None), None)
    return [p if p is not None else first for p in track]


def moving_average(signal: Sequence[float], window: int) -> List[float]:
    """Centered moving average; window <= 1 returns the signal unchanged."""
    if window <= 1:
        return list(signal)
    half = window // 2
    return [sum(signal[max(0, i - half): i + half + 1]) / len(signal[max(0, i - half): i + half + 1])
            for i in range(len(signal))]


def squat_progress(keypoints: Sequence[Frame], min_conf: float) -> List[float]:
    """Hip drop relative to half the hip-to-ankle distance (0 standing, ~1 deep squat)."""
    hips = joint_track(keypoints, ("left_hip", "right_hip"), min_conf)
    ankles = joint_track(keypoints, ("left_ankle", "right_ankle"), min_conf)
    if hips[0] is None or ankles[0] is None:
        return [0.0] * len(keypoints)
    hip_y = [p[1] for p in hips]
    standing = percentile(hip_y, 10)
    scale = max((median(a[1] for a in ankles) - standing) * 0.5, 1.0)
    return [(y - standing) / scale for y in hip_y]


def arm_raise_progress(keypoints: Sequence[Frame], min_conf: float) -> List[float]:
    """Wrist height vs shoulder (0 arms down, 0.5 shoulder level, 1 overhead)."""
    shoulders = joint_track(keypoints, ("left_shoulder", "right_shoulder"), min_conf)
    wrists = joint_track(keypoints, ("left_wrist", "right_wrist"), min_conf)
    if shoulders[0] is None or wrists[0] is None:
        return [0.0] * len(keypoints)
    drop = [w[1] - s[1] for w, s in zip(wrists, shoulders)]
    arm_len = max(percentile(drop, 90), 1.0)
    return [(arm_len - d) / (2 * arm_len) for d in drop]


def count_reps(signal: Sequence[float], enter: float, exit_: float) -> List[float]:
    """Hysteresis counter: a rep starts above `enter` and ends below `exit_`.
    Returns the peak of every completed rep."""
    peaks: List[float] = []
    in_rep, peak = False, 0.0
    for v in signal:
        if not in_rep and v >= enter:
            in_rep, peak = True, v
        elif in_rep:
            peak = max(peak, v)
            if v <= exit_:
                peaks.append(peak)
                in_rep = False
    return peaks


def _points(keypoints: Sequence[Frame], min_conf: float) -> Tuple[List[float], List[float]]:
    xs, ys = [], []
    for frame in keypoints:
        for x, y, c in frame.values():
            if c >= min_conf:
                xs.append(x)
                ys.append(y)
    return xs, ys


def keypoint_extent(keypoints: Sequence[Frame], min_conf: float, trim: float = 0.0) -> Optional[BBox]:
    """Box around all joints with confidence >= min_conf over the clip.
    `trim` drops that percent of the most extreme points on each side."""
    xs, ys = _points(keypoints, min_conf)
    if not xs:
        return None
    return (percentile(xs, trim), percentile(ys, trim), percentile(xs, 100 - trim), percentile(ys, 100 - trim))


def torso_length(keypoints: Sequence[Frame], min_conf: float) -> float:
    shoulders = joint_track(keypoints, ("left_shoulder", "right_shoulder"), min_conf)
    hips = joint_track(keypoints, ("left_hip", "right_hip"), min_conf)
    if shoulders[0] is None or hips[0] is None:
        return 0.0
    return median(h[1] - s[1] for s, h in zip(shoulders, hips))


# ---------------------------------------------------------------- pipeline
@dataclass(frozen=True)
class ModelConfig:
    name: str
    min_conf: float       # joints below this confidence are ignored
    smooth_window: int    # moving-average window on the progress signal
    rep_enter: float      # signal level that starts a rep
    rep_exit: float       # signal level that ends a rep
    full_range: float     # rep peak counted as full range of motion


class PoseModel:
    config: ModelConfig

    @property
    def name(self) -> str:
        return self.config.name

    def bbox(self, keypoints: Sequence[Frame]) -> BBox:
        raise NotImplementedError

    def progress(self, keypoints: Sequence[Frame], exercise: str) -> List[float]:
        fn = squat_progress if exercise == "squat" else arm_raise_progress
        return moving_average(fn(keypoints, self.config.min_conf), self.config.smooth_window)

    def analyze(self, keypoints: Sequence[Frame], exercise: str) -> Prediction:
        if exercise not in EXERCISES:
            raise ValueError(f"exercise must be one of {list(EXERCISES)}")
        validate_keypoints(keypoints)
        cfg = self.config
        peaks = count_reps(self.progress(keypoints, exercise), cfg.rep_enter, cfg.rep_exit)
        full = sum(1 for p in peaks if p >= cfg.full_range)
        verdict = "correct" if peaks and full / len(peaks) > 0.5 else "incorrect"
        x0, y0, x1, y1 = self.bbox(keypoints)
        box = (max(0.0, x0), max(0.0, y0), min(IMAGE_WIDTH, x1), min(IMAGE_HEIGHT, y1))
        return Prediction(model=cfg.name, bbox=box, rep_count=len(peaks), form_verdict=verdict)


def get_model(name: str) -> PoseModel:
    """Return the model registered under `name` ("v1" or "v2")."""
    from .pose_v1 import PoseV1  # imported here to avoid a circular import
    from .pose_v2 import PoseV2

    registry = {"v1": PoseV1, "v2": PoseV2}
    if name not in registry:
        raise KeyError(f"unknown model '{name}', choose from {list(MODEL_NAMES)}")
    return registry[name]()
