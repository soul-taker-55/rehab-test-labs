"""Evaluate pose models v1 and v2 on the frozen test set, then gate the release.

Steps:
  1. load data/v1/samples.json and check it against the sha256 in data/v1/VERSION,
  2. run both models on every clip,
  3. compute IoU, Precision / Recall / F1 (positive class = incorrect form)
     and rep-count error, overall and per slice (lighting, angle, exercise),
  4. print a v1 vs v2 comparison table,
  5. apply config/gate.json and decide RELEASE or BLOCK with reasons.

Exit codes (for CI):
    0  RELEASE
    1  BLOCK
    2  error (test set modified, missing file, bad config)

Usage (from the repo root or from this folder):
    python labs/01-ai-release-gate/evaluate.py
    python labs/01-ai-release-gate/evaluate.py --json gate_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from service.models import get_model  # noqa: E402

EXIT_RELEASE, EXIT_BLOCK, EXIT_ERROR = 0, 1, 2
POSITIVE = "incorrect"
SLICES = {
    "lighting": ("normal", "low_light"),
    "angle": ("front", "side"),
    "exercise": ("squat", "arm_raise"),
}
# metric -> True if higher is better
HIGHER_IS_BETTER = {"mean_iou": True, "precision": True, "recall": True, "f1": True, "rep_mae": False}
LABELS = {"mean_iou": "mean IoU", "precision": "precision", "recall": "recall", "f1": "F1", "rep_mae": "rep-count MAE"}


class DatasetError(RuntimeError):
    pass


# ------------------------------------------------------------------ data
def canonical_sha256(doc: dict) -> str:
    """Hash of the parsed JSON, so Git line-ending changes do not matter."""
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_version(path: Path) -> Dict[str, str]:
    info = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip()
    return info


def load_dataset(folder: Path) -> dict:
    doc = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
    version = read_version(folder / "VERSION")
    expected = version.get("sha256")
    if not expected:
        raise DatasetError(f"{folder / 'VERSION'} has no sha256 line")
    actual = canonical_sha256(doc)
    if actual != expected:
        raise DatasetError(
            f"test set {version.get('version', '?')} was modified (sha256 {actual[:12]}... != {expected[:12]}...). "
            "A frozen test set is never edited: add the change as a new version (data/v2)."
        )
    if len(doc["samples"]) != int(version.get("samples", -1)):
        raise DatasetError("sample count in samples.json does not match VERSION")
    return {"version": version, "samples": doc["samples"]}


# ------------------------------------------------------------------ metrics
def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two [x_min, y_min, x_max, y_max] boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def precision_recall_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == POSITIVE and p == POSITIVE)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != POSITIVE and p == POSITIVE)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == POSITIVE and p != POSITIVE)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def summarize(records: List[dict]) -> Dict[str, float]:
    n = len(records)
    prf = precision_recall_f1([r["verdict_true"] for r in records], [r["verdict_pred"] for r in records])
    errors = [abs(r["rep_pred"] - r["rep_true"]) for r in records]
    return {
        "n": n,
        "mean_iou": sum(r["iou"] for r in records) / n,
        **prf,
        "rep_mae": sum(errors) / n,
        "rep_exact": sum(1 for e in errors if e == 0) / n,
    }


def run_model(name: str, samples: List[dict]) -> List[dict]:
    model = get_model(name)
    records = []
    for s in samples:
        pred = model.analyze(s["keypoints"], s["exercise"])
        gt = s["ground_truth"]
        records.append({
            "id": s["id"], **s["tags"],
            "iou": iou(pred.bbox, gt["bbox"]),
            "rep_true": gt["rep_count"], "rep_pred": pred.rep_count,
            "verdict_true": gt["form_verdict"], "verdict_pred": pred.form_verdict,
        })
    return records


def scoped_metrics(records: List[dict]) -> Dict[str, Dict[str, float]]:
    """{'overall': {...}, 'lighting=low_light': {...}, ...}"""
    scopes = {"overall": summarize(records)}
    for key, values in SLICES.items():
        for value in values:
            subset = [r for r in records if r[key] == value]
            if subset:
                scopes[f"{key}={value}"] = summarize(subset)
    return scopes


# ------------------------------------------------------------------ gate
@dataclass
class Check:
    rule: str
    scope: str
    metric: str
    value: float
    limit: float
    passed: bool

    def reason(self) -> str:
        label = LABELS[self.metric]
        if self.rule == "overall_min_improvement":
            return f"[overall] {label} improvement = {self.value:+.3f}, required >= {self.limit:+.3f}"
        if self.rule == "slice_max_regression":
            return f"[{self.scope}] {label} regressed by {self.value:.3f} vs baseline, allowed <= {self.limit:.3f}"
        op = ">=" if self.rule == "slice_min_absolute" else "<="
        return f"[{self.scope}] {label} = {self.value:.3f}, required {op} {self.limit:.3f}"


def _rules(section: dict) -> Dict[str, float]:
    return {k: float(v) for k, v in section.items() if not k.startswith("_")}


def gate(metrics: Dict[str, dict], cfg: dict) -> List[Check]:
    base, cand = metrics[cfg["baseline"]], metrics[cfg["candidate"]]
    checks: List[Check] = []

    # 1) the candidate must beat the baseline overall
    for metric, need in _rules(cfg["overall_min_improvement"]).items():
        b, c = base["overall"][metric], cand["overall"][metric]
        gain = c - b if HIGHER_IS_BETTER[metric] else b - c
        checks.append(Check("overall_min_improvement", "overall", metric, gain, need, gain >= need - 1e-9))

    slice_scopes = [s for s in cand if s != "overall"]
    # 2) no slice may regress more than allowed
    for metric, allowed in _rules(cfg["slice_max_regression"]).items():
        for scope in slice_scopes:
            b, c = base[scope][metric], cand[scope][metric]
            drop = b - c if HIGHER_IS_BETTER[metric] else c - b
            checks.append(Check("slice_max_regression", scope, metric, drop, allowed, drop <= allowed + 1e-9))

    # 3) hard floors / ceilings on every slice
    for metric, floor in _rules(cfg.get("slice_min_absolute", {})).items():
        for scope in slice_scopes:
            v = cand[scope][metric]
            checks.append(Check("slice_min_absolute", scope, metric, v, floor, v >= floor - 1e-9))
    for metric, ceiling in _rules(cfg.get("slice_max_absolute", {})).items():
        for scope in slice_scopes:
            v = cand[scope][metric]
            checks.append(Check("slice_max_absolute", scope, metric, v, ceiling, v <= ceiling + 1e-9))
    return checks


# ------------------------------------------------------------------ output
def print_table(metrics: Dict[str, dict], base: str, cand: str, version: Dict[str, str]) -> None:
    print(f"\nTest set {version.get('version')} ({version.get('samples')} clips)  |  baseline {base}  vs  candidate {cand}")
    print("P/R/F1 positive class = incorrect form; RepMAE = mean |predicted - true| reps\n")
    cols = ("mean_iou", "precision", "recall", "f1", "rep_mae", "rep_exact")
    head = f"{'scope':<22}{'n':>4}  {'model':<6}" + "".join(f"{h:>9}" for h in ("IoU", "Prec", "Recall", "F1", "RepMAE", "RepExact"))
    print(head)
    print("-" * len(head))
    for scope in metrics[cand]:
        for i, name in enumerate((base, cand)):
            m = metrics[name][scope]
            left = f"{scope:<22}{m['n']:>4}" if i == 0 else " " * 26
            print(f"{left}  {name:<6}" + "".join(f"{m[c]:>9.3f}" for c in cols))
        delta = "".join(f"{metrics[cand][scope][c] - metrics[base][scope][c]:>+9.3f}" for c in cols)
        print(f"{'':26}  {'delta':<6}{delta}\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate v1 vs v2 and run the release gate")
    parser.add_argument("--config", default=str(LAB_DIR / "config" / "gate.json"))
    parser.add_argument("--dataset", default=None, help="override the dataset folder from the config")
    parser.add_argument("--json", default=None, help="also write the metrics and decision to this file")
    args = parser.parse_args(argv)

    try:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        folder = Path(args.dataset) if args.dataset else LAB_DIR / cfg["dataset"]
        data = load_dataset(folder)
        names = (cfg["baseline"], cfg["candidate"])
        metrics = {name: scoped_metrics(run_model(name, data["samples"])) for name in names}
        checks = gate(metrics, cfg)
    except (DatasetError, OSError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    print_table(metrics, cfg["baseline"], cfg["candidate"], data["version"])
    failed = [c for c in checks if not c.passed]
    decision = "BLOCK" if failed else "RELEASE"
    print("=" * 78)
    print(f"RELEASE GATE: candidate {cfg['candidate']} vs baseline {cfg['baseline']}  "
          f"({len(checks)} checks, {len(failed)} failed)")
    print(f"DECISION: {decision}")
    for c in failed:
        print(f"  - {c.reason()}")
    print("=" * 78)

    if args.json:
        report = {"dataset": data["version"], "decision": decision,
                  "reasons": [c.reason() for c in failed], "metrics": metrics}
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return EXIT_BLOCK if failed else EXIT_RELEASE


if __name__ == "__main__":
    raise SystemExit(main())
