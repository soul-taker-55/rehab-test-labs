# Lab 01 — AI Release Gate

**Scenario: AI physiotherapy pose analysis.** A camera app turns a patient's exercise video into 2D body keypoints. A pose model then reads the keypoints and returns three things: where the person is (bounding box), how many repetitions they did, and whether their form was correct.

The AI team has a new model, **v2**, that should replace **v1**, the model in production. This lab answers one question with data instead of opinion:

> Is v2 safe to release, and is it better than what is running now **for every group of patients**?

v2 is clearly better on average. But on low-light video it misses exercises done wrong and miscounts reps. A gate that only looked at the overall average would ship it. This gate breaks the results down by slice, catches the regression and **blocks the release**.

## What is in the lab

```
01-ai-release-gate/
├── service/                FastAPI service (shared by all labs)
│   ├── main.py             app = FastAPI(); POST /analyze
│   └── models/
│       ├── __init__.py     input contract + shared deterministic pipeline
│       ├── pose_v1.py      production model: conservative, robust to noise
│       └── pose_v2.py      candidate model: more sensitive, better on clean video
├── data/v1/
│   ├── samples.json        40 frozen test clips: keypoints + ground truth + slice tags
│   └── VERSION             version, slice counts, sha256 of the test set
├── config/gate.json        release thresholds
└── evaluate.py             metrics per model and slice + RELEASE/BLOCK
```

### The models

Both models are deterministic: the same input always gives the same output. They share one pipeline and differ only in their settings, the same kind of change a real model update brings.

| Stage | v1 (production) | v2 (candidate) |
|---|---|---|
| Joints used | confidence ≥ 0.40 | confidence ≥ 0.10 (recovers partly hidden limbs) |
| Signal | smoothed (window 7) | raw (faster response) |
| Rep counting | needs a clear movement, misses shallow reps | counts shallow reps |
| Box | keypoints + padding, leaves out the head | keypoints + head estimate |

On low-light video, the detector produces low-confidence glitches and noisy coordinates. v1 filters them out. v2 keeps them, so noise becomes extra reps and inflated rep depth.

### The test set (`data/v1`)

The test set has 40 synthetic clips (10 fps, 640×480). Each sample carries:

- `keypoints`: one object per frame, joint name → `[x, y, confidence]`
- `ground_truth`: `bbox` `[x_min, y_min, x_max, y_max]`, `rep_count`, `form_verdict`
- `tags`: `lighting` (normal / low_light), `angle` (front / side), `exercise` (squat / arm_raise)

| Slice | Values |
|---|---|
| lighting | normal 24, low_light 16 |
| angle | front 20, side 20 |
| exercise | squat 20, arm_raise 20 |
| form verdict | correct 20, incorrect 20 |

**`data/v1` is frozen. It is never edited and never regenerated.** It is the reference that every model release is measured against, so its results must stay reproducible forever. `VERSION` stores a sha256 of the parsed `samples.json`, and `evaluate.py` refuses to run (exit 2) if the hash does not match. The hash is computed on the parsed JSON, so Git line-ending conversion on Windows does not break it.

To grow the test set, for example with the clips behind a therapist's bug report, add a new version folder (`data/v2`) with its own `VERSION` and point `"dataset"` in `config/gate.json` at it. v1 stays untouched.

## Metrics

| Metric | What it measures | Why it matters here |
|---|---|---|
| **IoU** | overlap between the predicted and true box (0–1), averaged over clips | the box drives cropping and tracking |
| **Precision** | of the clips flagged "incorrect form", how many really were | false alarms annoy patients and therapists |
| **Recall** | of the clips with incorrect form, how many were caught | a missed wrong exercise can injure a patient; this is the clinical risk |
| **F1** | harmonic mean of precision and recall | one number for the verdict quality |
| **Rep-count MAE** | mean \|predicted reps − true reps\| | therapists track progress by rep counts |
| **RepExact** | share of clips with the exact rep count | reported, not gated |

For precision, recall and F1, the **positive class is `incorrect`** form.

## The release gate (`config/gate.json`)

The candidate is released only if **every** check passes:

1. **Overall improvement.** The candidate minus the baseline on the whole set must be at least `overall_min_improvement` (IoU +0.02, F1 and rep MAE not worse).
2. **Maximum regression per slice.** On any single slice, the candidate may be worse than the baseline by at most `slice_max_regression` (IoU 0.05, F1 0.05, rep MAE 0.25).
3. **Absolute limits per slice.** On every slice, recall must be at least 0.90 and rep MAE at most 1.00.

Every failed check is printed as a reason. Exit codes are made for CI:

| Exit code | Meaning |
|---|---|
| 0 | RELEASE |
| 1 | BLOCK |
| 2 | error (test set modified, missing file, bad config) |

Thresholds are agreed with the AI team and changed only in a reviewed commit, never inside the CI job.

## How to run

From the repository root, with the virtual environment active and `requirements.txt` installed:

```bash
# 1. Evaluate v1 vs v2 and run the gate
python labs/01-ai-release-gate/evaluate.py
echo "exit code: $?"          # 1 = BLOCK

# optional: also write metrics + decision to a JSON file (for CI artifacts)
python labs/01-ai-release-gate/evaluate.py --json gate_report.json

# 2. Start the service
uvicorn service.main:app --app-dir labs/01-ai-release-gate --reload
# interactive docs: http://127.0.0.1:8000/docs
```

In a second terminal, send clip `s025` (a low-light squat, 5 true reps) to the service:

```bash
python -c "import json; s=next(x for x in json.load(open('labs/01-ai-release-gate/data/v1/samples.json'))['samples'] if x['id']=='s025'); print(json.dumps({'exercise': s['exercise'], 'keypoints': s['keypoints']}))" \
  | curl -s -X POST "http://127.0.0.1:8000/analyze?model=v2" -H "Content-Type: application/json" -d @-
```

Response:

```json
{"model":"v2","bbox":{"x_min":172.0,"y_min":0.0,"x_max":398.1,"y_max":371.5},"rep_count":5,"form_verdict":"correct"}
```

`model` is a query parameter (`v1` or `v2`, default `v1`, the production model). An invalid body, such as an unknown joint, a confidence outside [0, 1] or an unknown exercise, returns **422**.

## Example output

```
Test set v1 (40 clips)  |  baseline v1  vs  candidate v2
P/R/F1 positive class = incorrect form; RepMAE = mean |predicted - true| reps

scope                    n  model       IoU     Prec   Recall       F1   RepMAE RepExact
----------------------------------------------------------------------------------------
overall                 40  v1        0.726    0.769    1.000    0.870    1.075    0.575
                            v2        0.858    1.000    0.950    0.974    0.500    0.800
                            delta    +0.132   +0.231   -0.050   +0.105   -0.575   +0.225

lighting=normal         24  v1        0.777    0.706    1.000    0.828    1.250    0.500
                            v2        0.955    1.000    1.000    1.000    0.042    0.958
                            delta    +0.178   +0.294   +0.000   +0.172   -1.208   +0.458

lighting=low_light      16  v1        0.651    0.889    1.000    0.941    0.812    0.688
                            v2        0.713    1.000    0.875    0.933    1.188    0.562
                            delta    +0.063   +0.111   -0.125   -0.008   +0.375   -0.125
...
==============================================================================
RELEASE GATE: candidate v2 vs baseline v1  (33 checks, 3 failed)
DECISION: BLOCK
  - [lighting=low_light] rep-count MAE regressed by 0.375 vs baseline, allowed <= 0.250
  - [lighting=low_light] recall = 0.875, required >= 0.900
  - [lighting=low_light] rep-count MAE = 1.188, required <= 1.000
==============================================================================
```

**How to read it:** overall, v2 wins on every gated metric: IoU +0.13, F1 +0.10, rep error halved. On normal light it is close to perfect. The low-light slice tells a different story: v2 misses 1 in 8 wrong exercises (recall 0.875) and miscounts reps more than v1 does. Releasing it would make the product worse for patients who train in dim rooms, so the gate blocks it.

## What happens next (the testing loop)

1. **Report** to the AI team: the blocking slice, the metrics, and the failing clip IDs.
2. **Root cause:** v2 trusts low-confidence joints and reads the raw signal. Possible fixes are a confidence floor or smoothing in low light only.
3. **Regression:** add the failing low-light clips to a new test-set version, `data/v2`, plus a regression test, so this bug can never come back silently.
4. **Re-run** the gate on the fixed v2; release only on RELEASE.
5. **CI:** `evaluate.py` runs on every push and its exit code fails the pipeline on BLOCK.
