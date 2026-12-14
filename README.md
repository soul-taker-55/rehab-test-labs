# rehab-test-labs

Hands-on QA and test automation labs built around one realistic product: an **AI-powered physiotherapy platform** that analyses patient movement from a camera, prescribes exercise programmes, and lets therapists follow patient progress.

Each lab covers one testing discipline, from AI model evaluation to API, security, E2E and performance testing, and they all answer the same question:

> **Is the new release safe, and better than what is running today?**

---

## Labs

| # | Lab | What it shows | Tools | Status |
|---|-----|---------------|-------|--------|
| 01 | [AI Release Gate](labs/01-ai-release-gate/) | Compare a candidate pose model (v2) against production (v1) on a frozen, versioned test set, slice results by lighting, angle and exercise, and block the release if any slice regresses | Python, FastAPI | ✅ Done |
| 02 | API Testing | Unit, integration and API tests with fixtures, parametrization, mocking, and bug reports turned into regression tests | pytest, httpx | ⏳ Planned |
| 03 | Security Testing | Authorization (IDOR), oversized and malicious payloads, missing tokens, and patient-data exposure | pytest | ⏳ Planned |
| 04 | E2E with Playwright | A therapist's flow tested end to end in the browser | Playwright | ⏳ Planned |
| 05 | Performance | Latency under load, p95 targets and capacity limits | pytest, httpx | ⏳ Planned |

A live-testing plan for camera, device and environment coverage (`docs/TEST_PLAN.md`) is also planned.

---

## The scenario

The platform runs a **pose-analysis service**. It receives body keypoints (as a pose-estimation model would output them) and returns:

- a **bounding box** around the patient
- a **repetition count** for the exercise
- a **form verdict**: correct or incorrect movement

The AI team ships a new model version. Before it reaches patients, the test pipeline must show that it is:

1. **More accurate**, using IoU for the bounding box and Precision, Recall and F1 for the form verdict
2. **Not worse in any condition**, such as low light, side angles or exercise type
3. **Not slower**, measured as p95 latency (planned, Lab 05)
4. **Still secure**: every security test passes (planned, Lab 03)

If any check fails, the **release gate** blocks the release and reports why. Lab 01 implements the first two checks today.

---

## Release-gate flow

```
 new model ──► evaluate on versioned test set ──► metrics per slice
                                                       │
                       ┌───────────────────────────────┘
                       ▼
         better overall? ── no ──► ❌ BLOCK (report reason)
                       │ yes
         any slice regressed? ── yes ──► ❌ BLOCK
                       │ no
         latency / security OK? ── no ──► ❌ BLOCK
                       │ yes
                       ▼
                   ✅ RELEASE
```

---

## Metrics

| Metric | Measures | Formula |
|--------|----------|---------|
| **IoU** | How well the predicted bounding box overlaps the true one | area of overlap ÷ area of union |
| **Precision** | Of the movements flagged incorrect, how many really were | TP ÷ (TP + FP) |
| **Recall** | Of the movements that really were incorrect, how many were caught | TP ÷ (TP + FN) |
| **F1** | Balance between precision and recall | 2 × P × R ÷ (P + R) |
| **Rep-count error** | How far the counted repetitions are from the truth | \|predicted − actual\| |

---

## Getting started

**Requirements:** Python 3.11+, Git.

```bash
git clone https://github.com/soul-taker-55/rehab-test-labs.git
cd rehab-test-labs

python -m venv .venv
# Windows (Git Bash)
source .venv/Scripts/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt

# Lab 01: evaluate v1 vs v2 and run the release gate (exit code 1 = BLOCK)
python labs/01-ai-release-gate/evaluate.py
```

Each lab has its own README with run instructions. See [Lab 01](labs/01-ai-release-gate/) for the API service.

---

## Repository layout

```
rehab-test-labs/
├── labs/
│   └── 01-ai-release-gate/     service, models v1/v2, data/v1, config, evaluate.py
├── requirements.txt
├── LICENSE
└── README.md
```

Labs 02–05, `docs/TEST_PLAN.md` and CI (`.github/workflows/ci.yml`) are planned.

---

## Principles

- **Versioned test data.** The test set does not change between model versions; when it does, it gets a new version.
- **Every bug becomes a test.** A reported bug is reproduced, added to the dataset, and locked in by a regression test.
- **Slices over averages.** A model that is better on average but worse in low light is not ready.
- **Security is part of quality.** Patient data and access control are tested on every release.
- **CI decides.** Tests and the release gate run on every push.

---

## Author

**Ahmad Shaaban**, Cybersecurity Engineer
[LinkedIn](https://linkedin.com/in/ahmad-shaaban-756177246) · [GitHub](https://github.com/soul-taker-55)

## License

[MIT](LICENSE)
