# rehab-test-labs

Hands-on QA and test automation labs built around one realistic product: an **AI-powered physiotherapy platform** that analyses patient movement from a camera, prescribes exercise programmes, and lets therapists follow patient progress.

Each lab covers one testing discipline, from API testing to E2E, performance and security, and they all answer the same question:

> **Is the new release safe, and better than what is running today?**

---

## Labs

| # | Lab | What it shows | Tools | Status |
|---|-----|---------------|-------|--------|
| 01 | [AI Release Gate](labs/01-ai-release-gate/) | Compare a candidate pose model (v2) against production (v1) on a versioned test set, slice results by condition, and block the release if any slice regresses | Python, FastAPI | 🚧 In progress |
| 02 | [API Testing](labs/02-api-testing/) | Unit, integration and API tests with fixtures, parametrization, mocking, and bug reports turned into regression tests | pytest, httpx | ⏳ Planned |
| 03 | [Security Testing](labs/03-security-testing/) | Authorization (IDOR), oversized and malicious payloads, missing tokens, and patient-data exposure | pytest | ⏳ Planned |
| 04 | [E2E with Playwright](labs/04-e2e-playwright/) | A therapist's flow tested end to end in the browser | Playwright | ⏳ Planned |
| 05 | [Performance](labs/05-performance/) | Latency under load, p95 targets and capacity limits | pytest, httpx | ⏳ Planned |

The repo also includes a [live-testing plan](docs/TEST_PLAN.md) for camera, device and environment coverage.

---

## The scenario

The platform runs a **pose-analysis service**. It receives body keypoints (as a pose-estimation model would output them) and returns:

- a **bounding box** around the patient
- a **repetition count** for the exercise
- a **form verdict**: correct or incorrect movement

The AI team ships a new model version. Before it reaches patients, the test pipeline must show that it is:

1. **More accurate**, using IoU for the bounding box and Precision, Recall and F1 for the form verdict
2. **Not worse in any condition**, such as low light, side angles, distance or exercise type
3. **Not slower**, measured as p95 latency
4. **Still secure**: every security test passes

If any check fails, the **release gate** blocks the release and reports why.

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

**Requirements:** Python 3.11+, Git. Docker is optional.

```bash
git clone https://github.com/soul-taker-55/rehab-test-labs.git
cd rehab-test-labs

python -m venv .venv
# Windows
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
pytest
```

Each lab has its own README with run instructions.

---

## Repository layout

```
rehab-test-labs/
├── labs/
│   ├── 01-ai-release-gate/
│   ├── 02-api-testing/
│   ├── 03-security-testing/
│   ├── 04-e2e-playwright/
│   └── 05-performance/
├── docs/
│   └── TEST_PLAN.md
├── .github/workflows/ci.yml
├── requirements.txt
└── README.md
```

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