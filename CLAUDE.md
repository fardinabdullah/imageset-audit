# CLAUDE.md — Dataset Quality Audit

Read this file at the start of every session. The step-by-step plan is in
`PLAN.md`, and progress so far is in `PROGRESS.md`.

## Project
A reusable Python tool and a set of real audit reports that find problems in
image datasets before anyone trains a model on them:
- exact and near-duplicate images,
- duplicates across train / validation / test (data leakage),
- likely label errors,
- corrupt, blank or unusual images, class imbalance, size and format problems,
and a clear, client-ready report with examples and how to fix each problem.

It also includes a small, professional annotation workflow (labelling guidelines,
an open-source labelling tool, export to common formats).

(The repo name is not fixed. In Phase 0, suggest 2–3 short, professional names,
check they are not already used by an important project, and let me choose.)

## Why it exists
It is the portfolio project for my freelance gig:
"Data annotation and dataset quality checks: duplicates, label errors and leakage."
A client should be able to look at it and think: "send him my dataset."
Proof of real experience: I found patient-level leakage in a published medical
ultrasound dataset whose authors claimed a patient-level split.

## About me
- Final-year CSE student in Bangladesh. I know Python, NumPy, Pandas, Matplotlib,
  scikit-learn, PyTorch and TensorFlow; I have trained ResNet/DenseNet/EfficientNet.
- I have audited datasets by hand, but never built a reusable audit tool, used
  cleanlab or embedding search, or written a client report. Teach me these.
- My English is improving, so use simple, clear English.

## How to teach me
- Before each new idea (hashing, perceptual hashes, image embeddings, cosine
  similarity, nearest-neighbour search, confident learning / cleanlab,
  out-of-sample predicted probabilities, leakage), explain it in a few simple
  sentences with a small example.
- After each step: show what you built, explain the code, and tell me how to run
  and check it myself.
- End each phase with a short summary and 2–3 quick questions for me.

## How we work
- Follow `PLAN.md` one phase at a time. Work ONLY on the current phase.
- At the end of each phase: tick its boxes, add a short entry to `PROGRESS.md`
  (date, what was done, key results, open questions), commit, push, and STOP.
  Wait for my OK.
- At the start of a new session: read `CLAUDE.md`, `PLAN.md` and `PROGRESS.md`,
  then tell me in 3–4 lines where we are and what comes next.
- Ask me before big decisions. Explain the options simply.
- Tell me honestly if a result looks wrong or too good.

## Compute setup
- Laptop: Intel i3, 8 GB RAM, no GPU. Hashing, checks and reports run on the laptop.
- Image embeddings and model training for the label-error and leakage-effect
  phases run on Google Colab (free GPU), using the same code from GitHub.
  Notebooks are thin: they clone the repo and call functions in `src/`.
- Datasets are downloaded by a script into `data/` (git-ignored), never committed.
  Keep datasets small enough for my laptop and free Colab.

## Repository structure
```
<repo>/
├── .github/workflows/ci.yml   ruff + pytest on every push
├── configs/                   dataset and check settings (YAML)
├── data/                      downloaded datasets (git-ignored)
├── docs/                      annotation guidelines, method notes, figures/
├── notebooks/                 thin notebooks (Colab-ready) that call src/
├── reports/                   generated sample reports (HTML, small files only)
├── src/<package>/
│   ├── io.py                  load folders, CSV or common formats
│   ├── duplicates.py          exact, perceptual and embedding-based duplicates
│   ├── leakage.py             duplicates across splits
│   ├── label_errors.py        cleanlab-based label checks
│   ├── checks.py              corrupt, blank, size, format, imbalance
│   ├── report.py              HTML report generator
│   └── cli.py                 one command: audit a dataset folder
├── tests/                     tests with small synthetic images
├── CLAUDE.md  PLAN.md  PROGRESS.md
├── README.md  LICENSE
└── pyproject.toml  requirements.txt  .pre-commit-config.yaml
```

## Non-negotiable rules
- Never claim a problem without showing the evidence (the actual image pairs,
  scores and thresholds).
- Label checks find "likely" errors, not certain ones. Reports say so, and
  show examples so a human can decide.
- Validate the tool on datasets with published, known issues before trusting it.
- Respect each dataset's licence and credit it. Do not redistribute datasets.
- No fake numbers anywhere. Sample reports come from real runs.
- Never commit data, model weights or secrets.

## Code and Git style
- Python 3.10+, type hints, short functions with docstrings.
- Settings in YAML in `configs/`, never hard-coded.
- ruff and pytest, both in CI. Small commits in Conventional Commits style.
- One GitHub Issue per phase. Tag `v0.1` when the CLI audits one dataset end to
  end, `v1.0` when the reports, annotation workflow and README are done.
