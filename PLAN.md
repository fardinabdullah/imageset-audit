# PLAN.md — Step-by-step plan

Work on one phase at a time. Tick boxes as they are done. At the end of each
phase: update `PROGRESS.md`, commit, push, and stop until I say OK.

---

## Phase 0 — Setup and name
- [x] Suggest 2–3 short professional names; check they are not already used by
      an important project on GitHub or PyPI; let me choose.
- [x] Create the structure from `CLAUDE.md`, virtual environment,
      `pyproject.toml`, pinned `requirements.txt`, `.gitignore`, MIT `LICENSE`,
      empty `PROGRESS.md`.
- [x] pre-commit (ruff, nbstripout), a first tiny test, GitHub Actions CI.
- [x] Create the public GitHub repo, first commit, push, one Issue per phase.

## Phase 1 — Choose the datasets
- [x] Check current download links, sizes and licences, and tell me what you found.
- [x] Chosen: pairs of leaky and clean data, so we can test that the tool finds
      known problems and stays quiet when they are absent:
      - SMC-LUD liver ultrasound: the released split (patients overlap) and our own
        patient-level split of the same images.
      - CIFAR-10 (documented train/test near-duplicates and published test label
        errors) and ciFAIR-10 (duplicate test images replaced).
      - The brain tumour MRI dataset was left out for now.
- [x] Download script for each, into `data/` (git-ignored), with checksums and a
      manifest CSV (path, label, split, patient ID).

## Phase 2 — Basic checks
- [x] Load a dataset from a folder-per-class layout or a CSV of paths and labels.
- [x] Checks: unreadable/corrupt files, blank or near-uniform images, very small
      or very large images, mixed formats and colour modes, class counts and imbalance.
- [x] Tests with small synthetic images for each check.
- [x] Shortcut check (added): does the file format, colour mode or image size give
      away the label? Added after finding this in SMC-LUD.

## Phase 3 — Duplicates and leakage
- [ ] Exact duplicates (file hash).
- [ ] Near-duplicates with perceptual hashes (e.g. pHash), with a tunable threshold.
- [ ] Near-duplicates with image embeddings (e.g. a small pretrained CNN or CLIP
      model on Colab) and cosine similarity; compare with pHash results.
- [ ] Catch copies that were flipped, rotated or saved in another format.
- [ ] Leakage: duplicates that sit in different splits (every pair of splits, any
      split names, and cross-validation folds).
- [ ] Group leakage: the same patient, video, location or other group in different
      splits. IDs come from CSV columns or a path pattern; several levels allowed.
- [ ] Time leakage: test images older than training images, when dates are given.
- [ ] No split given: report duplicate groups and suggest a safe grouped split.
- [ ] For each scenario in `docs/split_scenarios.md`, answer "problem found",
      "no problem found" or "could not check", with the reason.
- [ ] Also flag duplicates with different labels (a strong label-error signal).
- [ ] Validate on the leaky/clean pairs: CIFAR-10 vs ciFAIR-10 (duplicates) and
      SMC-LUD released vs patient-level split (patients).

## Phase 4 — Label errors
- [ ] Explain confident learning simply, then use cleanlab.
- [ ] Get out-of-sample predicted probabilities with cross-validation (Colab GPU),
      using a small pretrained model or embeddings + logistic regression.
- [ ] Rank likely label errors; show image grids with given vs suggested label.
- [ ] Validate against the published CIFAR-10 test-set label errors: how many of
      the known errors does the tool find in its top results? Report honestly.

## Phase 5 — The report and the command-line tool
- [ ] One command, e.g. `audit path/to/dataset --out report.html`.
- [ ] HTML report: summary table, each issue with counts, example images,
      thresholds used, and clear fix recommendations; looks clean and professional.
- [ ] Also a machine-readable output (CSV/JSON) listing every flagged file.
- [ ] Generate sample reports for each Phase 1 dataset into `reports/`.
      Tag `v0.1`.

## Phase 6 — Why it matters: the effect of leakage
- [ ] On one dataset (Colab), train the same simple model twice: with the
      original split, and with duplicates removed from across splits.
- [ ] Show how much the test accuracy changes. This is the main selling point
      for clients: leaked splits give scores that look better than they are.
- [ ] One clear figure and a short paragraph for the README.

## Phase 7 — Annotation workflow
- [ ] Set up Label Studio (free, open source) locally; explain it.
- [ ] Write a short, professional annotation guideline in `docs/` (class
      definitions, edge cases, examples), using a small public image sample.
- [ ] Label a small sample (classification and bounding boxes), export to
      common formats (e.g. COCO and YOLO), and add a converter script.
- [ ] A quick quality check of my own labels (re-label a random 10% later and
      measure agreement).

## Phase 8 — Polish and release
- [ ] README (see the starter README): what it finds, a screenshot of a report,
      the leakage-effect figure, validation results vs known errors, how to run,
      datasets and credits, limitations, note that it was built with AI assistance.
- [ ] Publish one sample report as a web page (GitHub Pages) for my Fiverr gig.
- [ ] CI green, remove unused code. Tag `v1.0` and create a GitHub Release.
- [ ] Short portfolio text and 3 gig-image ideas for my Fiverr gig
      "Data annotation and dataset quality checks".
