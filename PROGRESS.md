# PROGRESS.md

One short entry per phase: date, what was done, key results, open questions.

## Phase 0 — Setup and name (2026-12-24)

**Done**
- Chose the name `imageset-audit` (Python package: `imageset_audit`). It was free
  on PyPI, and a GitHub name search found no repo with it.
- Created the project structure, a Python 3.12 virtual environment, pinned
  requirements, the MIT licence, pre-commit hooks and a first small test.
- Created the public repo https://github.com/fardinabdullah/imageset-audit with
  one Issue per phase (Phase N is Issue N+1).

**Key results**
- 8 tests pass locally; CI passes on Python 3.10 and 3.12.
- The modules in `src/imageset_audit/` are placeholders. No check is built yet.

**Open questions**
- Phase 1: which datasets to use, after checking links, sizes and licences.

## Phase 1 — Choose the datasets (2026-12-24)

**Done**
- Chose leaky/clean pairs: the leaky one tests that the tool finds a known
  problem, and the clean one tests that it stays quiet when that problem is gone.
- Wrote the download and prepare code (`python -m imageset_audit.prepare`), with
  pinned SHA-256 checksums and one manifest CSV per dataset version.
- Wrote `docs/split_scenarios.md` and extended Phase 3 to cover image, group
  (patient, video, location, ...), time and cross-validation leakage.

**Key results** (measured on the prepared data)

| SMC-LUD split | Images | Test patients also in train | Test images from those patients |
|---|---|---|---|
| Full, as released | 5,385 | 337 of 360 | 512 of 540 (94.8%) |
| Without calipers, as released | 2,656 | 153 of 194 | 221 of 268 (82.5%) |
| Full, our patient split | 5,385 | 0 of 101 | 0 of 707 |

- Patient = original folder name (such as `HCC_10`). HCC and hemangioma patients
  are numbered separately, so a person in both classes could not be detected.
- Our split divides patients 70/20/10. Image shares differ a little, because some
  patients have more images.
- CIFAR-10: 50,000 train and 10,000 test images. ciFAIR-10 replaces 308 test
  images, including all 286 listed train/test pairs (249 near-duplicates and 37
  "very similar" pairs).
- All 275 entries in the published label-error list match our image numbers and
  labels. For 54 of them, most reviewers did not support the given label.

**Open questions**
- CIFAR-10 and ciFAIR-10 images have no explicit licence that we could find, so
  reports should show only a few small examples, with credit.
- "Clean" means clean for one known problem only. ciFAIR-10 can still have label
  errors, and our patient split can still have similar images.

## Phase 2 — Basic checks (2026-12-25)

**Done**
- `io.py` loads class folders, split/class folders, or a CSV.
- `checks.py` finds unreadable, blank, very small, very large, oddly shaped,
  wrongly named and EXIF-rotated images; rare formats and colour modes; missing
  labels, look-alike class names, small, missing or uneven classes; images listed
  twice; and "shortcuts" (file properties that give away the label).
- Limits are in `configs/checks.yaml`. Run: `python -m imageset_audit.checks <dataset>`.

**Key results** (real runs)

| Dataset | Images | Findings |
|---|---|---|
| SMC-LUD, full release | 5,385 | 2: file format and image size give away the label |
| CIFAR-10 | 60,000 | 0 (run before the shortcut check was added; it has one format and one size) |

- **SMC-LUD shortcut:** all 2,716 HCC images are 512x512, and none of the 2,669
  hemangioma images are. Size alone separates the two classes in every image. All
  1,554 PNG files are HCC. Checked a second way, from the raw file headers of 600
  random images.
- The tool reports 99.0% for size, not 100%, because it does not trust sizes that
  have fewer than 20 images.
- A model does not see the file size directly. But resizing non-square images to a
  square stretches only one class, so it may still learn the difference. We have
  not tested this yet.
- A published audit of SMC-LUD (Research Square rs-10755856) also has "native image
  geometry" in its title, so this is not presented as our discovery.

**Open questions**
- Does the shortcut change test accuracy? This could be tested in Phase 6.
