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
| Full, our patient split | 5,385 | 0 | 0 of 539 |

- Patient = original folder name (such as `HCC_10`). HCC and hemangioma patients
  are numbered separately, so a person in both classes could not be detected.
- Our split was improved in Phase 3: it now balances images, not patients, so it
  has 3,769 / 1,077 / 539 images (70/20/10) with equal class shares.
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

## Phase 3 — Duplicates and leakage (2026-12-25)

**Done**
- `duplicates.py` finds identical files, identical pixels, and near-duplicates,
  also when an image was flipped, rotated, shifted, cropped or stretched. Hashes
  and embeddings suggest pairs; a careful pixel comparison confirms them.
- Two levels: "near" (correlation 0.94 or more) and "possible" (0.90 to 0.94).
- `leakage.py` checks every pair of splits for duplicates, shared groups (such as
  patients), dates, class shares, copies with different labels, and copies with
  different group IDs. It can also suggest a safe split.
- Run: `python -m imageset_audit.leakage <dataset> --group patient_id`.

**Validation: published CIFAR-10 train/test near-duplicates**

| Method | Found, pairs used for tuning (117) | Found, pairs kept aside (132) |
|---|---|---|
| Hashes only | 45.3% | 53.8% |
| Hashes + embeddings, "near" or "possible" | 89.7% | **94.7%** |
| Hashes + embeddings, "near" only | 79.5% | 78.0% |

- The pairs kept aside were not used to choose the search settings, but we did look
  at score summaries of all known pairs while building the comparison step.
- The tool also reports 801 train/test pairs that are not on the published list. We
  looked at 32 random ones per level: almost all "near" pairs were real copies,
  and about half of the "possible" pairs were. This was a quick look by one
  reviewer (the AI assistant), so it is an estimate.

**Leaky and clean pairs**

| Dataset | Test images with a near copy in train | Including "possible" |
|---|---|---|
| CIFAR-10 | 443 of 10,000 | 641 |
| ciFAIR-10 | 230 of 10,000 | 382 |
| SMC-LUD, as released | 111 of 540 | 138 |
| SMC-LUD, our patient split | 2 of 539 | 2 |
| SMC-LUD, suggested split | 0 of 539 | 0 |

- ciFAIR-10 replaced 308 images. In CIFAR-10, 212 of them had a near copy in train;
  in ciFAIR-10 none do. The other 230 matches are images that ciFAIR kept, so it
  is probably not fully free of duplicates.
- **SMC-LUD patient IDs are not fully reliable.** 12 pairs of patient IDs share
  matching scans. Looking at the images, 8 of these pairs clearly show the same
  scan; the other 4 still need a look. This is why our patient split still leaks.
- The suggested split shows zero leaks partly because it was built with the same
  matches that are used to check it. Copies the tool misses would not be seen.

**Open questions**
- CIFAR-10 has 18 duplicate pairs with two different labels: a clue for Phase 4.
- Searching 60,000 images took 9 to 18 minutes on a busy laptop.
