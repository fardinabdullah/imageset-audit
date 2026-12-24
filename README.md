# imageset-audit — Dataset Quality Audit

> Find duplicates, data leakage, likely label errors and broken files in image
> datasets, before you train a model on them.

**Status:** in development. Results below will be filled in from real runs only.

## Why this matters
A model is only as good as its data. Duplicate images across the training and
test sets make test scores look better than they really are, and wrong labels
teach a model the wrong thing. This tool finds those problems and explains how
to fix them, with the evidence for every finding.

## What it checks
| Check | What it finds |
|---|---|
| Basic health | Corrupt or unreadable files, blank images, odd sizes or formats, class imbalance |
| Duplicates | Exact copies and near-duplicates (perceptual hashes and image embeddings) |
| Leakage | The same or nearly the same image in different splits |
| Label errors | Images whose label is likely wrong (confident learning with cleanlab) |

## Quick start
```bash
pip install -r requirements.txt
pip install --no-deps -e .
audit path/to/dataset --out report.html
```
*(Exact command to be confirmed when the tool is built.)*

## Sample reports
- *Coming soon: links to real sample reports.*

## Does it work? Validation
- *Coming soon: how many published, known label errors and duplicates the tool
  finds on public datasets.*

## The effect of leakage
- *Coming soon: test accuracy with and without cross-split duplicates.*

## Annotation workflow
Annotation guidelines, a Label Studio setup and export to common formats
(COCO, YOLO): see `docs/`.

## Limitations
- Label checks flag *likely* errors; a human should confirm them.
- Near-duplicate thresholds depend on the dataset and are reported with every result.

## Datasets and credits
Each dataset belongs to its creators and is used under its licence. No datasets
are redistributed in this repository; a script downloads them from their official
sources.

| Dataset | Used for | Licence |
|---|---|---|
| [SMC-LUD](https://doi.org/10.6084/m9.figshare.29755535.v1) liver ultrasound, Tak et al. 2026 ([paper](https://doi.org/10.1038/s41597-026-07023-7)) | Patient leakage | CC BY 4.0 |
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), Krizhevsky 2009 | Duplicates, label errors | No explicit licence found; citation requested |
| [ciFAIR-10](https://cvjena.github.io/cifair/), Barz and Denzler 2020 | Duplicate-free comparison | No explicit licence found; citation requested |
| [Label error list](https://github.com/cleanlab/label-errors), Northcutt et al. 2021 | Checking our label results | Apache-2.0 |

To download and prepare them (about 1.7 GB):

```bash
python -m imageset_audit.prepare cifar10 smc_lud
```

## About
Built by Fardin Abdullah, with AI assistance, as a learning and portfolio project.
Need your dataset checked? *(Fiverr / Upwork / email links to be added.)*

## License
MIT
