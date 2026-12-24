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
Each dataset used here belongs to its creators and is used under its licence.
No datasets are redistributed in this repository. *(List to be added.)*

## About
Built by Fardin Abdullah, with AI assistance, as a learning and portfolio project.
Need your dataset checked? *(Fiverr / Upwork / email links to be added.)*

## License
MIT
