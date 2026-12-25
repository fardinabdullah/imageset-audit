# imageset-audit — Dataset Quality Audit

> Find duplicates, data leakage, likely label errors and broken files in image
> datasets, before you train a model on them.

**Status:** in development. All results below come from real runs.

## Why this matters
A model is only as good as its data. Duplicate images across the training and
test sets make test scores look better than they really are, and wrong labels
teach a model the wrong thing. This tool finds those problems and explains how
to fix them, with the evidence for every finding.

## What it checks
| Check | What it finds |
|---|---|
| Duplicates | Exact copies and near copies, also when flipped, rotated, cropped or resized |
| Leakage | Copies of an image, or the same patient, object or place, in different splits |
| Wrong IDs | One image listed under two patient (or other group) IDs |
| Shortcuts | File size or type that gives away the label |
| Label errors | Labels that are likely wrong, ranked, with a suggested label |
| Basic health | Broken, blank or odd files, missing labels, uneven classes |

Every finding comes with its evidence: example images, scores and limits. The report
says "not checked" when something could not be checked.

## Quick start
```bash
git clone https://github.com/fardinabdullah/imageset-audit
cd imageset-audit
pip install -e ".[labels,embeddings]"
audit path/to/dataset --out report.html
```

The dataset can be a folder (`train/cat/001.jpg`, or `cat/001.jpg` without splits), or a
CSV file with a `path` column and optional `label`, `split` and ID columns.

| Option | Meaning |
|---|---|
| `--group patient_id` | IDs that must not be shared between splits |
| `--fast` | Skip the neural networks: quicker, but no label check and fewer near copies found |
| `--cache folder` | Keep slow results, so the next run is quick |
| `--settings file.yaml` | Change any limit in [`configs/`](configs) |

Next to the report, the tool writes `flagged_files.csv`, `summary.json` and
`suggested_split.csv`, a new split that keeps copies and groups together.

For all kinds of splits that the tool can check, see
[docs/split_scenarios.md](docs/split_scenarios.md).

## Sample reports
Real runs on public datasets. Download a file and open it in a browser:
- [SMC-LUD liver ultrasound](reports/smc_lud.html): a medical dataset with serious leakage
- [CIFAR-10](reports/cifar10.html): a popular and quite clean dataset

## Does it work? Validation
We tested the tool on problems that other people had already published.

| Test | Result |
|---|---|
| Known train/test near copies in CIFAR-10, pairs kept aside for testing | 94.7% of 132 found |
| Known label errors in the CIFAR-10 test set | 21 of 54 in the top 200 of 10,000 images |
| 300 labels changed on purpose (3%) | 88% marked "likely" wrong; 77% of that list was correct |

Real label errors are much harder to find than random ones, so treat the list as a
good place to start looking. Methods and limits are in [PROGRESS.md](PROGRESS.md).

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
