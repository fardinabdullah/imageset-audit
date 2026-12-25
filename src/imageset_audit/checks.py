"""Check for corrupt, blank or odd images and class imbalance.

Run it with: python -m imageset_audit.checks path/to/dataset
"""

import argparse
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from imageset_audit.io import load_dataset

EXPECTED_FORMATS = {
    ".jpg": {"JPEG", "MPO"},
    ".jpeg": {"JPEG", "MPO"},
    ".png": {"PNG"},
    ".bmp": {"BMP"},
    ".gif": {"GIF"},
    ".tif": {"TIFF"},
    ".tiff": {"TIFF"},
    ".webp": {"WEBP"},
}
EXIF_ORIENTATION = 0x0112
Finding = dict[str, str]


def uniform_share(pixels: np.ndarray, tolerance: float) -> float:
    """Return the share of pixels that are close to the typical (median) colour.

    A plain image gives about 1.0. Large images are thinned out first, because
    a regular sample of the pixels is enough and much faster.
    """
    step = max(1, max(pixels.shape[:2]) // 512)
    channels = pixels.shape[2] if pixels.ndim == 3 else 1
    sample = pixels[::step, ::step].reshape(-1, channels)
    if pixels.dtype == np.uint8:
        near = [_near_median(sample[:, channel], tolerance) for channel in range(channels)]
        return float(np.logical_and.reduce(near).mean())
    # Other types, for example 16-bit medical images.
    sample = sample.astype(np.float32)
    tolerance = tolerance / 255 * max(float(np.abs(sample).max()), 1.0)
    near = np.abs(sample - np.median(sample, axis=0)) <= tolerance
    return float(near.all(axis=1).mean())


def _near_median(values: np.ndarray, tolerance: float) -> np.ndarray:
    """Say which 8-bit values are close to their median, found by counting (fast)."""
    counts = np.cumsum(np.bincount(values, minlength=256))
    middle = [
        np.searchsorted(counts, place + 1) for place in ((len(values) - 1) // 2, len(values) // 2)
    ]
    return (np.abs(np.arange(256) - np.mean(middle)) <= tolerance)[values]


def inspect_image(file: str, tolerance: float) -> dict:
    """Open one image fully and measure it. Problems are returned, not raised."""
    path = Path(file)
    facts = dict.fromkeys(("error", "format", "mode"), "")
    facts |= {"width": 0, "height": 0, "uniform_share": np.nan, "orientation": 1}
    if not path.is_file():
        return facts | {"error": "file not found"}
    if path.stat().st_size == 0:
        return facts | {"error": "file is empty"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(path) as image:
                facts |= {"format": image.format, "mode": image.mode}
                facts |= {"width": image.width, "height": image.height}
                facts["orientation"] = image.getexif().get(EXIF_ORIENTATION, 1)
                image.load()  # opening reads only the header; this reads every pixel
                if image.mode in ("P", "PA", "CMYK", "YCbCr", "LAB", "HSV"):
                    image = image.convert("RGB")
                facts["uniform_share"] = uniform_share(np.asarray(image), tolerance)
    except Exception as error:  # a broken file can fail in many ways; keep the reason
        facts["error"] = f"{type(error).__name__}: {str(error).replace(file, path.name)}"
    return facts


def inspect_images(table: pd.DataFrame, settings: dict, workers: int = 4) -> pd.DataFrame:
    """Measure every image and add the results to the table as new columns."""
    tolerance = settings["blank_tolerance"]
    with ThreadPoolExecutor(workers) as pool:
        facts = list(pool.map(lambda file: inspect_image(file, tolerance), table["file"]))
    measured = pd.DataFrame(facts, index=table.index)
    # Our measurements replace any CSV columns with the same name, such as "width".
    return table.drop(columns=measured.columns, errors="ignore").join(measured)


def image_findings(images: pd.DataFrame, settings: dict) -> Iterator[Finding]:
    """Report each image that is broken, blank, or has an unusual size or format."""
    for row in images.itertuples():

        def found(check: str, detail: str, path: str = row.path) -> Finding:
            return {"check": check, "path": path, "detail": detail}

        if row.error:
            yield found("unreadable", row.error)
            continue
        size = f"{row.width}x{row.height}"
        short, long = sorted((row.width, row.height))
        if row.uniform_share >= settings["blank_share"]:
            yield found("blank", f"{row.uniform_share:.1%} of pixels have nearly the same colour")
        if short < settings["min_side"]:
            yield found("too_small", size)
        if long > settings["max_side"]:
            yield found("too_large", size)
        if long / short > settings["max_aspect_ratio"]:
            yield found("odd_shape", f"{size}, ratio {long / short:.1f}")
        suffix = Path(row.path).suffix.lower()
        if row.format not in EXPECTED_FORMATS.get(suffix, {row.format}):
            yield found("wrong_extension", f"named {suffix} but is really {row.format}")
        if row.orientation not in (0, 1):
            yield found("rotated_by_exif", f"EXIF orientation {row.orientation}")


def dataset_findings(images: pd.DataFrame, settings: dict) -> Iterator[Finding]:
    """Report problems of the dataset as a whole: formats, listing and classes."""

    def found(check: str, detail: str, path: str = "") -> Finding:
        return {"check": check, "path": path, "detail": detail}

    readable = images[images["error"] == ""]
    for column, name in (("format", "file format"), ("mode", "colour mode")):
        counts = readable[column].value_counts()
        for value, count in counts[counts / max(len(readable), 1) < settings["rare_share"]].items():
            yield found(f"rare_{column}", f"{name} {value}: {count} of {len(readable)} images")
    for path, group in images[images.duplicated("path", keep=False)].groupby("path"):
        places = sorted({f"{r.split or '-'}/{r.label or '-'}" for r in group.itertuples()})
        yield found("listed_twice", f"{len(group)} rows, as {', '.join(places)}", path)
    yield from class_findings(images, settings, found)
    yield from shortcut_findings(readable, settings, found)


def shortcut_findings(images: pd.DataFrame, settings: dict, found) -> Iterator[Finding]:
    """Report file properties that give away the label.

    Example: if every PNG is "sick", a model may learn traces of the file type
    instead of the disease. We guess the most common label for each value (such
    as PNG) and compare that with always guessing the largest class. Values with
    few images are not trusted, so they get the largest class as their guess.
    """
    labelled = images[images["label"].str.strip() != ""]
    if labelled["label"].nunique() < 2:
        return
    size = labelled["width"].astype(str) + "x" + labelled["height"].astype(str)
    largest = labelled["label"].mode()[0]
    baseline = (labelled["label"] == largest).mean()
    for name, values in (
        ("format", labelled["format"]),
        ("mode", labelled["mode"]),
        ("size", size),
    ):
        table = pd.crosstab(values, labelled["label"])
        enough = table.sum(axis=1) >= settings["min_class_images"]
        right = table[enough].max(axis=1).sum() + table.loc[~enough, largest].sum()
        accuracy = right / len(labelled)
        if accuracy - baseline >= settings["shortcut_gain"]:
            top = table[enough].sum(axis=1).nlargest(3).index
            parts = [f"{v}: " + ", ".join(f"{n} {c}" for c, n in table.loc[v].items()) for v in top]
            yield found(
                "label_shortcut",
                f"guessing the label from {name} alone is right for {accuracy:.1%} of images, "
                f"compared with {baseline:.1%} for the largest class ({'; '.join(parts)})",
            )


def class_findings(images: pd.DataFrame, settings: dict, found) -> Iterator[Finding]:
    """Report missing labels, look-alike class names, and small or uneven classes."""
    unlabelled = images[images["label"].str.strip() == ""]
    if len(unlabelled) == len(images):
        yield found("not_checked", "class balance: the dataset has no labels")
        return
    for path in unlabelled["path"]:
        yield found("missing_label", "no label given", path)
    labelled = images[images["label"].str.strip() != ""]
    names = pd.Series(labelled["label"].unique())
    for _, same in names.groupby(names.str.strip().str.lower()):
        if len(same) > 1:
            yield found("similar_class_names", " / ".join(repr(name) for name in sorted(same)))
    for split, part in labelled.groupby("split"):
        where = f"split '{split}'" if split else "dataset"
        counts = part["label"].value_counts().reindex(sorted(names), fill_value=0)
        for name in counts[counts == 0].index:
            yield found("missing_class", f"{where}: no images of class '{name}'")
        present = counts[counts > 0]
        for name, count in present[present < settings["min_class_images"]].items():
            yield found("small_class", f"{where}: class '{name}' has {count} images")
        ratio = present.max() / present.min()
        if ratio > settings["max_imbalance_ratio"]:
            yield found(
                "class_imbalance",
                f"{where}: '{present.idxmax()}' has {present.max()} images, "
                f"'{present.idxmin()}' has {present.min()} ({ratio:.1f} times fewer)",
            )


def run_checks(table: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every basic check.

    Returns:
        The measured images (one row each), and the findings (one row per problem).
    """
    images = inspect_images(table, settings)
    findings = [*image_findings(images, settings), *dataset_findings(images, settings)]
    return images, pd.DataFrame(findings, columns=["check", "path", "detail"])


def main() -> None:
    """Check one dataset and print a short summary."""
    parser = argparse.ArgumentParser(description="Run the basic checks on an image dataset.")
    parser.add_argument("dataset", type=Path, help="a folder, or a CSV with a 'path' column")
    parser.add_argument("--config", type=Path, default=Path("configs/checks.yaml"))
    parser.add_argument("--out", type=Path, help="folder for images.csv and findings.csv")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    images, findings = run_checks(load_dataset(args.dataset), settings)
    print(f"Images: {len(images)}")
    print(images.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())
    sides = images.loc[images["error"] == "", ["width", "height"]]
    print(f"Sizes: {sides.min().tolist()} to {sides.max().tolist()} (smallest/largest sides)")
    for column in ("format", "mode"):
        print(f"{column}: {images[column].value_counts().to_dict()}")
    print(f"\nFindings: {len(findings)}")
    for check, group in findings.groupby("check"):
        print(f"\n{check}: {len(group)}")
        for row in group.head(5).itertuples():
            print(f"  {row.path} {row.detail}".rstrip())
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        images.to_csv(args.out / "images.csv", index=False)
        findings.to_csv(args.out / "findings.csv", index=False)


if __name__ == "__main__":
    main()
