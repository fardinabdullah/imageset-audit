"""Load image datasets from folders or CSV files into one simple table.

Every loader returns a table with one row per image and these columns:
`path` (as written in the dataset), `file` (full location), `label` and `split`.
Other CSV columns, such as `patient_id`, are kept.
"""

from pathlib import Path

import pandas as pd

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "dev", "test", "testing"}


def load_dataset(source: Path) -> pd.DataFrame:
    """Load a dataset from a folder or from a CSV file."""
    if source.is_dir():
        return load_folder(source)
    if source.suffix.lower() == ".csv":
        return load_csv(source)
    raise ValueError(f"Expected a folder or a .csv file, got: {source}")


def load_folder(root: Path) -> pd.DataFrame:
    """Load `class/image` or `split/class/image` folders.

    The first folder is read as the split only when every top folder has a
    common split name, such as train, val or test.
    """
    found = (path.relative_to(root) for path in root.rglob("*"))
    paths = [p for p in found if p.suffix.lower() in IMAGE_SUFFIXES and not _is_hidden(p)]
    paths.sort(key=Path.as_posix)  # the same order on Windows and Linux
    if not paths:
        raise ValueError(f"No images found in {root}")
    has_splits = all(len(p.parts) > 1 and p.parts[0].lower() in SPLIT_NAMES for p in paths)
    rows = []
    for path in paths:
        folders = list(path.parts[:-1])
        split = folders.pop(0) if has_splits else ""
        label = folders[0] if folders else ""
        rows.append(
            {"path": path.as_posix(), "file": str(root / path), "label": label, "split": split}
        )
    return pd.DataFrame(rows)


def load_csv(source: Path) -> pd.DataFrame:
    """Load a CSV with a `path` column, and optional `label` and `split` columns.

    Paths are relative to the folder of the CSV file, unless they are absolute.
    """
    # keep_default_na=False: a class called "NA" or "None" must stay a normal name.
    table = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if "path" not in table.columns:
        raise ValueError(f"{source.name} needs a 'path' column. It has: {list(table.columns)}")
    if table.empty:
        raise ValueError(f"{source.name} has no rows")
    for column in ("label", "split"):
        if column not in table.columns:
            table[column] = ""
    table["file"] = [str(source.parent / path) for path in table["path"]]
    return table


def _is_hidden(path: Path) -> bool:
    """Return True for hidden files and the extra files that macOS adds to zips."""
    return any(part.startswith(".") or part == "__MACOSX" for part in path.parts)
