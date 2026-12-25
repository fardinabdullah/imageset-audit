"""Run every check on one dataset and collect the results."""

import hashlib
import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from imageset_audit.checks import dataset_findings, image_findings, inspect_images
from imageset_audit.duplicates import combine_pairs, fingerprint_all
from imageset_audit.io import load_dataset
from imageset_audit.label_errors import COLUMNS as LABEL_COLUMNS
from imageset_audit.label_errors import find_label_errors
from imageset_audit.leakage import (
    add_group_from_path,
    check_leakage,
    related_groups,
    suggest_split,
)

CONFIG_NAMES = ("checks", "leakage", "label_errors")
REPOSITORY_CONFIGS = Path(__file__).parents[2] / "configs"


@dataclass
class Audit:
    """All results of one dataset audit."""

    images: pd.DataFrame  # one row per image, with its measurements
    findings: pd.DataFrame  # basic problems: check, path, detail
    pairs: pd.DataFrame  # duplicate pairs, as positions i and j
    leakage: pd.DataFrame  # one row per leakage check and pair of splits
    label_errors: pd.DataFrame  # likely label errors, most suspicious first
    label_summary: dict
    suggested_split: pd.Series
    used_embeddings: bool
    settings: dict


def load_settings(folder: Path = REPOSITORY_CONFIGS, extra: Path | None = None) -> dict:
    """Read the default settings, and replace those named in the `extra` file."""
    settings = {
        name: yaml.safe_load((folder / f"{name}.yaml").read_text(encoding="utf-8"))
        for name in CONFIG_NAMES
    }
    settings["report"] = {}
    if extra:
        _merge(settings, yaml.safe_load(extra.read_text(encoding="utf-8")) or {})
    return settings


def _merge(base: dict, changes: dict, where: str = "") -> None:
    """Copy `changes` into `base`. An unknown name is an error, to catch typing mistakes."""
    for key, value in changes.items():
        if (
            where != "report."
            and not where.startswith("leakage.group_patterns")
            and key not in base
        ):
            raise ValueError(f"Unknown setting: {where}{key}")
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value, f"{where}{key}.")
        else:
            base[key] = value


class Cache:
    """Keep slow results on disk, so a second audit of the same files is quick."""

    def __init__(self, folder: Path | None, files: list[str]) -> None:
        """Use a sub-folder named after the files, their sizes and their dates."""
        self.folder = folder / _files_key(files) if folder else None

    def get(self, name: str, make: Callable[[], np.ndarray | pd.DataFrame]):
        """Return the saved result called `name`, or make and save it."""
        if self.folder is None:
            return make()
        array, table = self.folder / f"{name}.npy", self.folder / f"{name}.pkl"
        if array.exists():
            return np.load(array)
        if table.exists():
            return pd.read_pickle(table)
        result = make()
        self.folder.mkdir(parents=True, exist_ok=True)
        if isinstance(result, np.ndarray):
            np.save(array, result)
        else:
            result.to_pickle(table)
        return result


def _files_key(files: list[str]) -> str:
    """Return a short code that changes when any file changes."""
    digest = hashlib.sha256()
    for file in files:
        path = Path(file)
        stat = path.stat() if path.is_file() else None
        digest.update(f"{path.resolve()}|{stat and (stat.st_size, stat.st_mtime_ns)}\n".encode())
    return digest.hexdigest()[:16]


def _settings_key(settings: dict) -> str:
    return hashlib.sha256(repr(sorted(settings.items())).encode()).hexdigest()[:8]


def run_audit(
    source: Path,
    settings: dict,
    cache_folder: Path | None = None,
    embeddings: bool = True,
    log: Callable[[str], None] = print,
) -> Audit:
    """Run every check on a folder or CSV dataset.

    Args:
        source: The dataset folder, or a CSV file with a `path` column.
        settings: See `load_settings`.
        cache_folder: Where slow results are kept; None keeps nothing.
        embeddings: Use neural networks: finds more duplicates, and is needed for
            the label check, but is slow without a GPU.
        log: Called with a short message before each step.
    """
    table = add_group_from_path(load_dataset(source), settings["leakage"]["group_patterns"])
    files = table["file"].tolist()
    cache = Cache(cache_folder, files)
    checks, leakage = settings["checks"], settings["leakage"]

    log(f"Checking {len(table)} images: files, sizes and colours")
    measured_key = f"measured-{_settings_key({'t': checks['blank_tolerance']})}"
    measured = cache.get(
        measured_key,
        lambda: inspect_images(table[["path", "file"]], checks).drop(columns=["path", "file"]),
    )
    images = table.drop(columns=measured.columns, errors="ignore").join(measured)
    rows = [*image_findings(images, checks), *dataset_findings(images, checks)]
    findings = pd.DataFrame(rows, columns=["check", "path", "detail"])

    log("Making fingerprints of the images")
    if cache.folder and (cache.folder / "thumbs.npy").exists():
        hashes, thumbs = cache.get("hashes", pd.DataFrame), cache.get("thumbs", lambda: None)
    else:
        hashes, thumbs = fingerprint_all(files)
        cache.get("hashes", lambda: hashes)
        cache.get("thumbs", lambda: thumbs)

    vectors = None
    if embeddings:
        log("Describing the images with a neural network (slow without a GPU)")
        vectors = cache.get("resnet18", lambda: _embed(files, 224, "resnet18"))
    log("Searching for duplicates")
    pairs_key = f"pairs-{embeddings}-{_settings_key(leakage['duplicates'])}"
    pairs = cache.get(
        pairs_key, lambda: combine_pairs(hashes, thumbs, leakage["duplicates"], vectors)
    )

    log("Checking for leakage between splits")
    answers = check_leakage(table, pairs, leakage)
    columns = leakage["group_columns"]
    suggested = suggest_split(table, pairs, columns, leakage["suggested_split"])

    log("Checking the labels")
    errors, summary = _check_labels(table, pairs, settings, cache, embeddings)
    return Audit(images, findings, pairs, answers, errors, summary, suggested, embeddings, settings)


def _embed(files: list[str], size: int, model: str) -> np.ndarray:
    from imageset_audit.embeddings import embed_images  # needs PyTorch

    return embed_images(files, size, model)


def _check_labels(
    table: pd.DataFrame, pairs: pd.DataFrame, settings: dict, cache: Cache, embeddings: bool
) -> tuple[pd.DataFrame, dict]:
    """Run the label check, or say why it was not possible."""
    reason = ""
    if not embeddings:
        reason = "the neural network step was switched off"
    elif importlib.util.find_spec("cleanlab") is None:
        reason = "the cleanlab library is not installed"
    elif (table["label"] == "").all():
        reason = "the dataset has no labels"
    if reason:
        return pd.DataFrame(columns=LABEL_COLUMNS), {"status": "not_checked", "detail": reason}
    chosen = settings["label_errors"]
    side, model = chosen["image_side"], chosen["model"]
    vectors = cache.get(f"{model}-{side}", lambda: _embed(table["file"].tolist(), side, model))
    groups = related_groups(table, pairs, settings["leakage"]["group_columns"])
    return find_label_errors(table, vectors, groups, chosen)
