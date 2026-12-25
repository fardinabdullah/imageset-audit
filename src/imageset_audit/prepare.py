"""Download the project datasets and describe each one with manifest CSV files.

Run it with: python -m imageset_audit.prepare cifar10 smc_lud

A manifest has one row per image: path, label, split and patient_id (if known).
Paths are relative to the folder that holds the manifest.
"""

import argparse
import csv
import io
import pickle
import re
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from imageset_audit.download import fetch
from imageset_audit.splits import split_groups

FIELDS = ["path", "label", "split", "patient_id"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CIFAR_CLASSES = (
    "airplane automobile bird cat deer dog frog horse ship truck".split()  # official order
)
Row = dict[str, str]


class _ArrayUnpickler(pickle.Unpickler):
    """Read NumPy arrays only: a normal pickle file could run any code."""

    def find_class(self, module: str, name: str):
        """Allow the few names that NumPy arrays need, and refuse the rest."""
        module = module.replace("numpy._core", "numpy.core")
        if (module, name) == ("numpy.core.multiarray", "_reconstruct"):
            return np.empty(0).__reduce__()[0]
        if (module, name) in {("numpy", "ndarray"), ("numpy", "dtype")}:
            return getattr(np, name)
        if (module, name) == ("_codecs", "encode"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Refused to load {module}.{name}")


def load_cifar_batch(data: bytes) -> tuple[np.ndarray, list[int]]:
    """Return the images (N x 32 x 32 x 3) and labels of one CIFAR pickle file."""
    batch = _ArrayUnpickler(io.BytesIO(data), encoding="latin1").load()
    images = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    return images.transpose(0, 2, 3, 1), [int(label) for label in batch["labels"]]


def write_manifest(path: Path, rows: list[Row]) -> None:
    """Save manifest rows as a CSV file."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path.name}: {len(rows)} images")


def _save_images(root: Path, folder: str, split: str, batches: list[bytes]) -> list[Row]:
    """Save CIFAR images as PNG files named by their official index."""
    rows: list[Row] = []
    for data in batches:
        images, labels = load_cifar_batch(data)
        for image, number in zip(images, labels, strict=True):
            label = CIFAR_CLASSES[number]
            path = root / folder / label / f"{len(rows):05d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(path, compress_level=1)
            rows.append({"path": path.relative_to(root).as_posix(), "label": label, "split": split})
    return rows


def prepare_cifar10(root: Path, files: dict[str, Path], config: dict) -> None:
    """Write CIFAR-10 (leaky) and ciFAIR-10 (its duplicate-free partner)."""
    base = "cifar-10-batches-py"
    with tarfile.open(files["archive"]) as tar:
        names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
        batches = [tar.extractfile(f"{base}/{name}").read() for name in names]
    with zipfile.ZipFile(files["cifair"]) as archive:
        name = next(n for n in archive.namelist() if n.endswith("test_batch"))
        clean_test = archive.read(name)
    train = _save_images(root, "train", "train", batches[:5])
    write_manifest(root / "cifar10.csv", train + _save_images(root, "test", "test", [batches[5]]))
    write_manifest(
        root / "cifair10.csv", train + _save_images(root, "test_cifair", "test", [clean_test])
    )


def patient_from_path(path: Path) -> str | None:
    """Return the patient ID (such as HCC_10) from an SMC-LUD folder name."""
    return next((p for p in path.parts[:-1] if re.fullmatch(r"[A-Za-z]+_\d+", p)), None)


def smc_rows(root: Path, release: str, patients: dict[str, str]) -> list[Row]:
    """List the images of one released SMC-LUD split, with their patient IDs."""
    rows = []
    for path in sorted((root / release).rglob("*")):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            split, label = path.relative_to(root / release).parts[:2]
            rows.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "label": label,
                    "split": split.removesuffix("_clean"),
                    "patient_id": patients[path.name],
                }
            )
    return rows


def prepare_smc_lud(root: Path, files: dict[str, Path], config: dict) -> None:
    """Write the released SMC-LUD splits (leaky) and our patient-level ones."""
    with zipfile.ZipFile(files["archive"]) as archive:
        archive.extractall(root)
    originals = (root / "original_data").rglob("*")
    patients = {
        path.name: patient
        for path in originals
        if path.suffix.lower() in IMAGE_SUFFIXES and (patient := patient_from_path(path))
    }
    full = smc_rows(root, "split_for_train", patients)
    settings = config["patient_split"]
    labels = {row["patient_id"]: row["label"] for row in full}
    sizes = Counter(row["patient_id"] for row in full)
    new_split = split_groups(labels, sizes, settings["ratios"], settings["seed"])
    for name, release in (("full", "split_for_train"), ("clean", "clean_ver_for_train")):
        rows = smc_rows(root, release, patients)
        write_manifest(root / f"smc_lud_{name}_released.csv", rows)
        regrouped = [row | {"split": new_split[row["patient_id"]]} for row in rows]
        write_manifest(root / f"smc_lud_{name}_by_patient.csv", regrouped)


PREPARERS = {"cifar10": prepare_cifar10, "smc_lud": prepare_smc_lud}


def main() -> None:
    """Download and prepare the datasets named on the command line."""
    parser = argparse.ArgumentParser(description="Download and prepare the project datasets.")
    parser.add_argument("datasets", nargs="+", choices=sorted(PREPARERS))
    parser.add_argument("--config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    configs = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for name in args.datasets:
        config = configs[name]
        print(f"{config['title']} (licence: {config['licence']})")
        files = {
            key: fetch(item["url"], args.data / "downloads" / item["name"], item["sha256"])
            for key, item in config["files"].items()
        }
        root = args.data / name
        root.mkdir(parents=True, exist_ok=True)
        PREPARERS[name](root, files, config)


if __name__ == "__main__":
    main()
