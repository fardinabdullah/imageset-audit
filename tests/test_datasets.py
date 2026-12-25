"""Tests for downloading, splitting and preparing datasets."""

import csv
import hashlib
import os
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest

from imageset_audit.download import fetch
from imageset_audit.prepare import load_cifar_batch, prepare_smc_lud
from imageset_audit.splits import split_groups

RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}


def test_fetch_saves_a_file_with_the_right_checksum(tmp_path: Path) -> None:
    """A correct download is kept under its final name."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"hello")
    target = tmp_path / "out" / "file.txt"
    fetch(source.as_uri(), target, hashlib.sha256(b"hello").hexdigest())
    assert target.read_bytes() == b"hello"


def test_fetch_refuses_a_wrong_checksum(tmp_path: Path) -> None:
    """A changed or broken download is an error and leaves no file behind."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"changed")
    target = tmp_path / "out" / "file.txt"
    with pytest.raises(ValueError, match="checksum"):
        fetch(source.as_uri(), target, "0" * 64)
    assert list(target.parent.iterdir()) == []


def test_split_groups_uses_every_group_and_is_repeatable() -> None:
    """Every patient gets one split, with the requested share in each class."""
    groups = {f"{label}_{i}": label for label in ("A", "B") for i in range(100)}
    sizes = dict.fromkeys(groups, 1)
    result = split_groups(groups, sizes, RATIOS, seed=1)
    assert result.keys() == groups.keys()
    assert result == split_groups(groups, sizes, RATIOS, seed=1)
    for label in ("A", "B"):
        splits = [split for group, split in result.items() if group.startswith(label)]
        assert [splits.count(name) for name in RATIOS] == [70, 20, 10]


def test_split_groups_balances_images_not_patients() -> None:
    """Patients with very different numbers of images still give a 70/20/10 split."""
    sizes = {f"p{i}": 1 + i % 9 for i in range(120)}
    result = split_groups(dict.fromkeys(sizes, "A"), sizes, RATIOS, seed=1)
    for name, ratio in RATIOS.items():
        images = sum(sizes[group] for group, split in result.items() if split == name)
        assert abs(images / sum(sizes.values()) - ratio) < 0.02


def test_split_groups_refuses_bad_ratios() -> None:
    """Shares that do not add up to 1 are an error."""
    with pytest.raises(ValueError, match="add up"):
        split_groups({"a": "A"}, {"a": 1}, {"train": 0.5}, seed=1)


def test_cifar_batch_has_the_right_shape_and_channel_order() -> None:
    """CIFAR stores all red values first, then green, then blue."""
    pixels = np.zeros((2, 3072), dtype=np.uint8)
    pixels[0, :1024] = 255
    images, labels = load_cifar_batch(pickle.dumps({"data": pixels, "labels": [3, 5]}))
    assert images.shape == (2, 32, 32, 3)
    assert images[0, 0, 0].tolist() == [255, 0, 0]
    assert labels == [3, 5]


def test_cifar_loader_refuses_code_in_a_pickle() -> None:
    """A harmful pickle file is refused instead of being run."""

    class Harmful:
        def __reduce__(self):
            return os.getcwd, ()

    with pytest.raises(pickle.UnpicklingError, match="Refused"):
        load_cifar_batch(pickle.dumps(Harmful()))


def test_smc_lud_manifests_find_patients_and_fix_the_leak(tmp_path: Path) -> None:
    """The released split leaks patients in this example; the new one does not."""
    archive = tmp_path / "smc.zip"
    with zipfile.ZipFile(archive, "w") as out:
        for patient in range(20):
            for number, split in enumerate(("train", "test")):
                name = f"{patient}_{number}.jpg"
                out.writestr(f"original_data/HCC/HCC_clean/HCC_{patient}/{name}", b"x")
                out.writestr(f"split_for_train/{split}/HCC/{name}", b"x")
                out.writestr(f"clean_ver_for_train/{split}_clean/HCC/{name}", b"x")
    root = tmp_path / "smc_lud"
    root.mkdir()
    config = {"patient_split": {"seed": 1, "ratios": RATIOS}}
    prepare_smc_lud(root, {"archive": archive}, config)

    def shared_patients(name: str) -> int:
        with (root / name).open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 40
        found = {s: {r["patient_id"] for r in rows if r["split"] == s} for s in ("train", "test")}
        return len(found["train"] & found["test"])

    assert shared_patients("smc_lud_clean_released.csv") == 20
    assert shared_patients("smc_lud_clean_by_patient.csv") == 0
