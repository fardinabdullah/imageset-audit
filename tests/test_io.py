"""Tests for loading datasets from folders and CSV files."""

from pathlib import Path

import pytest

from imageset_audit.io import load_dataset


def add_files(root: Path, *names: str) -> None:
    """Create empty files, with their folders."""
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()


def test_folder_per_class(tmp_path: Path) -> None:
    """The first folder is the label; other files and hidden files are ignored."""
    add_files(tmp_path, "cat/1.jpg", "dog/deep/2.PNG", "notes.txt", "cat/._1.jpg", "__MACOSX/3.jpg")
    table = load_dataset(tmp_path)
    assert table["path"].tolist() == ["cat/1.jpg", "dog/deep/2.PNG"]
    assert table["label"].tolist() == ["cat", "dog"]
    assert table["split"].tolist() == ["", ""]


def test_folder_with_splits(tmp_path: Path) -> None:
    """Top folders with split names are read as splits."""
    add_files(tmp_path, "Train/cat/1.jpg", "test/dog/2.jpg")
    table = load_dataset(tmp_path)
    assert table["split"].tolist() == ["Train", "test"]
    assert table["label"].tolist() == ["cat", "dog"]


def test_class_called_test_is_not_a_split(tmp_path: Path) -> None:
    """One folder called 'test' next to normal classes is a class."""
    add_files(tmp_path, "test/1.jpg", "cat/2.jpg")
    assert set(load_dataset(tmp_path)["label"]) == {"test", "cat"}


def test_csv_keeps_extra_columns_and_names_like_na(tmp_path: Path) -> None:
    """A class called 'NA' is a normal name, and patient IDs keep leading zeros."""
    source = tmp_path / "data.csv"
    source.write_text("path,label,patient_id\nimg/1.jpg,NA,007\n", encoding="utf-8")
    row = load_dataset(source).iloc[0]
    assert (row["label"], row["split"], row["patient_id"]) == ("NA", "", "007")
    assert Path(row["file"]) == tmp_path / "img/1.jpg"


def test_clear_errors(tmp_path: Path) -> None:
    """Bad input gives a clear message."""
    with pytest.raises(ValueError, match="No images"):
        load_dataset(tmp_path)
    source = tmp_path / "data.csv"
    source.write_text("name\n1.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'path' column"):
        load_dataset(source)
    with pytest.raises(ValueError, match="folder or a .csv"):
        load_dataset(tmp_path / "data.xlsx")
