"""Tests for the leakage checks, with small tables."""

from pathlib import Path

import pandas as pd
import yaml

from imageset_audit.leakage import (
    add_group_from_path,
    check_leakage,
    class_share_shift,
    conflict_status,
    duplicate_leakage,
    group_leakage,
    id_conflict_answer,
    linked_images,
    suggest_split,
    time_leakage,
)

SETTINGS = yaml.safe_load(Path("configs/leakage.yaml").read_text(encoding="utf-8"))


def table(splits: str, labels: str = "", **columns) -> pd.DataFrame:
    """Build a table from short codes: 'a a b' means splits a, a and b."""
    names = splits.split()
    data = {"path": [f"{n}.png" for n in range(len(names))], "split": names}
    return pd.DataFrame(data | {"label": labels.split() or ["x"] * len(names)} | columns)


def pairs(*rows: tuple[int, int, str]) -> pd.DataFrame:
    """Build a pair table from (i, j, kind)."""
    return pd.DataFrame(rows, columns=["i", "j", "kind"])


def statuses(answers: list[dict]) -> list[str]:
    """Return only the status of each answer."""
    return [row["status"] for row in answers]


def test_duplicates_are_checked_for_every_pair_of_splits() -> None:
    """Any split names work, including cross-validation folds."""
    data = table("fold1 fold2 fold3 fold3")
    result = duplicate_leakage(data, pairs((0, 1, "same_file"), (2, 3, "near")))
    assert [(r["splits"], r["status"]) for r in result] == [
        ("fold1 / fold2", "problem"),
        ("fold1 / fold3", "ok"),
        ("fold2 / fold3", "ok"),
    ]


def test_copies_of_copies_count_but_lookalike_chains_do_not() -> None:
    """Image 2 is an exact copy of 1; image 3 only looks like 2's lookalike."""
    data = table("train test test test")
    links = pairs((0, 1, "near"), (1, 2, "same_file"), (1, 3, "near"))
    assert linked_images(data, links, "test", "train").tolist() == [False, True, True, False]


def test_weak_matches_ask_for_a_review() -> None:
    """A 'possible' pair is not called a problem, but it is not called ok."""
    result = duplicate_leakage(table("train test"), pairs((0, 1, "possible")))
    assert statuses(result) == ["review"]


def test_patient_leakage() -> None:
    """A shared patient is a problem; missing IDs are never called ok."""
    assert statuses(group_leakage(table("train test", p=["1", "1"]), "p")) == ["problem"]
    assert statuses(group_leakage(table("train test", p=["1", "2"]), "p")) == ["ok"]
    assert statuses(group_leakage(table("train test test", p=["1", "2", ""]), "p")) == [
        "not_checked"
    ]
    assert statuses(group_leakage(table("train test"), "p")) == ["not_checked"]


def test_same_image_with_two_patient_ids() -> None:
    """A duplicate pair with different IDs shows that the IDs are not reliable."""
    data = table("train test test", p=["7", "9", "9"])
    bad = id_conflict_answer(data, pairs((0, 1, "near")), "p")
    assert (bad["status"], "7 = 9" in bad["detail"]) == ("problem", True)
    assert id_conflict_answer(data, pairs((1, 2, "near")), "p")["status"] == "ok"
    assert id_conflict_answer(data, pairs(), "q")["status"] == "not_checked"


def test_group_id_from_path() -> None:
    """IDs are read from the path; no match gives an empty ID."""
    data = table("a a").assign(path=["scans/patient_12/a.png", "other/b.png"])
    result = add_group_from_path(data, {"patient_id": "(patient_[0-9]+)"})
    assert result["patient_id"].tolist() == ["patient_12", ""]


def test_time_leakage() -> None:
    """Test images must be newer than every training image."""
    good = table("train train test", day=["2020-01-01", "2020-02-01", "2020-03-01"])
    bad = good.assign(day=["2020-01-01", "2020-04-01", "2020-03-01"])
    assert statuses(time_leakage(good, "day", "train")) == ["ok"]
    assert statuses(time_leakage(bad, "day", "train")) == ["problem"]
    assert statuses(time_leakage(good.assign(day="?"), "day", "train")) == ["not_checked"]


def test_class_share_shift() -> None:
    """Very different class shares between splits are a problem."""
    assert statuses(class_share_shift(table("a a b b", "x y x y"), 0.1)) == ["ok"]
    assert statuses(class_share_shift(table("a a b b", "x x x y"), 0.1)) == ["problem"]


def test_suggested_split_has_no_leak() -> None:
    """Duplicates and patients stay together, even when linked through each other."""
    count = 200
    data = table("none " * count, p=[str(n // 4) for n in range(count)])
    links = pairs(*((n, n + 4, "near") for n in range(0, count - 4, 8)))
    split = suggest_split(data, links, ["p"], SETTINGS["suggested_split"])
    fixed = data.assign(split=split)
    assert set(split) == {"train", "val", "test"}
    assert set(statuses(group_leakage(fixed, "p"))) == {"ok"}
    assert set(statuses(duplicate_leakage(fixed, links))) == {"ok"}


def test_all_checks_without_splits_or_ids() -> None:
    """With only images and labels, the split checks say 'not_checked', not 'ok'."""
    data = table("a a", "x y").assign(split="")
    result = check_leakage(data, pairs((0, 1, "near")), SETTINGS).set_index("check")["status"]
    assert result["duplicate_label_conflict"] == "review"
    assert set(result.drop("duplicate_label_conflict")) == {"not_checked"}


def test_only_identical_images_prove_a_wrong_label() -> None:
    """Similar images with different labels are for review; they may just look alike."""
    data = pd.DataFrame({"label": ["cat", "dog"]})
    assert conflict_status(data, pairs((0, 1, "same_pixels"))) == "problem"
    assert conflict_status(data, pairs((0, 1, "near"))) == "review"
    assert conflict_status(data, pairs()) == "ok"
    assert conflict_status(pd.DataFrame({"label": ["", ""]}), pairs()) == "not_checked"
