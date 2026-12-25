"""Tests for the label check, with simple made-up embeddings."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cleanlab")

from imageset_audit.label_errors import (
    find_label_errors,
    out_of_sample_probabilities,
    rank_label_errors,
)

SETTINGS = {"folds": 5, "seed": 0, "min_class_images": 20, "min_accuracy": 0.85}


def clusters(per_class: int = 60) -> tuple[pd.DataFrame, np.ndarray]:
    """Return three clearly separate classes of points."""
    rng = np.random.default_rng(0)
    labels = np.repeat(["cat", "dog", "fox"], per_class)
    centres = np.repeat(np.eye(3, 8) * 5, per_class, axis=0)
    return pd.DataFrame({"label": labels}), centres + rng.normal(size=(3 * per_class, 8))


def test_wrong_labels_are_found_with_the_right_suggestion() -> None:
    """Six swapped labels are flagged, and there are almost no false alarms."""
    table, points = clusters()
    wrong = [0, 20, 40, 70, 90, 150]
    truth = table["label"].to_numpy(copy=True)
    table.loc[wrong, "label"] = ["dog", "fox", "dog", "cat", "fox", "cat"]
    errors, summary = find_label_errors(table, points, np.arange(len(table)), SETTINGS)
    assert set(wrong) <= set(errors["position"])
    assert len(errors) <= 8
    top = errors.head(6)
    assert (truth[top["position"]] == top["suggested"]).all()
    assert summary["status"] == "review"


def test_copies_stay_in_one_fold() -> None:
    """A copy with the same wrong label must not hide the error."""
    table, points = clusters()
    labels = table["label"].to_numpy(copy=True)
    labels[0] = labels[1] = "dog"
    points[1] = points[0]
    groups = np.arange(len(labels))
    groups[1] = 0
    probabilities, classes = out_of_sample_probabilities(points, labels, groups, 5, 0)
    assert classes[probabilities[0].argmax()] == "cat"
    assert np.allclose(probabilities[0], probabilities[1])


def test_weak_model_gives_a_warning() -> None:
    """When the numbers say nothing about the class, the report warns about it."""
    table, points = clusters()
    points = np.random.default_rng(1).normal(size=points.shape)
    summary = find_label_errors(table, points, np.arange(len(table)), SETTINGS)[1]
    assert "false alarms" in summary["detail"]


def test_cases_that_cannot_be_checked() -> None:
    """Missing labels, one class, and tiny classes give 'not_checked'."""
    table, points = clusters()
    groups = np.arange(len(table))
    one = table.assign(label="cat")
    gap = table.assign(label=["", *table["label"][1:]])
    tiny = table.assign(label=["rare", *table["label"][1:]])
    for case in (one, gap, tiny):
        errors, summary = find_label_errors(case, points, groups, SETTINGS)
        assert (len(errors), summary["status"]) == (0, "not_checked")
    same_patient = np.where(table["label"] == "fox", 0, groups)
    assert find_label_errors(table, points, same_patient, SETTINGS)[1]["status"] == "not_checked"


def test_likely_errors_come_before_possible_ones() -> None:
    """Every disagreement is listed, with the confident ones first."""
    probabilities = np.full((60, 2), [0.95, 0.05])
    probabilities[30:] = [0.05, 0.95]
    probabilities[0] = [0.45, 0.55]  # an unsure model: only a possible error
    probabilities[1] = [0.02, 0.98]  # a very sure model: a likely error
    labels = np.array(["cat"] * 30 + ["dog"] * 30)
    errors = rank_label_errors(labels, probabilities, np.array(["cat", "dog"]))
    assert errors["position"].tolist() == [1, 0]
    assert errors["level"].tolist() == ["likely", "possible"]
