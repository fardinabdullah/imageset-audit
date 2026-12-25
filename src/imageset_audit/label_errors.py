"""Rank likely label errors with confident learning.

A simple model learns the labels from image embeddings. Each image is judged only
by a model that did not see it in training. If that model is confident in another
label, the given label is suspicious. This finds *likely* errors: a human decides.

Needs scikit-learn and cleanlab: pip install -e ".[labels]"
"""

import warnings

import numpy as np
import pandas as pd

COLUMNS = [
    "position",
    "label",
    "suggested",
    "label_probability",
    "suggested_probability",
    "level",
]


def out_of_sample_probabilities(
    embeddings: np.ndarray, labels: np.ndarray, groups: np.ndarray, folds: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the predicted class probabilities of every image, and the class names.

    The images are divided into folds. Each fold is predicted by a model trained
    on the other folds. Images of one group (duplicates, or one patient) always
    share a fold; otherwise the model could remember the wrong label of a copy.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classes, codes = np.unique(labels, return_inverse=True)
    probabilities = np.zeros((len(labels), len(classes)))
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(embeddings, codes, groups):
        if len(np.unique(codes[train])) < len(classes):
            raise ValueError("a class has too few independent images for cross-validation")
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))
        with warnings.catch_warnings():
            # scikit-learn 1.10 announces a new name for C; 1.13 and older accept both.
            warnings.filterwarnings("ignore", "'C' was deprecated", FutureWarning)
            model.fit(embeddings[train], codes[train])
        probabilities[test] = model.predict_proba(embeddings[test])
    return probabilities, classes


def rank_label_errors(
    labels: np.ndarray, probabilities: np.ndarray, classes: np.ndarray
) -> pd.DataFrame:
    """Return the suspicious labels, with the most suspicious one first.

    Every image where the model prefers another class is listed. cleanlab learns
    how confident the model usually is for each class, and picks the images that
    look like a confident member of another class. Those are "likely" errors; the
    others are "possible" errors.
    """
    from cleanlab.filter import find_label_issues

    codes = np.searchsorted(classes, labels)
    likely = find_label_issues(codes, probabilities, n_jobs=1)
    given = probabilities[np.arange(len(codes)), codes]
    margin = given - probabilities.max(axis=1)  # 0 when the model agrees with the label
    ranked = np.argsort(margin, kind="stable")
    flagged = ranked[(margin < 0)[ranked]]
    flagged = np.concatenate([flagged[likely[flagged]], flagged[~likely[flagged]]])
    best = probabilities[flagged].argmax(axis=1)
    return pd.DataFrame(
        {
            "position": flagged,
            "label": labels[flagged],
            "suggested": classes[best],
            "label_probability": probabilities[flagged, codes[flagged]],
            "suggested_probability": probabilities[flagged, best],
            "level": np.where(likely[flagged], "likely", "possible"),
        },
        columns=COLUMNS,
    )


def find_label_errors(
    table: pd.DataFrame, embeddings: np.ndarray, groups: np.ndarray, settings: dict
) -> tuple[pd.DataFrame, dict[str, str | float]]:
    """Find likely label errors in a dataset.

    Args:
        table: The dataset, with a `label` column.
        embeddings: One row of numbers per image.
        groups: A group number per image; images of one group are kept together.
        settings: `folds`, `seed` and `min_class_images`.

    Returns:
        The ranked errors, and a summary with the status and the model accuracy.
        A low accuracy means that the suggestions cannot be trusted much.
    """
    empty = pd.DataFrame(columns=COLUMNS)
    labels = table["label"].to_numpy(dtype=str)
    counts = pd.Series(labels).value_counts()
    if "" in counts.index:
        return empty, {"status": "not_checked", "detail": "some images have no label"}
    if len(counts) < 2:
        return empty, {"status": "not_checked", "detail": "needs at least two classes"}
    if counts.min() < settings["min_class_images"]:
        detail = f"class '{counts.idxmin()}' has only {counts.min()} images"
        return empty, {"status": "not_checked", "detail": detail}
    try:
        probabilities, classes = out_of_sample_probabilities(
            embeddings, labels, groups, settings["folds"], settings["seed"]
        )
    except ValueError as error:
        return empty, {"status": "not_checked", "detail": str(error)}
    accuracy = float((classes[probabilities.argmax(axis=1)] == labels).mean())
    errors = rank_label_errors(labels, probabilities, classes)
    detail = (
        f"{(errors['level'] == 'likely').sum():,} of {len(table):,} labels are likely wrong, and "
        f"{(errors['level'] == 'possible').sum():,} more are possibly wrong. The checking model "
        f"agrees with "
        f"{accuracy:.1%} of all labels (always guessing the largest class: "
        f"{counts.max() / len(labels):.1%})"
    )
    if accuracy < settings["min_accuracy"]:
        detail += (
            f". Warning: the model is weak (below {settings['min_accuracy']:.0%}), so "
            "many of these are probably false alarms"
        )
    status = "review" if len(errors) else "ok"
    return errors, {"status": status, "detail": detail, "accuracy": accuracy}
