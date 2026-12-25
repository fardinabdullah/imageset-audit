"""Find images and groups that sit in different dataset splits.

Every check gives one answer: "problem", "review" (weak evidence, a human must
look), "ok" or "not_checked". An "ok" only means that this method found nothing
at this threshold.

Run it with: python -m imageset_audit.leakage path/to/dataset --group patient_id
"""

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from imageset_audit.duplicates import duplicate_groups, find_duplicates
from imageset_audit.io import load_dataset
from imageset_audit.splits import split_groups

EXACT = ("same_file", "same_pixels")
COLUMNS = ["check", "status", "splits", "detail"]
Answer = dict[str, str]


def answer(check: str, status: str, detail: str, splits: str = "") -> Answer:
    """Build one row of the leakage report."""
    return {"check": check, "status": status, "splits": splits, "detail": detail}


def add_group_from_path(table: pd.DataFrame, patterns: dict[str, str]) -> pd.DataFrame:
    """Create ID columns from the image path, using patterns with one (group).

    Example: {"patient_id": "(patient_[0-9]+)"} reads patient_12 from
    "scans/patient_12/a.png". Paths that do not match get an empty ID.
    """
    table = table.copy()
    for column, pattern in patterns.items():
        matches = [re.search(pattern, path) for path in table["path"]]
        table[column] = [match.group(1) if match else "" for match in matches]
    return table


def split_pairs(table: pd.DataFrame) -> list[tuple[str, str]]:
    """Return every pair of split names (or cross-validation folds)."""
    return list(combinations(sorted(set(table["split"]) - {""}), 2))


def linked_images(table: pd.DataFrame, pairs: pd.DataFrame, one: str, other: str) -> np.ndarray:
    """Mark the images of split `one` that have a duplicate in split `other`.

    Only direct matches count. If A looks like B, and B looks like C, that does
    not prove that A looks like C.
    """
    # Exact copies share one set; near-duplicate links then connect whole sets.
    is_exact = pairs["kind"].isin(EXACT)
    exact = duplicate_groups(pairs[is_exact], len(table))
    in_other = pd.Series(exact)[(table["split"] == other).to_numpy()]
    near = pairs[~is_exact]
    left, right = exact[near["i"].to_numpy(int)], exact[near["j"].to_numpy(int)]
    touched = set(in_other)
    touched |= set(left[np.isin(right, in_other)]) | set(right[np.isin(left, in_other)])
    return (table["split"] == one).to_numpy() & np.isin(exact, list(touched))


def duplicate_leakage(table: pd.DataFrame, pairs: pd.DataFrame) -> list[Answer]:
    """Report images whose duplicate sits in another split, for every pair of splits."""
    if not split_pairs(table):
        return [answer("duplicate_leakage", "not_checked", "the dataset has fewer than two splits")]
    levels = {"exact": EXACT, "exact or near": (*EXACT, "near")}
    levels["exact, near or possible"] = (*EXACT, "near", "possible")
    answers = []
    for one, other in split_pairs(table):
        parts, found = [], dict.fromkeys(levels, 0)
        for a, b in ((one, other), (other, one)):
            counts = {}
            for level, kinds in levels.items():
                counts[level] = linked_images(table, pairs[pairs["kind"].isin(kinds)], a, b).sum()
                found[level] += counts[level]
            total = (table["split"] == a).sum()
            text = ", ".join(f"{count} {level}" for level, count in counts.items())
            parts.append(f"of {total} '{a}' images, copies in '{b}': {text}")
        status = "problem" if found["exact or near"] else "ok"
        if status == "ok" and found["exact, near or possible"]:
            status = "review"
        answers.append(answer("duplicate_leakage", status, "; ".join(parts), f"{one} / {other}"))
    return answers


def label_conflicts(table: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the duplicate pairs whose two images have different labels."""
    labels = table["label"].to_numpy()
    left, right = labels[pairs["i"].to_numpy(int)], labels[pairs["j"].to_numpy(int)]
    return pairs[(left != right) & (left != "") & (right != "")]


def group_leakage(table: pd.DataFrame, column: str) -> list[Answer]:
    """Report groups (such as patients) that appear in more than one split."""
    check = f"group_leakage:{column}"
    if column not in table.columns or (table[column] == "").all():
        return [answer(check, "not_checked", f"no '{column}' values were given")]
    if not split_pairs(table):
        return [answer(check, "not_checked", "the dataset has fewer than two splits")]
    missing = int((table[column] == "").sum())
    note = f"; {missing} images have no {column} and could not be checked" if missing else ""
    known = table[table[column] != ""]
    groups = {split: set(part[column]) for split, part in known.groupby("split")}
    answers = []
    for one, other in split_pairs(table):
        shared = groups.get(one, set()) & groups.get(other, set())
        hit = known[known[column].isin(shared)]["split"].value_counts()
        parts = [
            f"{len(shared)} of {len(groups.get(s, ()))} '{s}' groups are shared "
            f"({hit.get(s, 0)} of {(table['split'] == s).sum()} images)"
            for s in (one, other)
        ]
        status = "problem" if shared else "not_checked" if missing else "ok"
        answers.append(answer(check, status, "; ".join(parts) + note, f"{one} / {other}"))
    return answers


def group_id_conflicts(table: pd.DataFrame, pairs: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return the duplicate pairs whose two images have different group IDs.

    The same scan under two patient IDs means that the IDs are not reliable, so
    a split by ID alone can still leak.
    """
    if column not in table.columns:
        return pairs.iloc[:0]
    ids = table[column].to_numpy()
    left, right = ids[pairs["i"].to_numpy(int)], ids[pairs["j"].to_numpy(int)]
    return pairs[(left != right) & (left != "") & (right != "")]


def id_conflict_answer(table: pd.DataFrame, pairs: pd.DataFrame, column: str) -> Answer:
    """Report how many duplicate pairs have two different group IDs."""
    check = f"group_id_conflict:{column}"
    if column not in table.columns or (table[column] == "").all():
        return answer(check, "not_checked", f"no '{column}' values were given")
    found = group_id_conflicts(table, pairs, column)
    ids = table[column].to_numpy()
    both = {tuple(sorted((ids[int(r.i)], ids[int(r.j)]))) for r in found.itertuples()}
    detail = f"{len(found)} of {len(pairs)} duplicate pairs join {len(both)} pairs of different IDs"
    if both:
        detail += ": " + ", ".join(" = ".join(pair) for pair in sorted(both)[:10])
    return answer(check, "problem" if found.size else "ok", detail)


def time_leakage(table: pd.DataFrame, column: str, train: str) -> list[Answer]:
    """Report images in other splits that are not newer than all training images."""
    check = f"time_leakage:{column}"
    if column not in table.columns:
        return [answer(check, "not_checked", f"no '{column}' column was given")]
    dates = pd.to_datetime(table[column], errors="coerce", format="mixed", utc=True)
    missing = int(dates.isna().sum())
    if missing:
        return [answer(check, "not_checked", f"{missing} images have no readable date")]
    in_train = table["split"] == train
    if not in_train.any():
        return [answer(check, "not_checked", f"there is no split called '{train}'")]
    newest = dates[in_train].max()
    answers = []
    for split in sorted(set(table["split"]) - {train, ""}):
        part = dates[table["split"] == split]
        early = int((part <= newest).sum())
        detail = (
            f"{early} of {len(part)} '{split}' images are not newer than the newest "
            f"'{train}' image ({newest:%Y-%m-%d})"
        )
        answers.append(answer(check, "problem" if early else "ok", detail, f"{train} / {split}"))
    return answers


def class_share_shift(table: pd.DataFrame, maximum: float) -> list[Answer]:
    """Report splits whose class shares differ strongly from each other."""
    if not split_pairs(table) or (table["label"] == "").all():
        return [answer("class_share_shift", "not_checked", "needs labels and two or more splits")]
    shares = pd.crosstab(table["split"], table["label"], normalize="index")
    answers = []
    for one, other in split_pairs(table):
        gap = (shares.loc[one] - shares.loc[other]).abs()
        name = gap.idxmax()
        detail = (
            f"largest gap: class '{name}' is {shares.loc[one, name]:.1%} of '{one}' "
            f"and {shares.loc[other, name]:.1%} of '{other}'"
        )
        status = "problem" if gap.max() > maximum else "ok"
        answers.append(answer("class_share_shift", status, detail, f"{one} / {other}"))
    return answers


def related_groups(
    table: pd.DataFrame, pairs: pd.DataFrame, group_columns: list[str]
) -> np.ndarray:
    """Give the same number to images linked by a duplicate pair or by a shared ID."""
    links = [pairs[["i", "j"]]]
    known = table.reset_index(drop=True)
    for column in group_columns:
        if column in table.columns:
            with_id = known[known[column] != ""]
            for same in with_id.groupby(column).indices.values():
                positions = with_id.index[same]
                links.append(pd.DataFrame({"i": positions[0], "j": positions[1:]}))
    return duplicate_groups(pd.concat(links), len(table))


def suggest_split(
    table: pd.DataFrame, pairs: pd.DataFrame, group_columns: list[str], settings: dict
) -> pd.Series:
    """Suggest a split that keeps duplicates and groups together.

    Images linked by a duplicate pair, or by the same ID in any group column,
    always go to the same split.
    """
    groups = pd.Series(related_groups(table, pairs, group_columns), index=table.index).astype(str)
    labels = table["label"].groupby(groups).agg(lambda part: part.mode()[0]).to_dict()
    sizes = groups.value_counts().to_dict()
    return groups.map(split_groups(labels, sizes, settings["ratios"], settings["seed"]))


def conflict_status(table: pd.DataFrame, conflicts: pd.DataFrame) -> str:
    """Judge pairs with two different labels.

    Only identical images prove a wrong label. For near copies, two different
    labels can also mean that the images are not copies, but only look alike.
    """
    if (table["label"] == "").all():
        return "not_checked"
    if conflicts["kind"].isin(EXACT).any():
        return "problem"
    return "review" if len(conflicts) else "ok"


def check_leakage(table: pd.DataFrame, pairs: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Run every leakage check named in the settings."""
    answers = duplicate_leakage(table, pairs)
    conflicts = label_conflicts(table, pairs)
    detail = f"{len(conflicts)} of {len(pairs)} duplicate pairs have two different labels"
    answers.append(answer("duplicate_label_conflict", conflict_status(table, conflicts), detail))
    if not settings["group_columns"]:
        detail = "no group column (such as patient, video or location) was given"
        answers.append(answer("group_leakage", "not_checked", detail))
    for column in settings["group_columns"]:
        answers += group_leakage(table, column)
        answers.append(id_conflict_answer(table, pairs, column))
    if settings["time_column"]:
        answers += time_leakage(table, settings["time_column"], settings["train_split"])
    else:
        answers.append(answer("time_leakage", "not_checked", "no date column was given"))
    answers += class_share_shift(table, settings["max_class_share_gap"])
    return pd.DataFrame(answers, columns=COLUMNS)


def main() -> None:
    """Search one dataset for duplicates and leakage, and print the answers."""
    parser = argparse.ArgumentParser(description="Find duplicates and leakage between splits.")
    parser.add_argument("dataset", type=Path, help="a folder, or a CSV with a 'path' column")
    parser.add_argument("--config", type=Path, default=Path("configs/leakage.yaml"))
    parser.add_argument("--group", action="append", help="ID column, such as patient_id")
    parser.add_argument("--embeddings", type=Path, help=".npy file; made there if missing")
    parser.add_argument("--out", type=Path, help="folder for the results")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings["group_columns"] = args.group or settings["group_columns"]
    table = add_group_from_path(load_dataset(args.dataset), settings["group_patterns"])
    embeddings = _load_embeddings(args.embeddings, table) if args.embeddings else None
    pairs = find_duplicates(table["file"].tolist(), settings["duplicates"], embeddings)
    answers = check_leakage(table, pairs, settings)
    print(f"Images: {len(table)}. Duplicate pairs: {pairs['kind'].value_counts().to_dict()}")
    for row in answers.itertuples():
        print(f"[{row.status}] {row.check} {row.splits}\n    {row.detail}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        answers.to_csv(args.out / "leakage.csv", index=False)
        paths = table["path"].to_numpy()
        pairs.insert(0, "path_j", paths[pairs["j"].to_numpy(int)])
        pairs.insert(0, "path_i", paths[pairs["i"].to_numpy(int)])
        pairs.to_csv(args.out / "duplicates.csv", index=False)
        split = suggest_split(table, pairs, settings["group_columns"], settings["suggested_split"])
        safe = table.drop(columns="file").assign(suggested_split=split)
        safe.to_csv(args.out / "suggested_split.csv", index=False)


def _load_embeddings(path: Path, table: pd.DataFrame) -> np.ndarray:
    """Load saved embeddings, or compute and save them first."""
    if not path.exists():
        from imageset_audit.embeddings import embed_images  # needs PyTorch

        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embed_images(table["file"].tolist()))
    embeddings = np.load(path)
    if len(embeddings) != len(table):
        raise ValueError(f"{path} has {len(embeddings)} rows, the dataset has {len(table)}")
    return embeddings


if __name__ == "__main__":
    main()
