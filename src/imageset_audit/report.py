"""Build the HTML audit report, and the CSV and JSON files that go with it."""

import base64
import io
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from importlib.resources import files as package_files
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment
from PIL import Image

from imageset_audit import __version__
from imageset_audit.audit import Audit
from imageset_audit.leakage import (
    EXACT,
    conflict_status,
    group_id_conflicts,
    label_conflicts,
    linked_images,
    split_pairs,
)

STATUS_NAMES = {
    "problem": "Problem found",
    "review": "Please review",
    "ok": "No problem found",
    "not_checked": "Not checked",
}
SEVERITY = list(STATUS_NAMES)  # worst first
MAX_TABLE_ROWS = 12
THUMBNAIL_SIDE = 240

# For each basic finding: how serious it is, its name, and how to fix it.
BASIC_CHECKS = {
    "unreadable": ("problem", "Files that cannot be opened", "Replace or remove these files."),
    "missing_label": ("problem", "Images without a label", "Add the missing labels."),
    "similar_class_names": (
        "problem",
        "Class names that look the same",
        "Choose one spelling, and rename the other classes.",
    ),
    "missing_class": (
        "problem",
        "Classes missing from a split",
        "Move some images (whole groups) of this class to the split.",
    ),
    "listed_twice": (
        "problem",
        "Images listed more than once",
        "Keep one row per image. If the rows disagree, check the label by eye.",
    ),
    "blank": ("review", "Blank or nearly blank images", "Look at them, and remove empty ones."),
    "too_small": ("review", "Very small images", "Find larger originals, or remove them."),
    "too_large": ("review", "Very large images", "Make them smaller to save time and memory."),
    "odd_shape": ("review", "Very long or narrow images", "Check that they were cropped well."),
    "wrong_extension": (
        "review",
        "File names with the wrong type",
        "Rename the files, because some tools trust the name.",
    ),
    "rotated_by_exif": (
        "review",
        "Photos with a rotation tag",
        "Apply the rotation and save again. Some tools ignore the tag, so boxes can be misplaced.",
    ),
    "rare_format": ("review", "Rare file formats", "Convert all images to one format."),
    "rare_mode": ("review", "Rare colour modes", "Convert all images to one colour mode."),
    "small_class": ("review", "Classes with few images", "Collect more images of these classes."),
    "class_imbalance": (
        "review",
        "Uneven class sizes",
        "Collect more images of small classes, or use class weights. Report the score per class.",
    ),
}


@dataclass
class Section:
    """One part of the report: a check, its answer and its evidence."""

    key: str
    title: str
    status: str
    answer: str
    why: str = ""
    fix: str = ""
    method: str = ""
    tables: list[dict] = field(default_factory=list)
    pairs: list[dict] = field(default_factory=list)
    singles: list[dict] = field(default_factory=list)
    evidence_note: str = ""

    @property
    def status_name(self) -> str:
        """Return the status in plain words."""
        return STATUS_NAMES[self.status]


def worst(statuses: Iterable[str]) -> str:
    """Return the most serious status of several checks."""
    return min(statuses, key=SEVERITY.index)


def thumbnail(file: str) -> dict:
    """Return a small copy of an image as text that can be placed inside the HTML."""
    try:
        with Image.open(file) as image:
            image.load()
            if image.mode.startswith(("I", "F")):
                pixels = np.asarray(image, np.float32)
                spread = max(float(np.ptp(pixels)), 1e-9)
                image = Image.fromarray(((pixels - pixels.min()) / spread * 255).astype(np.uint8))
            image = image.convert("RGB")
            tiny = max(image.size) <= 64
            image.thumbnail((THUMBNAIL_SIDE, THUMBNAIL_SIDE))
            buffer = io.BytesIO()
            image.save(buffer, "PNG" if tiny else "JPEG", **({} if tiny else {"quality": 80}))
    except Exception:  # the report already lists unreadable files
        return {"src": "", "tiny": False}
    kind = "png" if tiny else "jpeg"
    text = base64.b64encode(buffer.getvalue()).decode()
    return {"src": f"data:image/{kind};base64,{text}", "tiny": tiny}


def spread_out(table: pd.DataFrame, count: int) -> pd.DataFrame:
    """Choose rows evenly from strongest to weakest, so examples are not only the best ones."""
    if len(table) <= count:
        return table
    return table.iloc[np.linspace(0, len(table) - 1, count).round().astype(int)]


def percent(part: float, whole: float) -> str:
    """Return a share as text, such as 12.5%."""
    return f"{part / whole:.1%}" if whole else "-"


def is_figure(value: object) -> bool:
    """Say if a table value is a number or a percentage, so it is lined up on the right."""
    return isinstance(value, int | float) or bool(re.fullmatch(r"[\d.]+%", str(value)))


class ReportBuilder:
    """Turn the results of an audit into report sections."""

    def __init__(self, audit: Audit) -> None:
        """Prepare the values that several sections use."""
        self.audit = audit
        self.images = audit.images.reset_index(drop=True)
        self.examples = int(audit.settings["report"].get("examples", 6))
        self.limits = audit.settings["leakage"]["duplicates"]

    # --- helpers -----------------------------------------------------------------

    def _picture(self, position: int, group_column: str = "") -> dict:
        row = self.images.loc[position]
        facts = [row["split"], row["label"]]
        if group_column:
            facts.append(row[group_column])
        text = " · ".join(str(fact) for fact in facts if fact)
        return thumbnail(row["file"]) | {"name": Path(row["path"]).name, "facts": text}

    def _pair_cards(self, pairs: pd.DataFrame, group_column: str = "") -> list[dict]:
        cards = []
        ordered = pairs.sort_values("score", ascending=False, kind="stable")
        for row in spread_out(ordered, self.examples).itertuples():
            level = {"same_file": "identical file", "same_pixels": "identical pixels"}
            text = level.get(row.kind, f"{row.kind}, match {row.score:.3f}")
            if row.change != "unchanged":
                text += f", {row.change}"
            pictures = [self._picture(int(n), group_column) for n in (row.i, row.j)]
            cards.append({"pictures": pictures, "text": text})
        return cards

    def _leakage(self, prefix: str) -> pd.DataFrame:
        return self.audit.leakage[self.audit.leakage["check"].str.startswith(prefix)]

    def _pair_order(self, images_in: str, copy_in: str) -> int:
        """Put the pairs that matter most first: test images that the model has seen."""
        train = self.audit.settings["leakage"]["train_split"]
        if copy_in == train:
            return 0 if "test" in images_in.lower() else 1
        return 3 if images_in == train else 2

    def _group_columns(self) -> list[str]:
        columns = self.audit.settings["leakage"]["group_columns"]
        return [c for c in columns if c in self.images and (self.images[c] != "").any()]

    # --- sections ----------------------------------------------------------------

    def split_duplicates(self) -> Section:
        """Duplicates that sit in different splits."""
        pairs, images = self.audit.pairs, self.images
        status = worst(self._leakage("duplicate_leakage")["status"])
        section = Section(
            "split_duplicates",
            "Copies of an image in different splits",
            status,
            "",
            why="If a test image also has a copy in the training set, the model has already "
            "seen the answer. The test score then looks better than it really is.",
            fix="Keep all copies of an image in the same split, or remove the extra copies. The "
            "file suggested_split.csv contains a split that does this. Then train again and "
            "report the new score.",
            method=self._duplicate_method(),
        )
        if status == "not_checked":
            section.answer = (
                "The dataset has fewer than two splits, so there was nothing to compare."
            )
            return section
        rows = []
        for a, b in [(x, y) for pair in split_pairs(images) for x, y in (pair, pair[::-1])]:
            total = int((images["split"] == a).sum())
            sure = int(linked_images(images, pairs[pairs["kind"] != "possible"], a, b).sum())
            both = int(linked_images(images, pairs, a, b).sum())
            rows.append((a, b, total, sure, percent(sure, total), both - sure))
        rows.sort(key=lambda row: (self._pair_order(row[0], row[1]), -row[3] / max(row[2], 1)))
        head = ["Images in", "Copy found in", "Images", "Exact or near copies", "Share", "Possible"]
        section.tables = [{"head": head, "rows": rows[:MAX_TABLE_ROWS]}]
        top = next((row for row in rows if row[3]), rows[0])  # the most important overlap
        section.answer = (
            f"{top[3]:,} of {top[2]:,} '{top[0]}' images ({top[4]}) have an exact or near copy in "
            f"'{top[1]}'."
            if top[3]
            else "No exact or near copies were found in different splits."
        )
        splits = images["split"].to_numpy()
        left, right = splits[pairs["i"].to_numpy(int)], splits[pairs["j"].to_numpy(int)]
        section.pairs = self._pair_cards(pairs[(left != right) & (left != "") & (right != "")])
        section.evidence_note = "Examples from the strongest to the weakest match."
        return section

    def _duplicate_method(self) -> str:
        text = (
            "Identical files and pixels are found with checksums. For near copies, perceptual "
            f"hashes{' and neural network embeddings' if self.audit.used_embeddings else ''} "
            "suggest pairs. A pair counts only if the images still match when one is slid and "
            f"stretched over the other: {self.limits['strong_correlation']} or more is a near "
            f"copy, and {self.limits['min_correlation']} or more is a possible copy "
            "(1.0 is a perfect match)."
        )
        if not self.audit.used_embeddings:
            text += " Embeddings were switched off, so more near copies may exist."
        return text

    def shared_groups(self) -> list[Section]:
        """Groups, such as patients, that sit in different splits."""
        sections = []
        for column in self._group_columns():
            answers = self._leakage(f"group_leakage:{column}")
            images = self.images
            groups = {s: set(p[column]) - {""} for s, p in images.groupby("split")}
            rows = []
            for a, b in [(x, y) for pair in split_pairs(images) for x, y in (pair, pair[::-1])]:
                shared = groups[a] & groups[b]
                inside = images["split"] == a
                hit = int((inside & images[column].isin(shared)).sum())
                total = int(inside.sum())
                rows.append((a, b, len(groups[a]), len(shared), total, hit, percent(hit, total)))
            rows.sort(key=lambda row: (self._pair_order(row[0], row[1]), -row[5] / max(row[4], 1)))
            status = worst(answers["status"])
            section = Section(
                f"group_{column}",
                f"The same {column} in different splits",
                status,
                "",
                why="Images of one group (for example, one patient) are alike in many small ways. "
                "If the group is in both training and test, the model can recognise the group "
                "instead of learning the task, and the test score is too high.",
                fix=f"Split by {column}, so that each one is in exactly one split. The file "
                "suggested_split.csv contains a split that does this.",
                method=f"The values of '{column}' were compared between all pairs of splits.",
            )
            missing = int((images[column] == "").sum())
            if missing:
                section.method += f" {missing:,} images have no {column} and could not be checked."
            if rows:
                head = ["Images in", "Shared with", "Groups", "Shared groups", "Images"]
                head += ["Images of shared groups", "Share"]
                section.tables = [{"head": head, "rows": rows[:MAX_TABLE_ROWS]}]
            overlap = next((row for row in rows if row[3]), None)  # the most important one
            if overlap:
                a, b, count, shared, total, hit, share = overlap
                section.answer = (
                    f"{hit:,} of {total:,} '{a}' images ({share}) belong to a {column} that is "
                    f"also in '{b}'. {shared:,} of the {count:,} {column} values in '{a}' are "
                    "shared."
                )
            else:
                section.answer = answers["detail"].iloc[0] if missing else "No group is shared."
            sections.append(section)
        return sections

    def wrong_ids(self) -> list[Section]:
        """Copies of one image that have different group IDs."""
        sections = []
        for column in self._group_columns():
            found = group_id_conflicts(self.images, self.audit.pairs, column)
            ids = self.images[column].to_numpy()
            together = sorted(
                {tuple(sorted((ids[int(r.i)], ids[int(r.j)]))) for r in found.itertuples()}
            )
            section = Section(
                f"ids_{column}",
                f"The same image under two values of {column}",
                "review" if together else "ok",
                f"{len(found):,} matching pairs join {len(together):,} pairs of different "
                f"{column} values."
                if together
                else f"No matching images with different {column} values were found.",
                why=f"If one person or object has two values of {column}, a split by {column} "
                "can still leak.",
                fix="Ask the data owner which IDs belong together, and correct them. The "
                "suggested split already keeps these IDs together.",
                method="Matching pairs from the duplicate search were compared with the IDs. "
                "Two IDs can also share an image because of a copying mistake, so a human must "
                "decide.",
            )
            if together:
                section.tables = [{"head": ["First ID", "Second ID"], "rows": together[:20]}]
                section.pairs = self._pair_cards(found, column)
            sections.append(section)
        return sections

    def shortcuts(self) -> Section:
        """File properties that give away the label."""
        found = self.audit.findings[self.audit.findings["check"] == "label_shortcut"]
        gain = self.audit.settings["checks"]["shortcut_gain"]
        has_labels = self.images["label"].nunique() > 1
        section = Section(
            "shortcuts",
            "File properties that give away the label",
            "problem" if len(found) else "ok" if has_labels else "not_checked",
            " ".join(f"{text[0].upper()}{text[1:]}." for text in found["detail"])
            or ("No strong link was found." if has_labels else "Needs two or more classes."),
            why="If the classes differ in image size or file type, a model may learn that "
            "difference instead of the real content. It then fails on new data.",
            fix="Prepare all images in the same way: same size, same shape (add borders instead "
            "of stretching), same file format and quality. Best of all, collect every class from "
            "the same sources.",
            method="The label was guessed from the format, the colour mode or the size alone, and "
            f"compared with always guessing the largest class. A gain of {gain:.0%} or more is "
            "reported. This shows a risk; it does not prove that a model uses the shortcut.",
        )
        if len(found):
            size = self.images["width"].astype(str) + " x " + self.images["height"].astype(str)
            for name, values in (("Image size", size), ("Format", self.images["format"])):
                counts = pd.crosstab(values, self.images["label"])
                counts = counts.loc[counts.sum(axis=1).nlargest(8).index]
                if len(counts.columns) <= 12:
                    rows = [(value, *map(int, row)) for value, row in counts.iterrows()]
                    section.tables.append({"head": [name, *counts.columns], "rows": rows})
        return section

    def labels(self) -> Section:
        """Labels that are likely wrong."""
        summary, errors = self.audit.label_summary, self.audit.label_errors
        section = Section(
            "labels",
            "Labels that may be wrong",
            summary["status"],
            summary["detail"][0].upper() + summary["detail"][1:] + ".",
            why="Wrong labels teach the model the wrong thing, and wrong test labels make the "
            "score unreliable.",
            fix="Look at the list in label_errors.csv, starting from the top, and correct only "
            "the labels that a person agrees are wrong. Do not change labels automatically.",
            method="Confident learning (cleanlab): each image is judged by a model that did not "
            "see it, or any related image, in training. These are likely errors, not certain ones.",
        )
        for row in errors.head(self.examples * 2).itertuples():
            card = self._picture(int(row.position))
            card["facts"] = f"given: {row.label}"
            card["extra"] = f"{row.level}: {row.suggested} ({row.suggested_probability:.0%})"
            section.singles.append(card)
        section.evidence_note = "The most suspicious labels, in order. Some will be correct."
        if len(errors) and (self.audit.findings["check"] == "label_shortcut").any():
            section.answer += (
                " Be careful: file properties give away the label in this dataset, so the "
                "checking model may have used them too."
            )
        return section

    def conflicting_copies(self) -> Section:
        """Copies of one image that have different labels."""
        found = label_conflicts(self.images, self.audit.pairs)
        exact = int(found["kind"].isin(EXACT).sum())
        status = conflict_status(self.images, found)
        return Section(
            "conflicts",
            "Same or similar images with different labels",
            status,
            {
                "not_checked": "The dataset has no labels.",
                "ok": "No matching images with different labels were found.",
            }.get(
                status,
                f"{exact:,} pairs of identical images and {len(found) - exact:,} pairs of similar "
                "images have two different labels.",
            ),
            why="If two images are identical, at least one of the two labels is wrong. If they are "
            "only similar, either a label is wrong, or they show two different things that look "
            "alike.",
            fix="Look at each pair. Correct the label if one is wrong, and ignore the pair if the "
            "images show different things.",
            method="Uses the matches of the duplicate search. Only identical images count as a "
            "clear problem.",
            pairs=self._pair_cards(found),
        )

    def all_duplicates(self) -> Section:
        """Duplicates anywhere in the dataset."""
        kinds = self.audit.pairs["kind"].value_counts()
        exact = int(kinds.reindex(EXACT).sum())
        near, possible = int(kinds.get("near", 0)), int(kinds.get("possible", 0))
        section = Section(
            "duplicates",
            "Duplicate images in the whole dataset",
            "review" if exact + near + possible else "ok",
            f"{exact:,} exact copies, {near:,} near-copy pairs and {possible:,} possible pairs."
            if len(self.audit.pairs)
            else "No duplicates were found.",
            why="Copies inside one split do not leak, but they give some images more weight, and "
            "you pay to store and label them again.",
            fix="Decide if the copies are useful. If not, keep one image of each set. The full "
            "list is in duplicates.csv.",
            method=self._duplicate_method(),
        )
        return section

    def basic(self) -> Section:
        """Broken, blank and unusual files."""
        found = self.audit.findings[self.audit.findings["check"].isin(BASIC_CHECKS)]
        limits = self.audit.settings["checks"]
        rows = []
        for check, group in found.groupby("check"):
            _, name, fix = BASIC_CHECKS[check]
            row = group.iloc[0]
            rows.append((name, len(group), f"{row['path']} {row['detail']}".strip(), fix))
        section = Section(
            "basic",
            "Broken files, unusual images and class sizes",
            worst([BASIC_CHECKS[check][0] for check in found["check"].unique()] or ["ok"]),
            f"{len(found):,} findings of {len(rows)} kinds."
            if rows
            else "All files open correctly, and no unusual images or class sizes were found.",
            why="Broken files can stop the training, and unusual images can confuse it."
            if rows
            else "",
            method=f"Limits: sides from {limits['min_side']} to {limits['max_side']} pixels, "
            f"shape up to {limits['max_aspect_ratio']:g} to 1, blank from "
            f"{limits['blank_share']:.0%} equal colour, and the largest class up to "
            f"{limits['max_imbalance_ratio']:g} times the smallest.",
        )
        if rows:
            section.tables = [{"head": ["Finding", "Count", "Example", "How to fix"], "rows": rows}]
            shown = found[found["check"].isin(["blank", "too_small", "odd_shape"])]
            by_path = pd.Series(self.images.index, index=self.images["path"])
            for row in shown.drop_duplicates("path").head(self.examples).itertuples():
                card = self._picture(int(np.atleast_1d(by_path[row.path])[0]))
                section.singles.append(card | {"extra": row.detail})
        return section

    def split_balance(self) -> Section:
        """Differences in class shares between splits."""
        answers = self._leakage("class_share_shift")
        status = worst(answers["status"])
        gap = self.audit.settings["leakage"]["max_class_share_gap"]
        text = {
            "ok": "The splits have similar shares of each class.",
            "not_checked": "Needs labels and two or more splits.",
        }.get(status, "The share of a class differs a lot between some splits.")
        section = Section(
            "split_balance",
            "Class shares in each split",
            "review" if status == "problem" else status,
            text,
            why="If the test set has a different mix of classes, its score is hard to compare.",
            fix="Make a new split with the same share of each class in every split.",
            method=f"Reported when a class share differs by more than {gap:.0%}.",
        )
        if status != "not_checked":
            rows = [
                (row.splits, row.detail.replace("largest gap: ", ""))
                for row in answers.itertuples()
            ]
            section.tables = [{"head": ["Splits", "Largest difference"], "rows": rows}]
        return section

    def dates(self) -> Section:
        """Test images that are older than training images."""
        answers = self._leakage("time_leakage")
        return Section(
            "dates",
            "Test images older than training images",
            worst(answers["status"]),
            "; ".join(answers["detail"]).capitalize() + ".",
            why="A model that must predict the future should be tested on newer images.",
            fix="Use the newest images as the test set.",
        )

    def not_given(self) -> list[Section]:
        """Say clearly that groups could not be checked."""
        if self._group_columns():
            return []
        return [
            Section(
                "groups",
                "The same patient, object or place in different splits",
                "not_checked",
                "No group IDs were given. If several images can show the same person, object, "
                "video or place, please send the IDs, because images alone cannot show this.",
            )
        ]

    def sections(self) -> list[Section]:
        """Return all sections, with the most serious ones first."""
        sections = [
            self.split_duplicates(),
            *self.shared_groups(),
            *self.not_given(),
            *self.wrong_ids(),
            self.shortcuts(),
            self.conflicting_copies(),
            self.labels(),
            self.basic(),
            self.all_duplicates(),
            self.split_balance(),
            self.dates(),
        ]
        return sorted(sections, key=lambda section: SEVERITY.index(section.status))

    def class_chart(self) -> dict | None:
        """Return the class counts per split, for the bars in the report."""
        if (self.images["label"] == "").all():
            return None
        splits = self.images["split"].replace("", "all images")
        counts = pd.crosstab(self.images["label"].replace("", "(no label)"), splits)
        counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
        counts = counts[counts.sum().sort_values(ascending=False).index]  # train first
        shown = counts.head(30)
        rows = [
            {
                "label": label,
                "cells": [
                    {"count": int(n), "width": 100 * n / max(counts[split].max(), 1)}
                    for split, n in row.items()
                ],
            }
            for label, row in shown.iterrows()
        ]
        return {"splits": list(counts.columns), "rows": rows, "hidden": len(counts) - len(shown)}


def flagged_files(audit: Audit) -> pd.DataFrame:
    """Return one table with every flagged file, for use in other programs."""
    images = audit.images.reset_index(drop=True)
    paths, splits = images["path"].to_numpy(), images["split"].to_numpy()
    basic = audit.findings[audit.findings["path"] != ""].assign(other_path="", score=np.nan)
    pairs = audit.pairs
    i, j = pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)
    crosses = (splits[i] != splits[j]) & (splits[i] != "") & (splits[j] != "")
    duplicates = pd.DataFrame(
        {
            "check": np.where(crosses, "duplicate_across_splits", "duplicate"),
            "path": paths[i],
            "other_path": paths[j],
            "detail": pairs["kind"] + ", " + pairs["change"],
            "score": pairs["score"],
        }
    )
    errors = audit.label_errors
    labels = pd.DataFrame(
        {
            "check": "label_error",
            "path": paths[errors["position"].to_numpy(int)],
            "other_path": "",
            "detail": errors["level"]
            + ": given "
            + errors["label"]
            + ", suggested "
            + errors["suggested"],
            "score": errors["suggested_probability"],
        }
    )
    parts = [part for part in (basic, duplicates, labels) if len(part)]
    columns = ["check", "path", "other_path", "detail", "score"]
    return pd.concat(parts, ignore_index=True)[columns] if parts else pd.DataFrame(columns=columns)


def write_report(audit: Audit, out: Path, dataset_name: str) -> list[Section]:
    """Write the HTML report to `out`, and the data files to a folder next to it."""
    builder = ReportBuilder(audit)
    sections = builder.sections()
    info = {"title": dataset_name} | audit.settings["report"]
    images = audit.images
    readable = images[images["error"] == ""]
    facts = {
        "Images": f"{len(images):,}",
        "Classes": f"{images['label'].replace('', np.nan).nunique():,}",
        "Splits": ", ".join(f"{s} {n:,}" for s, n in images["split"].value_counts().items() if s)
        or "none given",
        "Formats": ", ".join(readable["format"].value_counts().index) or "-",
    }
    counts = {status: sum(s.status == status for s in sections) for status in SEVERITY}
    template = package_files("imageset_audit").joinpath("templates/report.html")
    environment = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    html = environment.from_string(template.read_text(encoding="utf-8")).render(
        info=info,
        facts=facts,
        sections=sections,
        counts=counts,
        names=STATUS_NAMES,
        chart=builder.class_chart(),
        today=date.today().isoformat(),
        version=__version__,
        is_figure=is_figure,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.rstrip() + "\n", encoding="utf-8", newline="\n")
    _write_data(audit, sections, info, out.with_name(out.stem + "_data"))
    return sections


def _write_data(audit: Audit, sections: list[Section], info: dict, folder: Path) -> None:
    """Write the machine-readable results."""
    folder.mkdir(exist_ok=True)
    flagged = flagged_files(audit)
    flagged.to_csv(folder / "flagged_files.csv", index=False)
    pairs = flagged[flagged["check"].str.startswith("duplicate")]
    pairs.to_csv(folder / "duplicates.csv", index=False)
    flagged[flagged["check"] == "label_error"].to_csv(folder / "label_errors.csv", index=False)
    split = audit.images[["path", "label", "split"]].assign(suggested_split=audit.suggested_split)
    split.to_csv(folder / "suggested_split.csv", index=False)
    summary = {
        "title": info["title"],
        "date": date.today().isoformat(),
        "version": __version__,
        "images": len(audit.images),
        "checks": [{"check": s.key, "status": s.status, "answer": s.answer} for s in sections],
        "leakage": audit.leakage.to_dict("records"),
        "settings": audit.settings,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False, default=str)
    (folder / "summary.json").write_text(text + "\n", encoding="utf-8", newline="\n")
