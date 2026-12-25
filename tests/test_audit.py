"""End-to-end tests: one command on a small synthetic dataset."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from imageset_audit.audit import Cache, load_settings
from imageset_audit.cli import main


def picture(seed: int) -> Image.Image:
    """Return a smooth random picture."""
    small = np.random.default_rng(seed).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((96, 96), Image.Resampling.BICUBIC)


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Return a dataset with one leaked copy, one broken file and shared patients."""
    root = tmp_path / "shapes"
    seed = 0
    for split, count in (("train", 24), ("test", 21)):
        for label in ("cat", "dog"):
            folder = root / split / label
            folder.mkdir(parents=True)
            for number in range(count):
                seed += 1
                picture(seed).save(folder / f"p{number}_{seed}.png")
    picture(1).save(root / "test" / "cat" / "p0_copy.png")
    (root / "train" / "dog" / "p99_broken.png").write_text("broken")
    return root


def test_audit_command_writes_report_and_data(dataset: Path, tmp_path: Path, capsys) -> None:
    """The report names the problems, and the data files list the files."""
    settings = tmp_path / "extra.yaml"
    settings.write_text(
        "leakage:\n  group_columns: [patient]\n  group_patterns: {patient: '/(p[0-9]+)_'}\n"
        "report: {credit: Synthetic images., examples: 2}\n",
        encoding="utf-8",
    )
    out = tmp_path / "out" / "report.html"
    command = [str(dataset), "--out", str(out), "--fast", "--settings", str(settings)]
    command += ["--title", "shapes <b>"]
    main([*command, "--cache", str(tmp_path / "cache")])
    html = out.read_text(encoding="utf-8")
    assert "shapes &lt;b&gt;" in html and "shapes <b>" not in html
    assert "Synthetic images." in html
    data = tmp_path / "out" / "report_data"
    summary = json.loads((data / "summary.json").read_text(encoding="utf-8"))
    status = {check["check"]: check["status"] for check in summary["checks"]}
    assert status["split_duplicates"] == "problem"
    assert status["group_patient"] == "problem"
    answers = {check["check"]: check["answer"] for check in summary["checks"]}
    assert answers["split_duplicates"].startswith("1 of 43 'test' images")
    assert status["basic"] == "problem"
    assert status["labels"] == "not_checked"
    assert status["shortcuts"] == "ok"
    flagged = pd.read_csv(data / "flagged_files.csv")
    leaked = flagged[flagged["check"] == "duplicate_across_splits"].iloc[0]
    assert {leaked["path"], leaked["other_path"]} == {"train/cat/p0_1.png", "test/cat/p0_copy.png"}
    assert "train/dog/p99_broken.png" in set(flagged["path"])
    assert "Problem found" in capsys.readouterr().out
    main([*command, "--cache", str(tmp_path / "cache")])  # the second run uses the cache
    again = json.loads((data / "summary.json").read_text(encoding="utf-8"))
    assert again == summary


def test_dataset_without_splits_or_labels(tmp_path: Path) -> None:
    """A plain folder of images still gives a report, with honest gaps."""
    for seed in range(5):
        picture(seed).save(tmp_path / f"{seed}.png")
    out = tmp_path / "result" / "r.html"
    main([str(tmp_path), "--out", str(out), "--fast"])
    summary = json.loads((out.parent / "r_data" / "summary.json").read_text(encoding="utf-8"))
    status = {check["check"]: check["status"] for check in summary["checks"]}
    assert status["split_duplicates"] == status["shortcuts"] == status["groups"] == "not_checked"


def test_wrong_settings_name_is_an_error(tmp_path: Path) -> None:
    """A typing mistake in the settings is reported, not ignored."""
    settings = tmp_path / "extra.yaml"
    settings.write_text("checks: {min_sde: 5}", encoding="utf-8")
    with pytest.raises(ValueError, match="checks.min_sde"):
        load_settings(extra=settings)


def test_cache_changes_when_a_file_changes(tmp_path: Path) -> None:
    """Old results are not used after a file was edited."""
    file = tmp_path / "a.txt"
    file.write_text("one")
    first = Cache(tmp_path / "cache", [str(file)]).folder
    file.write_text("longer text")
    assert Cache(tmp_path / "cache", [str(file)]).folder != first
