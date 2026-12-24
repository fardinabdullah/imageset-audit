"""Checks that the package is installed and every module can be imported."""

import importlib
import re

import pytest

import imageset_audit

MODULES = ["io", "duplicates", "leakage", "label_errors", "checks", "report", "cli"]


def test_version_looks_like_a_version() -> None:
    """The version has the form MAJOR.MINOR.PATCH."""
    assert re.fullmatch(r"\d+\.\d+\.\d+", imageset_audit.__version__)


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    """Each planned module exists and imports without an error."""
    importlib.import_module(f"imageset_audit.{name}")
