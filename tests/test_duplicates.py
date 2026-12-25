"""Tests for the duplicate finder, with synthetic images."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image, ImageEnhance

from imageset_audit.duplicates import TURN_NAMES, duplicate_groups, find_duplicates

SETTINGS = yaml.safe_load(Path("configs/leakage.yaml").read_text(encoding="utf-8"))["duplicates"]


def picture(seed: int, size: int = 128) -> Image.Image:
    """Return a smooth random picture: large soft shapes, like a real photo."""
    small = np.random.default_rng(seed).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((size, size), Image.Resampling.BICUBIC)


def pairs_of(root: Path, images: dict[str, Image.Image], **changes) -> dict[tuple[str, str], str]:
    """Save the images, and return the pairs found with their kind."""
    files = []
    for name, image in images.items():
        image.save(root / name)
        files.append(str(root / name))
    names = list(images)
    pairs = find_duplicates(files, SETTINGS | changes)
    return {(names[r.i], names[r.j]): f"{r.kind}: {r.change}" for r in pairs.itertuples()}


def test_different_images_give_no_pairs(tmp_path: Path) -> None:
    """Thirty unrelated pictures give no false alarm."""
    assert pairs_of(tmp_path, {f"{n}.png": picture(n) for n in range(30)}) == {}


def test_exact_copies(tmp_path: Path) -> None:
    """Three copies give two links, and another file format is also found."""
    image = picture(1)
    images = {"a.png": image, "b.png": image, "c.png": image, "d.bmp": image, "e.png": picture(2)}
    assert pairs_of(tmp_path, images) == {
        ("a.png", "b.png"): "same_file: unchanged",
        ("a.png", "c.png"): "same_file: unchanged",
        ("a.png", "d.bmp"): "same_pixels: unchanged",
    }


@pytest.mark.parametrize("change", ["resized", "recompressed", "brighter"])
def test_edited_copies(tmp_path: Path, change: str) -> None:
    """Common small edits are still found as near-duplicates."""
    image = picture(1)
    if change == "resized":
        images = {"a.png": image, "b.png": image.resize((70, 70))}
    elif change == "recompressed":
        image.save(tmp_path / "low.jpg", quality=20)
        images = {"a.png": image, "b.png": Image.open(tmp_path / "low.jpg")}
    else:
        images = {"a.png": image, "b.png": ImageEnhance.Brightness(image).enhance(1.2)}
    assert pairs_of(tmp_path, images) == {("a.png", "b.png"): "near: unchanged"}


def test_flipped_and_rotated_copies(tmp_path: Path) -> None:
    """Turned copies are found, but only when that search is switched on."""
    image = picture(1)
    images = {
        "a.png": image,
        "flip.png": image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "turn.png": image.transpose(Image.Transpose.ROTATE_90),
    }
    found = pairs_of(tmp_path, images)
    assert set(found) == {("a.png", "flip.png"), ("a.png", "turn.png"), ("flip.png", "turn.png")}
    assert found["a.png", "flip.png"] == "near: mirrored"
    assert pairs_of(tmp_path, images, check_turns=False) == {}
    assert len(set(TURN_NAMES)) == 8


def test_embeddings_find_what_the_hash_misses(tmp_path: Path) -> None:
    """A mirrored and cropped copy is found when an embedding suggests the pair."""
    images = [picture(n) for n in range(12)]
    images[1] = images[0].crop((10, 6, 120, 116)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    files = []
    for number, image in enumerate(images):
        files.append(str(tmp_path / f"{number}.png"))
        image.save(files[-1])
    embeddings = np.eye(12, dtype=np.float32)
    embeddings[1] = embeddings[0]
    strict = SETTINGS | {"max_hash_distance": 5}
    assert find_duplicates(files, strict).empty
    pairs = find_duplicates(files, strict, embeddings)
    assert pairs[["i", "j", "change", "source"]].values.tolist() == [
        [0, 1, "mirrored", "embedding"]
    ]


def test_broken_and_blank_images_are_skipped(tmp_path: Path) -> None:
    """Two broken files, or two nearly blank ones, are not called duplicates."""
    for name in ("x.png", "y.png"):
        (tmp_path / name).write_text("broken")
    grey = [np.full((64, 64), 100 + n, np.uint8) for n in range(2)]
    for n, pixels in enumerate(grey):
        Image.fromarray(pixels).save(tmp_path / f"blank{n}.png")
    files = [str(tmp_path / n) for n in ("x.png", "y.png", "blank0.png", "blank1.png")]
    assert find_duplicates(files, SETTINGS).empty


def test_groups_join_linked_pairs() -> None:
    """Images 0-1-2 are linked; 3 is alone."""
    pairs = pd.DataFrame({"i": [0, 1], "j": [1, 2]})
    assert duplicate_groups(pairs, 4).tolist() == [0, 0, 0, 3]
