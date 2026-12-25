"""Tests for the basic checks, with small synthetic images."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from imageset_audit.checks import run_checks, uniform_share
from imageset_audit.io import load_dataset

SETTINGS = yaml.safe_load(Path("configs/checks.yaml").read_text(encoding="utf-8"))
RNG = np.random.default_rng(0)


def noise(width: int = 64, height: int = 64) -> Image.Image:
    """Return a normal-looking test image with random colours."""
    return Image.fromarray(RNG.integers(0, 256, (height, width, 3), dtype=np.uint8))


def found(root: Path, **changes) -> dict[str, list[str]]:
    """Run the checks and return the paths (or details) of each kind of finding."""
    settings = SETTINGS | {"min_class_images": 1, "rare_share": 0} | changes
    findings = run_checks(load_dataset(root), settings)[1]
    result: dict[str, list[str]] = {}
    for row in findings.itertuples():
        result.setdefault(row.check, []).append(row.path or row.detail)
    return result


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Return a dataset folder with one good image."""
    (tmp_path / "a").mkdir()
    noise().save(tmp_path / "a/good.png")
    return tmp_path


def test_good_image_has_no_findings(root: Path) -> None:
    """A clean dataset gives an empty list: no false alarms."""
    assert found(root) == {}


def test_unreadable_files(root: Path) -> None:
    """Cut-off, empty and fake images are all found."""
    noise(200, 200).save(root / "a/cut.jpg")
    data = (root / "a/cut.jpg").read_bytes()
    (root / "a/cut.jpg").write_bytes(data[: len(data) // 2])
    (root / "a/empty.jpg").touch()
    (root / "a/text.jpg").write_text("not an image")
    assert found(root) == {"unreadable": ["a/cut.jpg", "a/empty.jpg", "a/text.jpg"]}


def test_missing_file_in_csv(root: Path) -> None:
    """A CSV row without a file is reported."""
    (root / "d.csv").write_text("path,label\na/good.png,a\na/gone.png,a\n")
    assert found(root / "d.csv") == {"unreadable": ["a/gone.png"]}


def test_csv_columns_do_not_hide_our_measurements(root: Path) -> None:
    """A 'width' column in the client's CSV does not replace the real width."""
    (root / "d.csv").write_text("path,label,width\na/good.png,a,5\n")
    images, _ = run_checks(load_dataset(root / "d.csv"), SETTINGS)
    assert images["width"].tolist() == [64]


def test_blank_images(root: Path) -> None:
    """Plain and nearly plain images are found; a dark image with an object is not."""
    Image.new("RGB", (64, 64), "white").save(root / "a/white.png")
    Image.new("P", (64, 64), 3).save(root / "a/palette.png")
    nearly = np.full((64, 64), 100, np.uint8) + RNG.integers(0, 4, (64, 64), dtype=np.uint8)
    Image.fromarray(nearly).save(root / "a/nearly.png")
    dark = np.zeros((64, 64), np.uint8)
    dark[20:40, 20:40] = 200
    Image.fromarray(dark).save(root / "a/dark_object.png")
    assert found(root) == {"blank": ["a/nearly.png", "a/palette.png", "a/white.png"]}


def test_uniform_share_with_16_bit_images() -> None:
    """A 16-bit image that uses only low values is not called blank."""
    scan = RNG.integers(0, 900, (64, 64)).astype(np.uint16)
    assert uniform_share(scan, 5) < 0.5
    assert uniform_share(np.zeros((64, 64), np.uint16), 5) == 1.0


def test_sizes_and_shapes(root: Path) -> None:
    """Very small, very large and very long images are found."""
    noise(16, 16).save(root / "a/small.png")
    noise(300, 300).save(root / "a/large.png")
    noise(200, 40).save(root / "a/long.png")
    result = found(root, max_side=250)
    expected = {"too_small": ["a/small.png"], "too_large": ["a/large.png"]}
    assert result == expected | {"odd_shape": ["a/long.png"]}


def test_wrong_extension_and_rotation(root: Path) -> None:
    """A PNG named .jpg and a photo with a rotation tag are found."""
    noise().save(root / "a/fake.jpg", format="PNG")
    exif = Image.Exif()
    exif[0x0112] = 6
    noise().save(root / "a/turned.jpg", exif=exif)
    assert found(root) == {"wrong_extension": ["a/fake.jpg"], "rotated_by_exif": ["a/turned.jpg"]}


def test_rare_format_and_mode(root: Path) -> None:
    """The few images with another format or colour mode are reported."""
    for number in range(9):
        noise().save(root / f"a/{number}.png")
    noise().convert("L").save(root / "a/grey.bmp")
    result = found(root, rare_share=0.1)
    assert result["rare_format"] == ["file format BMP: 1 of 11 images"]
    assert result["rare_mode"] == ["colour mode L: 1 of 11 images"]


def make_csv(root: Path, rows: list[tuple[str, str, str]]) -> Path:
    """Write a CSV whose rows (path, label, split) can use the one good image."""
    lines = ["path,label,split", *(",".join(row) for row in rows)]
    (root / "d.csv").write_text("\n".join(lines), encoding="utf-8")
    return root / "d.csv"


def test_class_problems(root: Path) -> None:
    """Uneven, missing and small classes are found in the right split."""
    rows = []
    for split, label, count in [("train", "a", 8), ("train", "b", 2), ("test", "a", 5)]:
        for number in range(count):
            name = f"a/{split}_{label}_{number}.png"
            noise().save(root / name)
            rows.append((name, label, split))
    result = found(make_csv(root, rows), min_class_images=3)
    assert result == {
        "missing_class": ["split 'test': no images of class 'b'"],
        "small_class": ["split 'train': class 'b' has 2 images"],
        "class_imbalance": ["split 'train': 'a' has 8 images, 'b' has 2 (4.0 times fewer)"],
    }


def test_label_and_listing_problems(root: Path) -> None:
    """Look-alike names, an empty label and an image listed twice are found."""
    noise().save(root / "a/2.png")
    noise().save(root / "a/3.png")
    rows = [("a/good.png", "Cat", "train"), ("a/good.png", "cat", "test")]
    rows += [("a/2.png", "", "train"), ("a/3.png", "cat", "train"), ("a/2.png", "Cat", "test")]
    result = found(make_csv(root, rows))
    assert result["similar_class_names"] == ["'Cat' / 'cat'"]
    assert result["missing_label"] == ["a/2.png"]
    assert result["listed_twice"] == ["a/2.png", "a/good.png"]


def test_dataset_without_labels_says_not_checked(tmp_path: Path) -> None:
    """Class balance is reported as not checked when there are no labels."""
    noise().save(tmp_path / "1.png")
    assert list(found(tmp_path)) == ["not_checked"]


def test_format_that_gives_away_the_label(root: Path) -> None:
    """All sick images are PNG and all healthy ones are BMP: a shortcut."""
    for number in range(10):
        for label, suffix in (("sick", "png"), ("healthy", "bmp")):
            (root / label).mkdir(exist_ok=True)
            noise().save(root / f"{label}/{number}.{suffix}")
    (root / "a/good.png").unlink()
    details = found(root, min_class_images=5)["label_shortcut"]
    assert len(details) == 1
    assert "from format alone is right for 100.0%" in details[0]


def test_mixed_formats_without_a_shortcut(root: Path) -> None:
    """Both classes use both formats equally: no false alarm."""
    for number in range(10):
        for label in ("b", "c"):
            (root / label).mkdir(exist_ok=True)
            noise().save(root / f"{label}/{number}.{'png' if number % 2 else 'bmp'}")
    (root / "a/good.png").unlink()
    assert "label_shortcut" not in found(root, min_class_images=5)


def test_fast_uniform_share_equals_the_plain_formula() -> None:
    """Counting 8-bit values gives exactly the same share as a normal median."""
    for number in range(60):
        shape = (*RNG.integers(1, 20, 2), *((3,) if number % 2 else ()))
        pixels = RNG.integers(0, 40, shape, dtype=np.uint8)
        colours = pixels.reshape(-1, 3 if number % 2 else 1).astype(float)
        near = np.abs(colours - np.median(colours, axis=0)) <= 7.5
        assert uniform_share(pixels, 7.5) == near.all(axis=1).mean()
