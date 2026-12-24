"""Download files and check that they arrived complete and unchanged."""

import hashlib
import shutil
import urllib.request
from pathlib import Path


def sha256_of(path: Path) -> str:
    """Return the SHA-256 checksum of a file, reading it in 1 MB pieces."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, target: Path, sha256: str) -> Path:
    """Download `url` to `target`, unless a correct copy is already there.

    Raises:
        ValueError: If the downloaded file does not have the expected checksum.
    """
    if target.exists() and sha256_of(target) == sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    print(f"Downloading {target.name} ...")
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    actual = sha256_of(partial)
    if actual != sha256:
        partial.unlink()
        raise ValueError(f"{target.name}: expected checksum {sha256}, got {actual}")
    partial.replace(target)
    return target
