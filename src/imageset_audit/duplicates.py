"""Find exact, perceptual and embedding-based duplicate images.

Four kinds of evidence, from strongest to weakest:
1. `same_file`: the files are identical, byte for byte.
2. `same_pixels`: the files differ, but the decoded pixels are identical.
3. `near`: the images look alike. Perceptual hashes and image embeddings suggest
   pairs quickly, and a careful pixel comparison then confirms each one.
4. `possible`: a weaker match. Many are real copies and many are only similar
   scenes, so a human must look at them.
"""

import hashlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

THUMB = 32  # side of the small grey image used for hashing and correlation
# The 8 ways to flip and turn a square image. Number 0 is "unchanged".
TURNS = [(turns, flip) for flip in (False, True) for turns in range(4)]
TURN_NAMES = [
    f"{'mirrored' if flip else ''}{' and ' if flip and turns else ''}"
    f"{f'rotated {turns * 90}' if turns else ''}"
    or "unchanged"
    for turns, flip in TURNS
]


def blocks(count: int, size: int = 4096) -> list[slice]:
    """Divide `count` items into slices of at most `size`, to save memory."""
    return [slice(start, start + size) for start in range(0, count, size)]


def fingerprint(file: str) -> tuple[str, str, np.ndarray] | None:
    """Return the file hash, pixel hash and small grey image, or None if unreadable."""
    try:
        data = Path(file).read_bytes()
        with Image.open(file) as image:
            image.load()
            # Keep 16-bit values as they are; turn all normal images into RGB.
            exact = image if image.mode.startswith(("I", "F")) else image.convert("RGB")
            pixels = np.asarray(exact)
            grey = Image.fromarray(_to_8_bit(pixels)).convert("L")
            thumb = np.asarray(grey.resize((THUMB, THUMB), Image.Resampling.BOX))
    except Exception:  # the basic checks report unreadable files, with the reason
        return None
    pixel_hash = hashlib.sha256(f"{pixels.shape}{pixels.dtype}".encode() + pixels.tobytes())
    return hashlib.sha256(data).hexdigest(), pixel_hash.hexdigest(), thumb


def _to_8_bit(pixels: np.ndarray) -> np.ndarray:
    """Scale 16-bit or float pixels to 0-255; leave normal pixels unchanged."""
    if pixels.dtype == np.uint8:
        return pixels
    low, high = float(pixels.min()), float(pixels.max())
    return ((pixels - low) / max(high - low, 1e-9) * 255).astype(np.uint8)


def fingerprint_all(files: list[str], workers: int = 4) -> tuple[pd.DataFrame, np.ndarray]:
    """Fingerprint every file. Unreadable files get empty hashes and a zero thumb."""
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(fingerprint, files))
    empty = ("", "", np.zeros((THUMB, THUMB), np.uint8))
    rows = [result or empty for result in results]
    hashes = pd.DataFrame([row[:2] for row in rows], columns=["file_hash", "pixel_hash"])
    return hashes, np.stack([row[2] for row in rows])


def turn(thumbs: np.ndarray, number: int) -> np.ndarray:
    """Flip and rotate a stack of square images (see TURNS)."""
    turns, flip = TURNS[number]
    return np.rot90(thumbs[:, :, ::-1] if flip else thumbs, turns, axes=(1, 2))


def perceptual_hash(thumbs: np.ndarray, hash_size: int) -> np.ndarray:
    """Return one pHash per image as +1/-1 values.

    A cosine transform (DCT) describes an image as a mix of slow and fast waves.
    The slow waves hold the main shapes. Each bit says whether one slow wave is
    stronger than the image's typical (median) wave, so small changes in size,
    brightness or compression change only a few bits.
    """
    n = np.arange(THUMB)
    dct = np.cos(np.pi * (2 * n[None] + 1) * n[:hash_size, None] / (2 * THUMB)).astype(np.float32)
    waves = (dct @ thumbs @ dct.T).reshape(len(thumbs), hash_size**2)[
        :, 1:
    ]  # drop the brightness wave
    return np.where(waves > np.median(waves, axis=1, keepdims=True), 1, -1).astype(np.float32)


def normalise(vectors: np.ndarray, centre: bool = True) -> np.ndarray:
    """Centre each vector and scale it to length 1, so a dot product is a correlation."""
    flat = vectors.reshape(len(vectors), int(np.prod(vectors.shape[1:]))).astype(np.float32)
    if centre:
        flat = flat - flat.mean(axis=1, keepdims=True)
    return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-6)


def similar_pairs(
    left: np.ndarray, right: np.ndarray, minimum: float
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (i, j, score) for all pairs i < j whose dot product is at least `minimum`.

    It compares every image with every other image, in blocks that fit in memory.
    """
    for part in blocks(len(left), 512):
        start = part.start
        scores = left[part] @ right[start:].T
        rows, columns = np.nonzero(scores >= minimum)
        keep = columns > rows
        rows, columns = rows[keep], columns[keep]
        yield rows + start, columns + start, scores[rows, columns]


CORE = 24  # side of the centre part that is searched for in the other image


def _window_samplers() -> np.ndarray:
    """Return matrices that cut a window out of 32 pixels and stretch it to 24.

    Windows are 20 to 32 pixels long and start at every possible position.
    """
    samplers = []
    for length in range(20, THUMB + 1, 2):
        for start in range(THUMB - length + 1):
            centres = start + (np.arange(CORE) + 0.5) * length / CORE - 0.5
            low = np.clip(np.floor(centres).astype(int), 0, THUMB - 2)
            weight = np.clip(centres - low, 0, 1)
            sampler = np.zeros((CORE, THUMB), np.float32)
            sampler[np.arange(CORE), low] = 1 - weight
            sampler[np.arange(CORE), low + 1] = weight
            samplers.append(sampler)
    return np.stack(samplers)


SAMPLERS = _window_samplers()
SAMPLER_SUMS = SAMPLERS.sum(axis=1)
SAMPLER_GRAMS = np.einsum("wsk,wsl->wkl", SAMPLERS, SAMPLERS).reshape(len(SAMPLERS), -1)
TURN_MARGIN = 0.20  # a turned pair must correlate this much better to be tried


def aligned_correlation(one: np.ndarray, other: np.ndarray, minimum: float = -1.0) -> np.ndarray:
    """Compare stacks of small grey images, allowing small shifts, crops and stretching.

    `one` and `other` hold N images each, and pair number n is (one[n], other[n]).
    The centre of each image is searched for in the other one, at many positions
    and sizes. The result is the best correlation, in the weaker direction. Pairs
    below `minimum` in the first direction are not compared in the second one.
    """
    scores = _best_match(one, other)
    left = np.flatnonzero(scores >= minimum)
    if len(left):
        scores[left] = np.minimum(scores[left], _best_match(other[left], one[left]))
    return scores


def _best_match(images: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Return the best correlation of each template's centre with any window.

    A window W = R @ image @ C.T is cut out by two samplers, one for the rows (R)
    and one for the columns (C). Its sum, its sum of squares and its product with
    the centre are computed directly, which is much faster than building every W.
    """
    count, windows = len(images), len(SAMPLERS)
    edge = (THUMB - CORE) // 2
    centres = templates[:, edge : edge + CORE, edge : edge + CORE]
    centres = centres - centres.mean(axis=(1, 2), keepdims=True)
    rows = np.matmul(SAMPLERS[None], images[:, None]).transpose(0, 1, 3, 2)  # n, R, 32, 24
    squares = np.matmul(rows, rows.transpose(0, 1, 3, 2)).reshape(count, windows, -1)
    squares = squares @ SAMPLER_GRAMS.T
    product = np.matmul(rows, centres[:, None]).transpose(0, 1, 3, 2).reshape(count, windows, -1)
    product = product @ SAMPLERS.reshape(windows, -1).T
    total = SAMPLER_SUMS @ images @ SAMPLER_SUMS.T
    spread = np.sqrt(np.maximum(squares - total**2 / CORE**2, 0))
    norms = np.linalg.norm(centres, axis=(1, 2))[:, None, None]
    return (product / np.maximum(spread * norms, 1e-3)).reshape(count, -1).max(axis=1)


def exact_pairs(hashes: pd.DataFrame) -> pd.DataFrame:
    """Link identical files, and files with identical pixels.

    Each copy is linked to the first image of its set, so 100 copies give 99
    rows instead of 4,950.
    """
    rows = []
    for column, kind in (("file_hash", "same_file"), ("pixel_hash", "same_pixels")):
        known = hashes[hashes[column] != ""]
        for same in known.groupby(column).indices.values():
            positions = known.index[same]
            rows += [(positions[0], other, kind, 1.0, "unchanged") for other in positions[1:]]
    pairs = pd.DataFrame(rows, columns=["i", "j", "kind", "score", "change"])
    # A file can be in both sets: same_file comes first and wins.
    return pairs.drop_duplicates(["i", "j"])


def hash_candidates(thumbs: np.ndarray, settings: dict) -> pd.DataFrame:
    """Suggest pairs with similar perceptual hashes, also when flipped or rotated."""
    size = settings["hash_size"]
    base = perceptual_hash(thumbs, size)
    bits = base.shape[1]
    minimum = bits - 2 * settings["max_hash_distance"]  # dot product of +1/-1 bits
    parts = []
    for number in range(len(TURNS) if settings["check_turns"] else 1):
        turned = perceptual_hash(turn(thumbs, number), size)
        for i, j, _ in similar_pairs(base, turned, minimum):
            parts.append(pd.DataFrame({"i": i, "j": j, "turn": number}))
    return pd.concat(parts, ignore_index=True)


def embedding_candidates(embeddings: np.ndarray, neighbours: int, minimum: float) -> pd.DataFrame:
    """Suggest the nearest neighbours of each image, if they are similar enough.

    The average embedding is removed first. In a set of liver scans, for example,
    everything looks like a liver scan, and only the differences are useful.
    """
    vectors = normalise(embeddings - embeddings.mean(axis=0), centre=False)
    count = min(neighbours, len(vectors) - 1)
    parts = []
    for part in blocks(len(vectors), 512):
        start = part.start
        scores = vectors[part] @ vectors.T
        rows = np.arange(len(scores))
        scores[rows, rows + start] = -2  # an image is not its own neighbour
        nearest = np.argpartition(scores, -count, axis=1)[:, -count:]
        kept = np.take_along_axis(scores, nearest, axis=1) >= minimum
        left, right = np.repeat(rows + start, count)[kept.ravel()], nearest[kept]
        parts.append(np.column_stack([np.minimum(left, right), np.maximum(left, right)]))
    pairs = pd.DataFrame(np.concatenate(parts), columns=["i", "j"])
    return pairs.drop_duplicates().assign(turn=0)


def add_turned(pairs: pd.DataFrame, thumbs: np.ndarray) -> pd.DataFrame:
    """Add a flipped or rotated version of a pair when it fits clearly better."""
    left, right = pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)
    scores = np.empty((len(TURNS), len(pairs)), np.float32)
    for part in blocks(len(pairs)):
        base, other = normalise(thumbs[left[part]]), thumbs[right[part]]
        for number in range(len(TURNS)):
            scores[number, part] = np.einsum("ij,ij->i", base, normalise(turn(other, number)))
    better = scores.max(axis=0) > scores[0] + TURN_MARGIN
    extra = pairs[better].assign(turn=scores.argmax(axis=0)[better])
    return pd.concat([pairs, extra], ignore_index=True)


def compare_pairs(pairs: pd.DataFrame, thumbs: np.ndarray, minimum: float) -> np.ndarray:
    """Return the aligned correlation of every pair, in its given orientation."""
    scores = np.empty(len(pairs))
    for number, same_turn in pairs.reset_index(drop=True).groupby("turn"):
        turned = turn(thumbs, number)
        positions = same_turn.index.to_numpy()
        left, right = same_turn["i"].to_numpy(int), same_turn["j"].to_numpy(int)
        for part in blocks(len(positions), 128):
            one = thumbs[left[part]].astype(np.float32)
            other = turned[right[part]].astype(np.float32)
            scores[positions[part]] = aligned_correlation(one, other, minimum)
    return scores


def near_pairs(
    thumbs: np.ndarray, settings: dict, embeddings: np.ndarray | None = None
) -> pd.DataFrame:
    """Find images that look alike: fast suggestions first, then a careful check.

    Perceptual hashes and (if given) embeddings suggest pairs. A pair counts only
    if the two images also match when one is slid and stretched over the other.
    """
    # Nearly plain images all look the same, so a comparison would mean nothing.
    contrast = [thumbs[part].std(axis=(1, 2)) for part in blocks(len(thumbs))]
    usable = np.flatnonzero(np.concatenate(contrast) >= settings["min_contrast"])
    columns = ["i", "j", "turn", "source"]
    if len(usable) < 2:
        return pd.DataFrame(columns=[*columns, "score", "change", "kind"])
    thumbs = thumbs[usable]
    pairs = hash_candidates(thumbs, settings).assign(source="hash")
    if embeddings is not None:
        more = embedding_candidates(
            embeddings[usable], settings["neighbours"], settings["min_similarity"]
        )
        if settings["check_turns"]:
            more = add_turned(more, thumbs)
        pairs = pd.concat([pairs, more.assign(source="embedding")], ignore_index=True)
    pairs = pairs.drop_duplicates(["i", "j", "turn"])
    pairs["score"] = compare_pairs(pairs, thumbs, settings["min_correlation"])
    pairs = pairs[pairs["score"] >= settings["min_correlation"]]
    strong = pairs["score"] >= settings["strong_correlation"]
    pairs["kind"] = np.where(strong, "near", "possible")
    # The same pair can match in several orientations; keep the best one.
    pairs = pairs.sort_values("score", ascending=False, kind="stable").drop_duplicates(["i", "j"])
    pairs["i"], pairs["j"] = usable[pairs["i"]], usable[pairs["j"]]
    return pairs.assign(change=[TURN_NAMES[number] for number in pairs["turn"]])


def find_duplicates(
    files: list[str], settings: dict, embeddings: np.ndarray | None = None
) -> pd.DataFrame:
    """Return all duplicate pairs: positions i and j, kind, score and change."""
    hashes, thumbs = fingerprint_all(files)
    return combine_pairs(hashes, thumbs, settings, embeddings)


def combine_pairs(
    hashes: pd.DataFrame, thumbs: np.ndarray, settings: dict, embeddings: np.ndarray | None = None
) -> pd.DataFrame:
    """Join exact and near pairs, from fingerprints that were already computed.

    Only the first image of each exact set takes part in the near search.
    """
    exact = exact_pairs(hashes)
    first = np.setdiff1d(np.arange(len(hashes)), exact["j"].to_numpy(dtype=int))
    near = near_pairs(thumbs[first], settings, None if embeddings is None else embeddings[first])
    near["i"], near["j"] = first[near["i"].astype(int)], first[near["j"].astype(int)]
    columns = ["i", "j", "kind", "score", "change", "source"]
    return pd.concat([exact.assign(source="exact"), near], ignore_index=True)[columns]


def duplicate_groups(pairs: pd.DataFrame, count: int) -> np.ndarray:
    """Give every image a group number. Linked images share the same number."""
    parent = np.arange(count)

    def top(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for i, j in zip(pairs["i"], pairs["j"], strict=True):
        a, b = sorted((top(i), top(j)))
        parent[b] = a
    return np.array([top(item) for item in range(count)])
