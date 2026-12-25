"""Create dataset splits that keep related images together."""

import random
from collections.abc import Mapping


def split_groups(
    group_labels: Mapping[str, str],
    group_sizes: Mapping[str, int],
    ratios: Mapping[str, float],
    seed: int,
) -> dict[str, str]:
    """Place each group (for example, a patient) in exactly one split.

    Each class is divided separately, and image counts are balanced: the largest
    groups are placed first, each in the split that still misses the most images.

    Args:
        group_labels: The class of each group.
        group_sizes: The number of images of each group.
        ratios: The share of images for each split. The shares must add up to 1.
        seed: Makes the random order of equally large groups repeatable.

    Returns:
        The split name of each group.
    """
    if abs(sum(ratios.values()) - 1) > 1e-9:
        raise ValueError("Split ratios must add up to 1.")
    rng = random.Random(seed)
    result: dict[str, str] = {}
    for label in sorted(set(group_labels.values())):
        groups = sorted(g for g, group_label in group_labels.items() if group_label == label)
        rng.shuffle(groups)
        groups.sort(key=lambda group: -group_sizes[group])
        total = sum(group_sizes[group] for group in groups)
        missing = {split: ratio * total for split, ratio in ratios.items()}
        for group in groups:
            split = max(missing, key=missing.get)
            missing[split] -= group_sizes[group]
            result[group] = split
    return result
