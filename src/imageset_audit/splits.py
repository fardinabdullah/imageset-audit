"""Create dataset splits that keep related images together."""

import random
from collections.abc import Mapping


def split_groups(
    group_labels: Mapping[str, str], ratios: Mapping[str, float], seed: int
) -> dict[str, str]:
    """Place each group (for example, a patient) in exactly one split.

    Groups are shuffled and divided separately for each class, so every split
    keeps about the same class balance.

    Args:
        group_labels: The class of each group.
        ratios: The share of groups for each split. The shares must add up to 1.
        seed: Makes the random split repeatable.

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
        start, share = 0, 0.0
        for split, ratio in ratios.items():
            share += ratio
            end = round(share * len(groups))
            result.update(dict.fromkeys(groups[start:end], split))
            start = end
    return result
