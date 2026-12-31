"""Keep related examples together across partitions and fit folds."""

from __future__ import annotations

from collections import Counter
import random

import numpy as np


def grouped_split(trainset, valset, checkset, group_by, check_fraction, n_folds, seed, *, blended=False):
    """Encode groups once, in encounter order. Only ordinal IDs enter the run record."""
    codes = {}

    def index(examples):
        rows = []
        for ex in examples:
            try:
                key = ex[group_by] if isinstance(group_by, str) else group_by(ex)
                if key is None or key != key:
                    raise ValueError("Missing group ID.")
                rows.append((ex, codes.setdefault(key, len(codes))))
            except (KeyError, AttributeError, TypeError, ValueError) as exc:
                raise ValueError("group_by must give a nonmissing, hashable ID for every example.") from exc
        if not rows:
            raise ValueError("Grouped partitions cannot be empty.")
        return rows

    def ids(rows):
        return [g for _, g in rows]

    def partition(rows, fraction, left_min, right_min):
        counts = Counter(ids(rows))
        order = list(counts)
        if len(order) < left_min + right_min:
            raise ValueError(f"Need at least {left_min + right_min} groups for this split.")
        random.Random(seed).shuffle(order)
        sizes = np.cumsum([counts[g] for g in order])
        k = min(range(right_min, len(order) - left_min + 1), key=lambda i: abs(sizes[i - 1] - fraction * len(rows)))
        held = set(order[:k])
        return [r for r in rows if r[1] not in held], [r for r in rows if r[1] in held]

    if checkset is None and not 0 <= check_fraction < 1:
        raise ValueError("Grouped check_fraction must be in [0, 1).")
    fit = index(trainset)
    min_fit = 3 if blended else (2 if n_folds >= 2 else 1)
    if valset is None:
        fit, search = partition(fit, 1 / 3, min_fit, 1 + int(checkset is None and check_fraction > 0))
    else:
        search = index(valset)
    if len(set(ids(fit))) < min_fit:
        raise ValueError(f"Grouped cross-fitting needs at least {min_fit} training groups.")
    if checkset is not None:
        check = index(checkset)
    elif check_fraction:
        search, check = partition(search, check_fraction, 1, 1)
    else:
        check = search
    if set(ids(fit)).intersection(ids(search) + ids(check)) or (
        check is not search and set(ids(search)).intersection(ids(check))
    ):
        raise ValueError("A group appears in more than one of trainset, valset and checkset.")
    parts = (fit, search, check)
    return tuple([ex for ex, _ in rows] for rows in parts), tuple(ids(rows) for rows in parts)


def group_folds(groups, n_folds, seed):
    """Place large groups first, breaking size ties reproducibly."""
    counts = Counter(groups)
    k = min(n_folds, len(counts))
    if k < 2:
        return None
    order = list(counts)
    random.Random(seed).shuffle(order)
    loads = [0] * k
    assignment = {}
    for g in sorted(order, key=counts.get, reverse=True):
        fold = min(range(k), key=loads.__getitem__)
        assignment[g] = fold
        loads[fold] += counts[g]
    return np.array([assignment[g] for g in groups])
