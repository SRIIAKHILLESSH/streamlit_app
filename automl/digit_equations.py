"""Fit a three-digit expression. h(X), t(X), u(X) select hundreds, tens, units.

The displayed tuple gives the three output digits in that order. Reduce each
expression modulo ten independently, without carries between positions.
"""
from itertools import combinations

import numpy as np


FEATURES = ("X", "Y", "Z", "D", "M", "W", "T", "S", "L7", "L14")
PLACES = (("h", 100), ("t", 10), ("u", 1))
NAMES = tuple(f"{place}({key})" for key in FEATURES for place, _ in PLACES)


def _digits(values):
    return np.array([(values // divisor) % 10 for _, divisor in PLACES], dtype=np.int8)


def _expressions(columns):
    """Offset alone, signed single digits, then signed pairs without permutations."""
    yield (), np.zeros(columns.shape[1], dtype=np.int8)
    varying = np.flatnonzero(np.ptp(columns, axis=1))
    for i in varying:
        yield ((i, 1),), columns[i]
        yield ((i, -1),), -columns[i]
    for i, j in combinations(varying, 2):
        for sign in (1, -1):
            pair = columns[i] + sign * columns[j]
            yield ((i, 1), (j, sign)), pair
            yield ((i, -1), (j, -sign)), -pair


def fit_predict(x, train, test):
    """Maximize training digit matches separately, then count joint exact hits.

    Each position, expression and offset scored counts as one trial. Ties favor
    fewer terms, then feature order and the smallest offset. Test labels are
    never accessed. All features must already be known at prediction time.
    """
    if not len(train):
        raise ValueError("At least one training draw is required")
    cols = np.vstack([_digits(x[key][train]) for key in FEATURES])
    y = _digits(x["actual"][train])
    # A signed pair lies in [-18, 18]. Adding 20 avoids negative remainders.
    target = y + 20
    bins = np.array([[0], [10], [20]], dtype=np.int8)
    best = [-1] * 3
    winners = [None] * 3
    seen = set()
    for terms, base in _expressions(cols):
        # Shifts of a previous column generate the same ten offset candidates.
        key = ((base + 20 - base[0]) % 10).tobytes()
        if key in seen:
            continue
        seen.add(key)
        offsets = (target - base) % 10 + bins
        counts = np.bincount(offsets.ravel(), minlength=30).reshape(3, 10)
        for pos, offset in enumerate(counts.argmax(axis=1)):
            hits = counts[pos, offset]
            if hits > best[pos]:
                best[pos] = hits
                winners[pos] = (terms, int(offset))

    future = np.vstack([_digits(x[key][test]) for key in FEATURES])
    equation = []
    pred = np.zeros(len(test), dtype=int)
    correct = np.ones(len(train), dtype=bool)
    for pos, (terms, offset) in enumerate(winners):
        expr = "".join(("+" if sign > 0 else "-") + NAMES[i] for i, sign in terms)
        equation.append((expr + (f"+{offset}" if offset or not terms else "")).lstrip("+"))
        fitted = offset + sum(sign * cols[i] for i, sign in terms)
        digit = offset + sum(sign * future[i] for i, sign in terms)
        correct &= fitted % 10 == y[pos]
        pred = pred * 10 + digit % 10
    return {"pred": pred, "formula": "(" + ", ".join(equation) + ") mod 10 per digit",
            "tried": 30 * len(seen), "fit_hits": int(correct.sum())}
