"""Calendar hypotheses and retrospective checks on a frozen replay window."""
import calendar

import numpy as np

from automl.calendar_checks import HOLIDAY_DEFINITION
from automl.equation_math import metrics

# Monday through Sunday. Each expression uses only calendar values or past
# results. X is the last result and L14 is one week ago on a two-draw schedule.
WEEK = [
    "X + (X - L14) / 7 + D",
    "(X - 500)**2 / 500 + 80 * sin(Y / 100)",
    "999 * exp(-X / 500)",
    "500 + (X - 500)**3 / 250000",
    "500 + 450 * sin(X / 159 + M)",
    "4 * X * (1 - X / 1000) + 30 * sin(Y)",
    "(X + Y + L14) / 3 + 50 * sin(D) + (X % 31)",
]


def calendar_expressions():
    """Return predefined alternatives, including a synthetic holiday shock."""
    return {
        "Weekly drift": "L14 + (X - Y) / 7 + W",
        "Monthly season": "X + 60 * sin(6.2831853 * M / 12) + 2 * D",
        "Monthly curve": "Y + (M - 6)**2 - D",
        "Year trend": "L14 + 3 * T + (T * M) / 12",
        "Annual and session": "500 + 200 * cos(0.5235988 * M) + 35 * S + T",
        "Holiday shock": "X + H * (L14 - X)",
        "Holiday and rise": "X + (1 - R) * G * D - H * 100",
        "Calendar reset": "X * (1 - R) + R * (L14 % 101) + W * S",
    }


_FACTORS = {
    "weekday": ("W", lambda w: calendar.day_name[w - 1]),
    "month": ("M", lambda m: calendar.month_name[m]),
    "year": ("T", lambda t: str(t + 2010)),
    "session": ("S", lambda s: ("Midday", "Evening")[s]),
    "holiday": ("H", lambda h: ("Other day", "Federal holiday")[h]),
    "day_of_month": ("D", str),
}
_SIMULATIONS = 1999
_SEED = 20250101


def _association(index, digits, rng):
    """Compare the observed digit table to shuffles with identical margins."""
    levels, codes = np.unique(digits, return_inverse=True)
    groups = np.bincount(index)
    dimension = min(len(groups), len(levels)) - 1
    if dimension < 1:
        return None
    expected = np.outer(groups, np.bincount(codes)).ravel() / len(index)
    offset = index * len(levels)

    def statistic(samples):
        # Build one contingency table per shuffle in the batch.
        strides = np.arange(len(samples))[:, None] * expected.size
        cells = (samples + offset + strides).ravel()
        counts = np.bincount(cells, minlength=len(samples) * expected.size)
        return (((counts.reshape(len(samples), -1) - expected)**2) / expected).sum(axis=1)

    observed = float(statistic(codes[None, :])[0])
    extreme = 0
    for i in range(0, _SIMULATIONS, 100):
        block = np.broadcast_to(codes, (min(100, _SIMULATIONS - i), len(codes)))
        simulated = statistic(rng.permuted(block, axis=1))
        extreme += int(np.count_nonzero(simulated >= observed - 1e-10))
    return dict(chi2=observed, cramers_v=float(np.sqrt(observed / (len(index) * dimension))),
                p=(extreme + 1) / (_SIMULATIONS + 1))


def calendar_report(frame, predictions):
    """Describe one-step replay errors and associations in the supplied years.

    Each test checks one digit position, pooling both sessions. Randomly
    shuffling the digits preserves the distribution even for scarce holiday
    or day-of-month groups. The Holm adjustment covers every test together.
    """
    actual = frame["actual"].to_numpy(dtype=int)
    predicted = np.asarray(predictions, dtype=float)
    if (not len(actual) or predicted.shape != actual.shape or
            not np.all((predicted >= 0) & (predicted <= 999) & (predicted == np.rint(predicted)))):
        raise ValueError("Expected one integer from 000 to 999 for every replay draw")
    groups, tests = [], []
    rng = np.random.default_rng(_SEED)
    for factor, (key, label) in _FACTORS.items():
        levels, index = np.unique(frame[key].to_numpy(dtype=int), return_inverse=True)
        for i, level in enumerate(levels):
            mask = index == i
            groups.append(dict(factor=factor, label=label(int(level)),
                               **metrics(actual[mask], predicted[mask])))
        for position, divisor in (("hundreds", 100), ("tens", 10), ("ones", 1)):
            result = _association(index, actual // divisor % 10, rng)
            if result is not None:
                tests.append(dict(factor=factor, position=position, n=len(actual), **result))

    tests.sort(key=lambda row: row["p"])
    adjusted = 0.0
    for i, row in enumerate(tests):
        adjusted = min(1.0, max(adjusted, (len(tests) - i) * row["p"]))
        row["p_adjusted"] = adjusted
    alpha = 0.05
    return dict(groups=groups, tests=tests, correction="Holm", alpha=alpha,
                n_tests=len(tests), n_significant=sum(t["p_adjusted"] <= alpha for t in tests),
                simulations=_SIMULATIONS, seed=_SEED, holiday_definition=HOLIDAY_DEFINITION)
