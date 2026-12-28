"""Retrospective calendar associations for Daily 3 digit positions.

The 24 Pearson tests share draws. Holm's step-down correction controls
family-wise error across all factors, sessions and positions without
assuming independence between tests. Tests describe marginal associations.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.stats import chi2_contingency

HOLIDAY_DEFINITION = (
    "US federal holidays from pandas USFederalHolidayCalendar, including "
    "both actual dates and observed weekdays. Juneteenth starts in 2021."
)


@lru_cache(maxsize=16)
def _holidays(first_year, last_year):
    calendar = USFederalHolidayCalendar()
    observed = calendar.holidays(start=f"{first_year}-01-01", end=f"{last_year}-12-31")
    # The calendar moves fixed-date holidays to weekdays. Add their weekend
    # dates back without shifting weekday-based holidays or changing the rules.
    actual = []
    for rule in calendar.rules:
        if rule.observance is None:
            continue
        for year in range(first_year, last_year + 1):
            day = pd.Timestamp(year=year, month=rule.month, day=rule.day)
            if rule.start_date is not None and day < rule.start_date:
                continue
            if rule.end_date is not None and day > rule.end_date:
                continue
            actual.append(day)
    return observed.union(pd.DatetimeIndex(actual))


def holiday_flags(dates):
    """Return a boolean array aligned with ISO dates, preserving duplicates."""
    days = pd.DatetimeIndex(dates)
    if days.empty:
        return np.empty(0, dtype=bool)
    if days.hasnans:
        raise ValueError("Calendar dates must be present.")
    return days.isin(_holidays(days.min().year, days.max().year))


def calendar_report(s):
    """Check each calendar factor against each digit within each session.

    Input is automl.common.load_stream() or its date, draw_type and n columns.
    Empty and constant comparisons are untestable and skipped.
    """
    dates = pd.DatetimeIndex(s["date"])
    factors = {
        "weekday": dates.dayofweek.to_numpy(),
        "day_of_month": dates.day.to_numpy(),
        "month": dates.month.to_numpy(),
        "holiday": holiday_flags(dates),
    }
    tests = []
    for session in ("midday", "evening"):
        mask = s["draw_type"].to_numpy() == session
        numbers = s["n"].to_numpy(dtype=int)[mask]
        if not len(numbers):
            continue
        for factor, labels in factors.items():
            groups, index = np.unique(labels[mask], return_inverse=True)
            if len(groups) < 2:
                continue
            for position, divisor in (("hundreds", 100), ("tens", 10), ("ones", 1)):
                digits = numbers // divisor % 10
                counts = np.bincount(index * 10 + digits, minlength=len(groups) * 10)
                table = counts.reshape(-1, 10)
                table = table[:, table.sum(axis=0) > 0]
                dimension = min(table.shape) - 1
                if dimension < 1:
                    continue
                chi2, p, dof, _ = chi2_contingency(table, correction=False)
                tests.append({
                    "session": session, "factor": factor, "position": position,
                    "n": len(numbers), "chi2": float(chi2), "dof": int(dof),
                    "p": float(p), "cramers_v": float(np.sqrt(chi2 / (len(numbers) * dimension))),
                })

    tests.sort(key=lambda test: test["p"])
    adjusted = 0.0
    for i, test in enumerate(tests):
        adjusted = min(1.0, max(adjusted, (len(tests) - i) * test["p"]))
        test["p_adjusted"] = adjusted
    alpha = 0.05
    return {
        "n_tests": len(tests), "correction": "Holm", "alpha": alpha,
        "n_significant": sum(test["p_adjusted"] <= alpha for test in tests),
        "holiday_definition": HOLIDAY_DEFINITION, "tests": tests,
    }
