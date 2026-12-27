"""Reproduce the five-pass Daily 3 gap experiment from saved draw history."""
from datetime import date, timedelta

import numpy as np
import pandas as pd

START = date(1984, 9, 1)
SEED = 20261227
DIGITS = np.arange(1000)[:, None] // np.array([100, 10, 1]) % 10


def mask_groups(n, year):
    """Five disjoint passes, no adjacent hidden results and two visible endpoints."""
    rng = np.random.default_rng(SEED + year - 1)
    groups = np.zeros(n, dtype=int)
    for i in range(1, n-1, 5):
        block = rng.permutation(5) + 1
        if block[0] == groups[i-1]:
            block[[0, 1]] = block[[1, 0]]
        size = min(n-1-i, 5)
        groups[i:i+size] = block[:size]
    return groups


def fit(digits):
    """Add-one categorical probabilities for each position in one target session."""
    prior = np.array([1 + np.bincount(col, minlength=10) for col in digits[1].T])
    terms = [prior / prior.sum(axis=1, keepdims=True)]
    for neighbor in (digits[0], digits[2]):
        pair = np.array([1 + np.bincount(10*y+x, minlength=100).reshape(10, 10)
                         for y, x in zip(digits[1].T, neighbor.T)])
        terms.append((pair / pair.sum(axis=2, keepdims=True)).transpose(0, 2, 1))
    return terms


def predict(model, left, right):
    """Predict with visible neighbors only. No target outcomes enter here."""
    prior, before, after = model
    one = prior * before[np.arange(3), DIGITS[left]]
    two = one * after[np.arange(3), DIGITS[right]]
    for weights in (one, two):
        p = weights / weights.sum(axis=2, keepdims=True)
        yield (p[:, 0, :, None, None] * p[:, 1, None, :, None] * p[:, 2, None, None, :]).reshape(-1, 1000)


def replay(stream):
    """Refit once per full September-August test year, using only ten prior years."""
    dates = stream.date.to_numpy()
    nums = stream.n.to_numpy()
    sessions = stream.session.to_numpy()
    cases, years = [], []
    first = START.year + 10
    for y in range(first, int(dates[-1][:4])+1):
        stop = START.replace(year=y+1)
        if (stop - timedelta(days=1)).isoformat() > dates[-1]:
            break
        bounds = [START.replace(year=t).isoformat() for t in (y-10, y, y+1)]
        lo, mid, end = np.searchsorted(dates, bounds)
        year = y - START.year + 1
        groups = mask_groups(end-mid, year)
        years.append(dict(year=year, train_from=dates[lo], train_to=dates[mid-1], train_n=mid-lo,
                          test_from=dates[mid], test_to=dates[end-1], test_n=end-mid))
        centers = np.arange(lo+1, mid-1)
        for session in ("Midday", "Evening"):
            train = centers[sessions[centers] == session]
            model = fit([DIGITS[nums[train+k]] for k in (-1, 0, 1)])
            for group in range(1, 6):
                ix = mid + np.flatnonzero((groups == group) & (sessions[mid:end] == session))
                if not len(ix):
                    continue
                # Inputs come from other mask groups. The same fit is used for all five passes.
                left, right = nums[ix-1], nums[ix+1]
                scores = list(predict(model, left, right))
                actual = nums[ix]
                batch = pd.DataFrame(dict(year=year, mask=group, date=dates[ix], session=session,
                                          previous=left, following=right, actual=actual,
                                          no_history=not len(train)))
                for method, probs in zip(("past", "both"), scores):
                    # Ties go to the smaller number, including a uniform model's 000.
                    p = probs[np.arange(len(ix)), actual]
                    ties = (probs == p[:, None]) & (np.arange(1000) < actual[:, None])
                    batch[method+"_pick"] = probs.argmax(axis=1)
                    batch[method+"_rank"] = 1 + (probs > p[:, None]).sum(axis=1) + ties.sum(axis=1)
                    batch[method+"_p"] = p
                batch.index = ix
                cases.append(batch)
    rows = pd.concat(cases).sort_index().reset_index(drop=True)
    for key in ("previous", "following", "actual", "past_pick", "both_pick"):
        rows[key] = rows[key].map("{:03d}".format)
    summary = pd.DataFrame(years).set_index("year")
    summary["n"] = rows.groupby("year").size()
    for method in ("past", "both"):
        for k in (1, 10, 100):
            summary[f"{method}_top{k}"] = (rows[method+"_rank"] <= k).groupby(rows.year).sum()
        summary[method+"_loss"] = (-np.log(rows[method+"_p"])).groupby(rows.year).mean()
    return rows, summary
