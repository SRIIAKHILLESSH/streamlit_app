"""Daily 3 next-draw experiments. The baseline assumes independent, fair draws."""
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

START = "2020-01-01"
FORWARD = "2026-12-27"
LOW = 101 / 1000
ANY_LOW = 1 - (1 - LOW) ** 5
NAMES = ["Scale", "Two draws", "Lag", "Digits"]

# Coefficients frozen by the pre-2020 search in review/Daily-3/analyze.py.
# Each row gives (a,b) for aX+b, (c,d,e) for cX+dY+e, (k,f) for lag(k)+f,
# then signed digit positions and three digit-wise offsets.
RULES = {
    "Combined": ((371, 958), (-6, 4, 564), (176, 801), (2, -1, 3), (7, 9, 8)),
    "Midday": ((813, 638), (9, -2, 721), (308, 11), (1, -2, -3), (5, 4, 0)),
    "Evening": ((103, 597), (-3, -2, 904), (303, 804), (-1, 2, -3), (1, 6, 0)),
}


def predictions(x, targets, history):
    """Rows are target indices, including len(x) for the unobserved next draw."""
    (a, b), (c, d, e), (k, f), order, shifts = RULES[history]
    if np.any(targets < k) or np.any(targets > len(x)):
        raise ValueError("Missing inputs for a forecast")
    prev = x[targets - 1]
    digits = [prev // 100, prev // 10 % 10, prev % 10]
    parts = []
    labels = []
    for pos, shift in zip(order, shifts):
        j = abs(pos) - 1
        parts.append((np.sign(pos) * digits[j] + shift) % 10)
        labels.append(("-" if pos < 0 else "") + "ABC"[j] + f"+{shift}")
    pred = np.column_stack([a*prev + b, c*prev + d*x[targets - 2] + e,
                            x[targets - k] + f, 100*parts[0] + 10*parts[1] + parts[2]]) % 1000
    formulas = [f"({a}X + {b}) mod 1000", f"({c}X {d:+d}Y + {e}) mod 1000",
                f"(lag({k}) + {f}) mod 1000", "(" + ", ".join(labels) + ") mod 10 each"]
    return pred, formulas


def forecast(s, history):
    """Calibrate four distributions of modular errors and replay them one draw at a time."""
    x = s.n.to_numpy(dtype=np.int64)
    start = max(RULES[history][2][0], int((s.date < START).sum()))
    targets = np.arange(start, len(x) + 1)
    if not targets.size:
        raise ValueError("Not enough draws for the lag equation")
    preds, formulas = predictions(x, targets, history)
    errors = (x[start:, None] - preds[:-1]) % 1000
    m = len(errors)
    # For each past target, look up only strictly earlier occurrences of its error.
    # The add-one prior spans 1,000 outcomes, and the four rules have equal weight.
    ids = np.arange(4)
    counts = np.ones((4, 1000), dtype=np.int64)
    actual = np.empty(m)
    for i, err in enumerate(errors):
        actual[i] = counts[ids, err].sum() / (4 * (1000 + i))
        counts[ids, err] += 1
    next_pred = preds[-1]
    numbers = np.arange(1000)
    chances = counts[ids[:, None], (numbers - next_pred[:, None]) % 1000].mean(axis=0) / (m + 1000)
    labels = [[] for _ in numbers]
    for name, value in zip(NAMES, next_pred):
        labels[value].append(name)
    table = pd.DataFrame({
        "History": history,
        "Number": [f"{v:03d}" for v in numbers],
        "Fair probability": 1 / 1000,
        "Equation estimate": chances,
        "Equations": [", ".join(matches) for matches in labels],
        "Times drawn": np.bincount(x, minlength=1000),
    })
    rules = pd.DataFrame({"Rule": NAMES, "Formula": formulas, "Next output": [f"{n:03d}" for n in next_pred],
                          "Exact hits": (errors == 0).sum(axis=0), "Expected hits": round(m / 1000, 3)})
    return table, rules, actual


def five_draws(s):
    """Only fully observed windows count for any, all and offset-specific rates."""
    x = s.n.to_numpy()
    starts = np.flatnonzero(x >= 900)
    events = s.iloc[starts][["date", "session", "num"]].reset_index(drop=True)
    events.columns = ["Date", "Session", "High"]
    padded = np.r_[s.num.to_numpy(dtype=object), [None]*5]
    for k in range(1, 6):
        events[f"+{k}"] = padded[starts + k]
    complete = starts + 5 < len(x)
    low = x <= 100
    hits = np.array([low[i+1:i+6].sum() for i in starts], dtype=int)
    events["Lows seen"] = hits
    events["Status"] = np.select([~complete, hits == 5, hits > 0], ["Pending", "All five", "At least one"], default="None")
    if not complete.any():
        return events, None

    windows = np.lib.stride_tricks.sliding_window_view(low[1:], 5)
    any_low = windows.any(axis=1)
    eligible = ~low[:-5]
    triggered = x[:-5] >= 900
    # Conditional on all low positions and the number of complete highs, under
    # independence the highs form a random subset of eligible non-low positions.
    # This preserves overlapping windows instead of assuming independent trials.
    n = int(triggered.sum())
    yes = int(any_low[triggered].sum())
    null = hypergeom(int(eligible.sum()), int(any_low[eligible].sum()), n)
    interval = null.interval(0.95)
    result = dict(n=n, yes=yes, all_five=int((hits[complete] == 5).sum()),
                  offsets=windows[triggered].sum(axis=0),
                  any_start=any_low.mean(), null_rate=any_low[eligible].mean(),
                  lower=interval[0]/n, upper=interval[1]/n,
                  p=min(1., 2 * min(null.cdf(yes), null.sf(yes-1))))
    return events, result
