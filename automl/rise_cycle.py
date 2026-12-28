"""Check for increasing Daily 3 runs, in the order results were recorded.

A rise starts in 000-100, then visits at least one value in 101-899, then
reaches 900-999. Every step must increase strictly, without skipping draws.
The first high ends the rise. A strict cycle also requires the very next
result to be 000-100. The simple tests use all eligible low/high starts.
"""
import numpy as np


_SEED = 20251231
_REPLAYS = 4999
# Conditional on the low, k increasing middle values have C(799,k) paths.
# Summing over k >= 1 gives the chance of reaching a high by this rule.
_RISE = .1 * (1.001**799 - 1)
_TESTS = (
    ("strict", "Strict rise to high, then immediate low", _RISE * .101),
    ("higher", "Next draw higher than the low", .949),
    ("reset", "Low immediately after a high", .101),
    ("reset5", "At least one low in five draws after a high", 1 - .899**5),
    ("rise", "Strict rise to high, regardless of the following draw", _RISE),
)


def _measure(x, examples=None):
    """One independent timeline per row. All windows may overlap within a row."""
    batch, size = x.shape
    low, high = x <= 100, x >= 900
    hits = np.zeros((batch, len(_TESTS)), dtype=np.int64)
    counts = np.zeros_like(hits)
    counts[:, 0] = low[:, :-3].sum(axis=1)
    counts[:, 1] = low[:, :-1].sum(axis=1)
    counts[:, 2] = high[:, :-1].sum(axis=1)
    counts[:, 3] = high[:, :-5].sum(axis=1)
    counts[:, 4] = low[:, :-2].sum(axis=1)
    hits[:, 1] = (low[:, :-1] & (x[:, 1:] > x[:, :-1])).sum(axis=1)
    hits[:, 2] = (high[:, :-1] & low[:, 1:]).sum(axis=1)
    if size > 5:
        within = low[:, 1:-4] | low[:, 2:-3] | low[:, 3:-2] | low[:, 4:-1] | low[:, 5:]
        hits[:, 3] = (high[:, :-5] & within).sum(axis=1)

    # Keep only starts that have reached the middle range. Advance one
    # recorded draw at a time until a high or a non-increasing step.
    rows, pos = np.nonzero(low[:, :-2] & ~low[:, 1:-1] & ~high[:, 1:-1])
    step = 2
    while len(rows):
        following = x[rows, pos+step]
        reached = following >= 900
        hi_rows = rows[reached]
        peaks = pos[reached] + step
        hits[:, 4] += np.bincount(hi_rows, minlength=batch)
        complete = peaks + 1 < size
        complete_rows, peaks_done = hi_rows[complete], peaks[complete]
        reset = low[complete_rows, peaks_done+1]
        hits[:, 0] += np.bincount(complete_rows[reset], minlength=batch)
        if examples is not None:
            for peak in peaks_done[reset]:
                examples.append(dict(start=int(peak-step), peak=int(peak), end=int(peak+1)))

        # Censor longer runs truncated by the end of the series. At the
        # minimum length these starts are already excluded by the slices.
        continuing = ~reached & (following > x[rows, pos+step-1])
        at_end = pos + step == size - 1
        if step > 2:
            missing = at_end & (reached | continuing)
            counts[:, 0] -= np.bincount(rows[missing], minlength=batch)
        counts[:, 4] -= np.bincount(rows[at_end & continuing], minlength=batch)
        keep = continuing & ~at_end
        rows, pos = rows[keep], pos[keep]
        step += 1
    return hits, counts


def analyze(values):
    """Return JSON-ready tests and zero-based inclusive cycle indices.

    The caller supplies one chronological 2010-25 series. Expected rates
    are unconditional fair-draw formulas given the triggering range.
    Intervals are central 95% null ranges for simulated rates, not confidence
    intervals for a fitted effect. A two-sided Monte Carlo test counts both
    tails by distance from the fair rate. Trials with no eligible start
    have undefined rates and are omitted for that test only.
    """
    values = np.asarray(values)
    if values.ndim != 1 or (values.size and (values.dtype.kind not in "iu"
            or values.min() < 0 or values.max() > 999)):
        raise ValueError("Expected one chronological array of integers 0 through 999")
    examples = []
    hits, counts = _measure(values[None, :], examples)
    samples = np.full((_REPLAYS, len(_TESTS)), np.nan)
    rng = np.random.default_rng(_SEED)
    batch_size = max(1, min(512, 2_000_000 // max(1, values.size)))
    for start in range(0, _REPLAYS, batch_size):
        block = samples[start:start+batch_size]
        x = rng.integers(0, 1000, (len(block), len(values)), dtype=np.int16)
        h, n = _measure(x)
        np.divide(h, n, out=block, where=n > 0)

    tests = []
    for i, (key, label, expected) in enumerate(_TESTS):
        total, successes = int(counts[0, i]), int(hits[0, i])
        rate = successes / total if total else None
        sims = samples[:, i]
        sims = sims[np.isfinite(sims)]
        p = lower = upper = None
        if len(sims) and rate is not None:
            lower, upper = map(float, np.quantile(sims, [.025, .975]))
            extreme = np.count_nonzero(abs(sims-expected) >= abs(rate-expected))
            p = (int(extreme) + 1) / (len(sims) + 1)
        tests.append(dict(key=key, label=label, hits=successes, n=total, rate=rate,
                          expected=expected, lower=lower, upper=upper, p=p, p_adjusted=None))

    adjusted = 0.
    valid = sorted((t for t in tests if t["p"] is not None), key=lambda t: t["p"])
    for rank, test in enumerate(valid):
        adjusted = min(1., max(adjusted, (len(tests)-rank) * test["p"]))
        test["p_adjusted"] = adjusted
    # A high at the very end has no observable next result.
    completed_climbs = int(_measure(values[None, :-1])[0][0, 4])
    return dict(n=len(values), completed_climbs=completed_climbs,
                simulations=_REPLAYS, seed=_SEED, correction="Holm",
                tests=tests, examples=sorted(examples, key=lambda example: example["start"]))
