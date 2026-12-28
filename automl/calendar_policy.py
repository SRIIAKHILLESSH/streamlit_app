"""Secondary question: do separate calendar rules beat one fixed equation?

Choose within the same ranked pool using 2022-23 only. No subgroup outcome
from 2024-25 can feed back into parent selection or the 2026 gate.
"""
import json

import numpy as np

from automl.calendar_formulas import _FACTORS
from automl.equation_data import features, history, ROOT
from automl.equation_math import assess, calculate, group_ids, inputs, metrics, replay_formula


def select_rules(discovery, candidates, week):
    if discovery.date.max() >= "2024-01-01":
        raise ValueError("Future results cannot select calendar rules")
    cols = inputs(discovery, week)
    n = int((discovery.date < "2022-01-01").sum())
    y = discovery.actual.to_numpy()
    selected = discovery.iloc[n:]
    # Rows are already in global rank order, so ties favor the stronger overall rule.
    forecasts = np.stack([assess(c["expr"], c["kind"], cols, y[:n])[0][n:] for c in candidates])
    hit = forecasts == y[n:]
    rules = {}
    for factor in ["weekday", "month", "session", "day_of_month", "holiday"]:
        key, _ = _FACTORS[factor]
        group = selected[key].to_numpy()
        rules[factor] = {}
        for value in np.unique(group):
            mask = group == value
            idx = int(hit[:, mask].sum(axis=1).argmax())
            rules[factor][int(value)] = (idx, metrics(y[n:][mask], forecasts[idx][mask]))
    return rules


def compare(candidates, week):
    rules = select_rules(features(history(year=2023)), candidates, week)
    frame = features(history(year=2025))
    n = int((frame.date < "2024-01-01").sum())
    held = frame.iloc[n:]
    cols = inputs(frame, week)
    target = frame.actual.to_numpy()
    results = {}
    for factor, choices in rules.items():
        key, label = _FACTORS[factor]
        group = held[key].to_numpy()
        joint = np.zeros(len(held), dtype=int)
        rows = []
        for value in np.unique(group):
            idx, dev = choices[int(value)]
            item = candidates[idx]
            pred, offsets = replay_formula(item, cols, target[:n])
            pred = pred[n:]
            mask = group == value
            joint[mask] = pred[mask]
            rows.append(dict(label=label(int(value)), rank=idx+1, expr=item["expr"],
                             kind=item["kind"], offsets=offsets, select=dev,
                             replay=metrics(target[n:][mask], pred[mask])))
        results[factor] = dict(rows=rows, replay=metrics(target[n:], joint))
    return results


def build(folder):
    run = json.loads((folder/"latest.json").read_text())
    candidates = json.loads((folder/"candidates.json").read_text())
    results = compare(candidates, run["week"])
    # Preserve the exact pre-draw substitutions with the recorded replay.
    frame = features(history(year=2025))
    held = frame.loc[frame.date >= "2024-01-01"]
    cols = inputs(held, run["week"])
    rule = run["replay_metrics"]
    symbols = {name:cols[name] for name in cols if name in rule["expr"]}
    base, _ = calculate(rule["expr"], cols, replay=True)
    offsets = np.take(rule["offsets"] or [0], group_ids(cols, rule["kind"]))
    forecast = (np.rint(base).astype(int) + offsets) % 1000
    logged = np.loadtxt(folder/"replay.csv", delimiter=",", skiprows=1, usecols=-1, dtype=int)
    if not np.array_equal(forecast, logged):
        raise ValueError("Inputs do not reproduce the archived replay")
    from pandas import DataFrame
    DataFrame(dict(**symbols, raw=base, offset=offsets)).to_csv(folder/"inputs.csv", index=False)
    report = dict(date=run["date"], results=results)
    (folder/"calendar_choices.json").write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    build(ROOT/"artifacts/automl5")
