"""Daily, time-ordered equation discovery. The search never sees a 2024+ result."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from automl import rise_cycle
from automl.calendar_formulas import WEEK, calendar_report
from automl.equation_data import COLUMNS, ROOT, history, features
from automl.equation_math import calculate, fit, inputs, metrics, passed, predict
from automl.formula_search import search, SEEDS

DIR = ROOT / "artifacts/automl5"
VERSION = "1.0"


def write_json(path, obj):
    text = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    path.with_suffix(".tmp").write_text(text+"\n", encoding="utf-8")
    path.with_suffix(".tmp").replace(path)


def schedule(log, today):
    """Increase exploration after losses, using only development scores."""
    streak = 0
    for previous in reversed(log):
        day = dt.date.fromisoformat(previous["date"])
        if today-day != dt.timedelta(days=streak+1) or passed(previous["select"]):
            break
        streak += 1
    review = streak > 0 and streak % 7 == 0
    return streak, review, .8 if review else .30+.05*(streak % 7)


def verify_fit(frame, pysr):
    # Check both historical Windows files and the canonical LF export.
    train = frame.loc[frame.date < "2022-01-01", COLUMNS+["actual"]]
    hashes = {hashlib.sha256(train.to_csv(index=False, lineterminator=end).encode()).hexdigest()
              for end in ("\n", "\r\n")}
    if len(train) != pysr["training_rows"] or pysr["training_sha256"] not in hashes:
        raise ValueError("Regenerate the PySR seeds from the 2010-2021 fit data")


def apply_model(frame, item, cutoff, week=WEEK):
    cols = inputs(frame, week)
    raw, _ = calculate(item["expr"], cols, replay=True)
    base = np.rint(raw).astype(np.int64) % 1000
    if cutoff is None:
        offsets = item["offsets"]
    else:
        y = frame.actual.to_numpy(dtype=int)[:cutoff]
        offsets = fit(base, cols, y, item["kind"])
    return predict(base, cols, item["kind"], offsets), offsets


def replay(frame, leader):
    n = int((frame.date < "2024-01-01").sum())
    held = frame.iloc[n:].reset_index(drop=True)
    y = held.actual.to_numpy(dtype=int)
    outputs = {}
    # These fixed comparisons never become parents through their replay results.
    for name, item in [("Selected formula", leader)] + [
        (k, dict(expr=e, kind="none")) for k, e in SEEDS.items()
    ]:
        prediction, offsets = apply_model(frame, item, n)
        p = prediction[n:]
        outputs[name] = dict(expr=item["expr"], kind=item["kind"], offsets=offsets,
                             **metrics(y, p))
        if name == "Selected formula":
            chosen = p
    by_year = {}
    for year in ["2024", "2025"]:
        mask = held.date.str.startswith(year).to_numpy()
        by_year[year] = metrics(y[mask], chosen[mask])
    trace = held[["date", "S", "X", "B", "R", "actual"]].copy()
    trace["forecast"] = chosen
    report = outputs["Selected formula"]
    report["p"] = float(binomtest(report["hits"], report["n"], .001, alternative="greater").pvalue)
    return outputs, by_year, trace, calendar_report(held, chosen)


def cycles(rows):
    x = rows.actual.to_numpy()
    study = rise_cycle.analyze(x)
    for ex in study["examples"]:
        start, end = ex["start"], ex["end"]
        ex.update(first=rows.date.iloc[start], last=rows.date.iloc[end],
                  session=int(rows.S.iloc[start]), numbers=x[start:end+1].tolist())
    windows = np.lib.stride_tricks.sliding_window_view(x, 6)
    after = windows[windows[:,0] >= 900, 1:]
    study["five_low"] = int((after <= 100).all(axis=1).sum())
    study["five_n"] = len(after)
    return study


def heldout(destination, qualify, frozen):
    """Only the first qualifying model can ever see 2026. No feedback path."""
    lock = destination / "frozen.json"
    if qualify and not lock.exists():
        write_json(lock, frozen)
    if not lock.exists():
        return {"state": "locked"}
    fixed = json.loads(lock.read_text())
    frame = features(history(year=2026))
    test = frame.date.str.startswith("2026").to_numpy()
    result = {"state": "pending", "frozen_date": fixed["date"]}
    if test.any():
        pred, _ = apply_model(frame, fixed, None, fixed["week"])
        stats = metrics(frame.actual.to_numpy()[test], pred[test])
        complete = stats["n"] == 730
        state = ("accepted" if passed(stats) else "failed") if complete else "partial"
        result.update(state=state, stats=stats, through=frame.date.iloc[-1])
    return result


def run(dest, seed_path, use_llm, now, generations=8, batch=64):
    dest.mkdir(exist_ok=True, parents=True)
    log_path = dest / "history.jsonl"
    log = [json.loads(s) for s in log_path.read_text().splitlines()] if log_path.exists() else []
    day = now.date()
    key = day.isoformat()
    if log and key <= log[-1]["date"]:
        print("Already recorded for", key)
        return
    streak, review, rate = schedule(log, day)
    seed = int(day.strftime("%Y%m%d"))
    previous = dest / "latest.json"
    carry = json.loads(previous.read_text())["parents"] if previous.exists() else []
    pysr = json.loads(seed_path.read_text(encoding="utf-8-sig"))
    if not pysr["equations"]:
        raise ValueError("No Julia seeds")
    propose = None
    if use_llm:
        from automl.formula_llm import propose
    discovery = features(history(year=2023))
    verify_fit(discovery, pysr)
    ranked, progress, ai, rejected = search(
        discovery, seed, pysr["equations"], carry, rate,
        generations*(2 if review else 1), batch, propose)
    leader = ranked[0]
    # Freeze the structure before reading the replay years.
    rows = history(year=2025)
    frame = features(rows)
    comparisons, years, trace, calendar = replay(frame, leader)
    checkpoint = comparisons["Selected formula"]
    _, final_offsets = apply_model(frame, leader, len(frame))
    qualified = passed(leader["select"]) and all(passed(m) for m in years.values())
    frozen = dict(date=key, version=VERSION, expr=leader["expr"], kind=leader["kind"],
                  offsets=final_offsets, week=WEEK, train="2010-2025")
    test = heldout(dest, qualified, frozen)
    report = dict(date=key, timestamp=now.isoformat(), day=day.strftime("%A"),
                  month=day.month, year=day.year, version=VERSION, seed=seed,
                  fit="2010-2021", selection="2022-2023", replay="2024-2025",
                  refit="2010-2025", test_year=2026, n=len(rows), warmup=14,
                  missing=(dt.date(2026,1,1)-dt.date(2010,1,1)).days*2-len(rows),
                  review=review, prior_failures=streak, mutation=rate, count=len(ranked),
                  invalid=rejected, generations=len(progress)-1, expr=leader["expr"],
                  kind=leader["kind"], offsets=final_offsets, select=leader["select"],
                  replay_metrics=checkpoint, years=years, qualified=qualified, test=test,
                  model_proposals=len(ai), pysr_count=sum(r["origin"]=="PySR" for r in ranked))
    details = dict(**report, week=WEEK, comparisons=comparisons, progress=progress,
                   cycle=cycles(rows), calendar=calendar, leader=leader, proposals=ai,
                   pysr={k:pysr[k] for k in ("pysr_version","julia_version","seed")},
                   parents=[dict(expr=r["expr"], kind=r["kind"]) for r in ranked[:12]])
    write_json(dest/"latest.json", details)
    write_json(dest/"candidates.json", ranked)
    trace.to_csv(dest/"replay.csv", index=False)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(report, allow_nan=False, separators=(",", ":"))+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DIR)
    parser.add_argument("--seed-file", type=Path, default=DIR/"pysr.json")
    parser.add_argument("--llm", action="store_true")
    args = parser.parse_args()
    run(args.output, args.seed_file, args.llm, dt.datetime.now(dt.timezone.utc))
