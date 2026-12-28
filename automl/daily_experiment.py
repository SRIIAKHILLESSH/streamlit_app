"""Live, explainable Daily 3 rankings. No Streamlit or neural-network runtime required."""
import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from automl import common as c
from automl.calendar_checks import calendar_report, holiday_flags

OUT = c.ARTIFACTS / "daily_experiment"
VERSION = "pairs-links-1"
MIN_DRAWS = 730
GOAL = 0.80
DIGITS = np.arange(1000)[:, None] // [100, 10, 1] % 10
PAIRS = [(0, 1), (0, 2), (1, 2)]
PRIMARY = "nightly"
UTC = dt.timezone.utc


def targets(source_day, source_session):
    tomorrow = (dt.date.fromisoformat(source_day) + dt.timedelta(days=1)).isoformat()
    if source_session == "midday":
        return [(source_day, "evening", "update"), (tomorrow, "midday", "preview"),
                (tomorrow, "evening", "preview")]
    return [(tomorrow, "midday", PRIMARY), (tomorrow, "evening", PRIMARY)]


def fit(s, day, session, stage):
    """All available draws. Exact prior date/session joins avoid assuming two draws on old dates."""
    last = s.iloc[-1]
    target = s[s.draw_type == session]
    source = s[s.draw_type == last.draw_type]
    days = (pd.Timestamp(day) - pd.Timestamp(last.date)).days
    assert days in (0, 1) and (days or (last.draw_type == "midday" and session == "evening"))
    prior = pd.Series(source.n.to_numpy(), index=pd.to_datetime(source.date))
    lag = prior.reindex(pd.to_datetime(target.date) - pd.Timedelta(days=days))
    matched = lag.notna().to_numpy()
    values = target.n.to_numpy()
    past = DIGITS[lag.to_numpy()[matched].astype(int)]
    pairs, links = [], []
    for a, b in PAIRS:
        key = 10*DIGITS[values,a]+DIGITS[values,b]
        pairs.append(np.bincount(key,minlength=100).tolist())
    for j, digit in enumerate(DIGITS[int(last.n)]):
        x = values[matched][past[:,j] == digit]
        links.append(np.bincount(DIGITS[x,j],minlength=10).tolist())
    record = dict(version=VERSION, date=day, session=session, stage=stage,
                  cutoff=last.date, source=last.draw_type, previous=last.number,
                  trained=len(s), pairs=pairs, links=links,
                  holiday=bool(holiday_flags([day])[0]))
    scores, _ = explain(record)
    ranking = np.argsort(-scores,kind="stable")
    record["picks"] = [f"{n:03d}" for n in ranking[:100]]
    return record


def explain(record):
    """Six equally weighted log frequency ratios. Prior equivalent to 100 fair observations."""
    parts = []
    for (j,k), counts in zip(PAIRS, record["pairs"]):
        parts.append(np.log((np.array(counts)[10*DIGITS[:,j]+DIGITS[:,k]]+1) / ((sum(counts)+100)/100)))
    for j, counts in enumerate(record["links"]):
        parts.append(np.log((np.array(counts)[DIGITS[:,j]]+10) / ((sum(counts)+100)/10)))
    terms = np.array(parts).T
    return terms.mean(axis=1), terms


def load_archive(out=OUT):
    path = out/"forecasts.jsonl"
    if not path.exists():
        return []
    seen, rows = set(), []
    for line in path.read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = r["date"], r["session"], r["stage"]
        if key in seen or dt.datetime.fromisoformat(r["created"]) >= c.draw_time_utc(*key[:2]):
            raise ValueError(f"Duplicate or late forecast {key}")
        if len(set(r["picks"])) != 100 or len(r["picks"]) != 100:
            raise ValueError("Invalid pool")
        seen.add(key)
        rows.append(r)
    return rows


def read_scores(out=OUT):
    if not (out/"scores.csv").exists():
        return []
    with (out/"scores.csv").open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def achieved(scores):
    primary = [r for r in scores if r["stage"] == PRIMARY]
    return len(primary) >= MIN_DRAWS and sum(int(r["hit"]) for r in primary) >= GOAL*len(primary)


def update(s, out=OUT, clock=lambda: dt.datetime.now(UTC)):
    if s.empty or s.duplicated(["date","draw_type"]).any() or not s.number.str.fullmatch("[0-9]{3}").all():
        raise ValueError("Invalid or duplicate draw")
    last = s.iloc[-1]
    now = clock()
    if not s.draw_type.isin(c.SESSIONS).all() or not (s.n == s.number.astype(int)).all():
        raise ValueError("Invalid session or number")
    slots = pd.to_datetime(s.date) + pd.to_timedelta(s.draw_type.map(c.SESSIONS),unit="h")
    if not slots.is_monotonic_increasing:
        raise ValueError("Unsorted draws")
    if c.draw_time_utc(last.date,last.draw_type) >= now:
        raise ValueError("Unposted future draw in training set")
    out.mkdir(exist_ok=True,parents=True)
    archive = load_archive(out)
    scores = read_scores(out)
    keyed = {(r['date'],r['session'],r['stage']):r for r in scores}
    known = {(r.date,r.draw_type):r.number for r in s.itertuples(index=False)}
    for r in archive:
        key = r["date"],r["session"],r["stage"]
        truth = known.get(key[:2])
        if not truth:
            continue
        if key in keyed:
            if keyed[key]["actual"] != truth:
                raise ValueError(f"Result changed for {key}. Review before scoring again.")
            continue
        rank = r["picks"].index(truth)+1 if truth in r["picks"] else ""
        outcome = dict(date=key[0],session=key[1],stage=key[2],created=r["created"],actual=truth,
                       hit=int(bool(rank)),rank=rank,scored=now.isoformat())
        with (out/"scores.csv").open("a",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=outcome.keys())
            if not f.tell():
                writer.writeheader()
            writer.writerow(outcome)
        scores.append(outcome)
        print("Scored",key,truth,rank or "miss")
    if achieved(scores) or (out/"goal.json").exists():
        if not (out/"goal.json").exists():
            (out/"goal.json").write_text(json.dumps(dict(paused=now.isoformat(),threshold=GOAL,
                minimum=MIN_DRAWS)),encoding="utf8")
        print("Goal reached. New training is paused.")
        return []
    existing = {(r["date"],r["session"],r["stage"]) for r in archive}
    created = []
    for day,session,stage in targets(last.date,last.draw_type):
        if (day,session,stage) in existing or (day,session) in known:
            continue
        limit = c.draw_time_utc(day,session) - dt.timedelta(minutes=2)
        if clock() >= limit:
            continue
        r = fit(s,day,session,stage)
        stamp = clock()
        if stamp >= limit:
            continue
        r["created"] = stamp.isoformat()
        with (out/"forecasts.jsonl").open("a",encoding="utf8",newline="") as f:
            f.write(json.dumps(r,separators=(",",":"))+"\n")
        created.append(r)
        print("Saved",day,session,stage,"after",last.date,last.draw_type,last.number)
    if created:
        report = calendar_report(s)
        report.update(cutoff=last.date,source=last.draw_type,draws=len(s))
        (out/"calendar.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    else:
        print("No new forecast due.")
    return created


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh",action="store_true")
    args = parser.parse_args()
    if args.refresh:
        from automl.daily_feed import refresh
        print("New feed results:", refresh(c.DATA_CSV,dt.datetime.now(UTC)))
    update(c.load_stream())


if __name__ == "__main__":
    main()
