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
VERSION = "pairs-links-2"
LEGACY_VERSION = "pairs-links-1"
POOL_SIZE = 500
LEGACY_SIZE = 100
FORECAST_FILES = {LEGACY_SIZE: "forecasts.jsonl", POOL_SIZE: "forecasts500.jsonl"}
SCORE_FILES = {LEGACY_SIZE: "scores.csv", POOL_SIZE: "scores500.csv"}
GOAL_FILE = "goal-500.json"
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


def position_counts(s, day, session):
    """Match the source date and session exactly, including years with missing sessions."""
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
    links = []
    for j, digit in enumerate(DIGITS[int(last.n)]):
        x = values[matched][past[:,j] == digit]
        links.append(np.bincount(DIGITS[x,j],minlength=10).tolist())
    return links


def fit(s, day, session, stage):
    last = s.iloc[-1]
    links = position_counts(s, day, session)
    values = s.loc[s.draw_type == session, "n"].to_numpy()
    pairs = []
    for a, b in PAIRS:
        key = 10*DIGITS[values,a]+DIGITS[values,b]
        pairs.append(np.bincount(key,minlength=100).tolist())
    record = dict(version=VERSION, pool_size=POOL_SIZE, date=day, session=session, stage=stage,
                  cutoff=last.date, source=last.draw_type, previous=last.number,
                  trained=len(s), pairs=pairs, links=links,
                  holiday=bool(holiday_flags([day])[0]))
    record["picks"] = ranked_picks(record, POOL_SIZE)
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


def ranking(record):
    if record["version"] == LEGACY_VERSION:
        return np.argsort(-explain(record)[0], kind="stable")
    # The six denominators are constant across candidates. Sorting by the
    # product of smoothed counts gives the same order as the mean log ratio,
    # with exact ties even when log() differs slightly between platforms.
    products = np.ones(1000,dtype=object)
    for (j,k),counts in zip(PAIRS,record["pairs"]):
        products *= np.asarray(counts)[10*DIGITS[:,j]+DIGITS[:,k]]+1
    for j,counts in enumerate(record["links"]):
        products *= np.asarray(counts)[DIGITS[:,j]]+10
    return np.argsort(-products,kind="stable")


def ranked_picks(record, size):
    return [f"{n:03d}" for n in ranking(record)[:size]]


def pool_size(record):
    # Legacy forecasts and their original scores had no pool_size column.
    return int(record.get("pool_size", LEGACY_SIZE))


def forecast_key(record):
    return record["date"], record["session"], record["stage"], pool_size(record)


def load_archive(out=OUT):
    return [row for size, name in FORECAST_FILES.items() for row in _load_records(out/name, size)]


def _load_records(path, file_size):
    if not path.exists():
        return []
    seen, rows = set(), []
    for line in path.read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = forecast_key(r)
        if key in seen or dt.datetime.fromisoformat(r["created"]) >= c.draw_time_utc(*key[:2]):
            raise ValueError(f"Duplicate or late forecast {key}")
        size = {LEGACY_VERSION: LEGACY_SIZE, VERSION: POOL_SIZE}.get(r["version"])
        if (size != file_size or key[3] != size or len(r["picks"]) != size or len(set(r["picks"])) != size
                or any(len(x)!=3 or not x.isascii() or not x.isdigit() for x in r["picks"])):
            raise ValueError(f"Invalid pool for {key}")
        seen.add(key)
        rows.append(r)
    return rows


def read_scores(out=OUT):
    scores = []
    for size, name in SCORE_FILES.items():
        if (out/name).exists():
            with (out/name).open(encoding="utf8",newline="") as f:
                scores.extend(dict(row, pool_size=size) for row in csv.DictReader(f))
    return sorted(scores, key=lambda row: row["scored"])


def achieved(scores):
    primary = [r for r in scores if r["stage"] == PRIMARY and pool_size(r) == POOL_SIZE]
    return len(primary) >= MIN_DRAWS and sum(int(r["hit"]) for r in primary) >= GOAL*len(primary)


def validate_stream(s, now):
    if s.empty or s.duplicated(["date","draw_type"]).any() or not s.number.str.fullmatch("[0-9]{3}").all():
        raise ValueError("Invalid or duplicate draw")
    last = s.iloc[-1]
    if not s.draw_type.isin(c.SESSIONS).all() or not (s.n == s.number.astype(int)).all():
        raise ValueError("Invalid session or number")
    slots = pd.to_datetime(s.date) + pd.to_timedelta(s.draw_type.map(c.SESSIONS),unit="h")
    if not slots.is_monotonic_increasing:
        raise ValueError("Unsorted draws")
    if c.draw_time_utc(last.date,last.draw_type) >= now:
        raise ValueError("Unposted future draw in training set")


def update(s, out=OUT, clock=lambda: dt.datetime.now(UTC)):
    now = clock()
    validate_stream(s, now)
    last = s.iloc[-1]
    out.mkdir(exist_ok=True,parents=True)
    archive = load_archive(out)
    scores = read_scores(out)
    keyed = {forecast_key(r):r for r in scores}
    known = {(r.date,r.draw_type):r.number for r in s.itertuples(index=False)}
    for r in archive:
        key = forecast_key(r)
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
        with (out/SCORE_FILES[key[3]]).open("a",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=outcome.keys())
            if not f.tell():
                writer.writeheader()
            writer.writerow(outcome)
        scores.append(dict(outcome,pool_size=key[3]))
        print("Scored",key,truth,rank or "miss")
    if achieved(scores) or (out/GOAL_FILE).exists():
        if not (out/GOAL_FILE).exists():
            (out/GOAL_FILE).write_text(json.dumps(dict(paused=now.isoformat(),threshold=GOAL,pool_size=POOL_SIZE,
                minimum=MIN_DRAWS)),encoding="utf8")
        print("Goal reached. New training is paused.")
        return []
    existing = {forecast_key(r) for r in archive}
    # Only extend still-open lists. Never use a later result to rebuild the
    # original fit, and never backdate the larger pool to the smaller one.
    pending = {forecast_key(r)[:3]: r for r in archive
               if pool_size(r)==LEGACY_SIZE and forecast_key(r) not in keyed
               and (*forecast_key(r)[:3],POOL_SIZE) not in existing
               and now < c.draw_time_utc(r["date"],r["session"])-dt.timedelta(minutes=2)}
    created = []
    requests = dict.fromkeys([*targets(last.date,last.draw_type), *pending])
    for day,session,stage in requests:
        if (day,session,stage,POOL_SIZE) in existing or (day,session) in known:
            continue
        limit = c.draw_time_utc(day,session) - dt.timedelta(minutes=2)
        if clock() >= limit:
            continue
        original = pending.get((day,session,stage))
        if original is None:
            r = fit(s,day,session,stage)
        else:
            r = dict(original, version=VERSION, pool_size=POOL_SIZE, expanded_from=original["created"])
            r["picks"] = ranked_picks(r, POOL_SIZE)
            if r["picks"][:LEGACY_SIZE] != original["picks"]:
                raise ValueError("The saved Top 100 disagrees with its original model")
        stamp = clock()
        if stamp >= limit:
            continue
        r["created"] = stamp.isoformat()
        with (out/FORECAST_FILES[POOL_SIZE]).open("a",encoding="utf8",newline="") as f:
            f.write(json.dumps(r,separators=(",",":"))+"\n")
        created.append(r)
        print("Saved",day,session,stage,"Top",POOL_SIZE,"after",r["cutoff"],r["source"],r["previous"])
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
    from automl import wheel
    stream = c.load_stream()
    update(stream)
    wheel.update(stream)


if __name__ == "__main__":
    main()
