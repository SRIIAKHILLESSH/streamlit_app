"""Build historical features. Use only inputs available before a draw."""
from pathlib import Path
import numpy as np
import pandas as pd
from automl.calendar_checks import holiday_flags

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/daily3.csv"
COLUMNS = "X Y Z L7 L14 D M W T S R H G".split()


def history(source=SOURCE, year=2025):
    rows = []
    with Path(source).open(encoding="utf-8-sig") as f:
        if f.readline().strip() != "date,midday,evening":
            raise ValueError("Daily 3 column order changed")
        for line in f:
            day = line[:10]
            if day > f"{year}-12-31":
                break
            if day < "2010-01-01":
                continue
            day, md, ev = line.strip().split(",")
            for session, value in enumerate((md,ev)):
                if not value:
                    continue
                if not value.isascii() or len(value)!=3 or not value.isdigit():
                    raise ValueError(f"Invalid number on {day}")
                rows.append((day, session, int(value)))
    keys = [(d,s) for d,s,_ in rows]
    if not rows or keys != sorted(set(keys)):
        raise ValueError("Missing, duplicate or unsorted draws")
    return pd.DataFrame(rows,columns=["date","S","actual"])


def features(rows):
    days = pd.DatetimeIndex(rows.date)
    x = rows.actual.to_numpy()
    frame = rows.copy()
    for key,lag in zip(["X","Y","Z","L7","L14"],[1,2,3,7,14]):
        frame[key] = np.roll(x,lag)
    frame["D"],frame["M"],frame["W"],frame["T"] = days.day,days.month,days.weekday+1,days.year-2010
    # R identifies the proposed reset, G counts consecutive prior strict rises.
    frame["R"] = (frame.X >= 900).astype(int)
    frame["H"] = holiday_flags(days).astype(int)
    g = np.zeros(len(rows),dtype=int)
    for i in range(2,len(rows)):
        if x[i-1] > x[i-2]:
            g[i] = g[i-1]+1
    frame["G"] = g
    # A completed rise is recognizable at the high, before the next result.
    peaked = np.zeros(len(rows), dtype=int)
    active = False
    for i in range(1, len(rows)):
        v = x[i-1]
        if v >= 900:
            peaked[i] = int(active)
            active = False
        elif v > 100 and i > 1:
            active = v > x[i-2] and (x[i-2] <= 100 or active)
        else:
            active = False
    frame["B"] = peaked
    frame["P"] = (frame.X <= 100).astype(int)
    frame["F"] = frame.R.rolling(5).max()
    return frame.iloc[14:].reset_index(drop=True)


def export_fit(dest):
    df = features(history(year=2021))
    df[COLUMNS+["actual"]].to_csv(dest,index=False,lineterminator="\n")
