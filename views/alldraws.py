"""Every Daily 3 and Daily 4 draw, midday and evening, in one table from the first draw to the latest."""
import datetime as dt

import pandas as pd
import streamlit as st

from lib import data

COLS = ["Daily 3 Midday", "Daily 3 Evening", "Daily 4 Midday", "Daily 4 Evening"]


@st.cache_data(ttl=3600, show_spinner=False)
def build(latest3: str, latest4: str) -> tuple[pd.DataFrame, list]:
    """One row per date: both games, both sessions. Live-feed results are already merged in by data.load."""
    d3, i3 = data.load("Daily 3")
    d4, i4 = data.load("Daily 4")
    a = d3.rename(columns={"midday": COLS[0], "evening": COLS[1]})
    b = d4.rename(columns={"midday": COLS[2], "evening": COLS[3]})
    df = a.merge(b, on="date", how="outer").sort_values("date", ignore_index=True)
    df.insert(1, "Day", [f"{dt.date.fromisoformat(d):%a}" for d in df["date"]])
    df = df.rename(columns={"date": "Date"})
    new = sorted(set(i3["added"]) | set(i4["added"]))
    return df, new


def render():
    st.title("All Draws")
    st.caption("Every Michigan Daily 3 and Daily 4 result, midday and evening, from the first recorded draw to the "
               "latest. New results from lotteryusa.com are added automatically. A blank cell means no draw that session.")

    _, i3 = data.load("Daily 3")
    _, i4 = data.load("Daily 4")
    for g, info in (("Daily 3", i3), ("Daily 4", i4)):
        if info["error"]:
            st.warning(f"{g}: couldn't fetch the latest results ({info['error']}). Showing saved history.")
    df, new = build(i3["latest"], i4["latest"])

    m = st.columns(5)
    m[0].metric("Dates", f"{len(df):,}")
    for c, col in zip(m[1:], COLS):
        c.metric(col, f"{df[col].notna().sum():,}")
    st.caption(f"{df.Date.iloc[0]} → {df.Date.iloc[-1]}" +
               (f" · {len(new)} date(s) added from the live feed: {', '.join(new[-5:])}" if new else ""))

    c1, c2, c3 = st.columns([2, 2, 3])
    with c1:
        games = st.multiselect("Columns", COLS, default=COLS)
    with c2:
        order = st.segmented_control("Order", ["Newest first", "Oldest first"], default="Newest first")
    with c3:
        first = dt.date.fromisoformat(df.Date.iloc[0])
        last = dt.date.fromisoformat(df.Date.iloc[-1])
        rng = st.date_input("Date range", value=(first, last), min_value=first, max_value=last)
    find = st.text_input("Find a number (e.g. 123 or 0456)", placeholder="Leave blank to show every draw").strip()

    view = df[["Date", "Day"] + (games or COLS)]
    if isinstance(rng, (tuple, list)) and len(rng) == 2:
        view = view[(view.Date >= rng[0].isoformat()) & (view.Date <= rng[1].isoformat())]
    view = view.dropna(subset=games or COLS, how="all")
    if find:
        if not find.isdigit():
            st.error("Type digits only.")
            return
        hits = pd.Series(False, index=view.index)
        for col in games or COLS:
            width = 3 if col.startswith("Daily 3") else 4
            if len(find) <= width:
                hits |= view[col] == find.zfill(width)
        view = view[hits]
        st.caption(f"{len(view):,} date(s) where **{find}** was drawn in the selected columns.")
    if order != "Oldest first":
        view = view.iloc[::-1]

    def mark(row):
        return ["background-color: rgba(46,157,91,0.15)" if row.Date in new else ""] * len(row)

    shown = view.fillna("")
    if len(shown) <= 3000 and new:
        shown = shown.style.apply(mark, axis=1)
    st.dataframe(shown, width="stretch", height=620, hide_index=True)
    st.caption(f"{len(view):,} rows shown." + (" Green rows came from the live feed." if new else ""))
    st.download_button("Download this table (CSV)", view.to_csv(index=False), file_name="michigan_daily3_daily4_all_draws.csv",
                       mime="text/csv")
