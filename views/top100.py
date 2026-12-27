"""Visual summary of the frozen Top 100 comparison. No training on page load."""
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import data, ui

ROOT = Path(__file__).resolve().parents[1] / "data" / "top100"


@st.cache_data(ttl=3600, show_spinner=False)
def load():
    scores = pd.read_csv(ROOT/"scores.csv")
    schedule = pd.read_csv(ROOT/"schedule_2027.csv", dtype=str).set_index(["date", "session"])
    fixed = pd.read_csv(ROOT/"fixed_2027.csv", dtype=str).number.tolist()
    short = pd.read_csv(ROOT/"next_draw.csv", dtype=str).set_index("rank")
    return scores, schedule, fixed, short


def scorecard(scores):
    st.subheader("Ten years of training, one year of testing")
    st.caption("One hit means the actual three-digit result was in the 100 numbers chosen for that draw. "
               "Each method gets its own 100. Combining all the lists would change the odds.")
    st.write("**80% was not reached.** The best result in September 2025 through August 2026 was 79 of "
             "730 draws. Even choosing the 100 most frequent numbers after seeing this entire year would "
             "have covered only 259 draws (35.48%) with a single fixed list.")
    a, b, c = st.columns(3)
    a.metric("Best observed", "10.82%", help="79 of 730, annual fixed list")
    b.metric("Fair chance", "10.00%", help="73 expected hits")
    c.metric("Target", "80.00%", help="584 hits needed")
    tab = scores.sort_values("hit_rate")
    chart = go.Figure()
    for label, key, color in (("Earlier years", "validation_rate", "#8395b4"), ("Test year", "hit_rate", "#36bfae")):
        chart.add_bar(y=tab.model, x=100*tab[key], orientation="h", name=label, marker_color=color,
                      text=[f"{r:.2%}" for r in tab[key]], textposition="outside", hovertemplate="%{y} · %{x:.2f}%<extra></extra>")
    chart.add_vline(x=10, line_dash="dash", line_color="#f3b459")
    chart.update_xaxes(range=[0, 14], ticksuffix="%")
    chart.update_layout(barmode="group")
    ui.show(ui.style(chart, 435))
    st.caption("The dashed line marks 10%. The chart zooms in on 0–14%. For a prespecified method, chance "
               "alone gives a central 95% range of 58–89 hits. The highest count was inside that range.")
    detail = scores[["model", "validation_hits", "midday", "evening", "hits", "hit_rate"]].copy()
    detail.columns = ["Model", "Earlier / 3,652", "Midday / 365", "Evening / 365", "Test / 730", "Test rate"]
    detail["Test rate"] = detail["Test rate"].map("{:.2%}".format)
    st.dataframe(detail, width="stretch", hide_index=True)
    with st.expander("How each model was tested"):
        st.write("Earlier results span September 2016 through August 2021. Each September we fitted models to the "
                 "preceding ten years and froze their weights for one test year. We compared these with a separate "
                 "September 2025 through August 2026 replay. These historic years have been examined before.")
        st.write("The annual list uses frequent digit pairs, chosen from 30 settings using the earlier years. "
                 "The calendar model uses only the month, day, weekday and session. Both can issue lists in advance.")
        st.write("The remaining methods use earlier observed results as the year progresses. The ensemble gives 100 "
                 "points for first place down to one for 100th across XGBoost, Random Forest, a neural network, "
                 "regularized logistic regression and digit transitions. It keeps only the 100 highest totals. "
                 "No method demonstrated a reliable advantage over fair odds.")
        st.write("Training stopped after this comparison. Repeatedly changing the models to match this test year "
                 "would make the score unsuitable for measuring future performance.")
    st.download_button("Download test results by draw", (ROOT/"test_hits.csv").read_bytes(), "test_hits.csv", "text/csv")


def list_view(schedule, fixed, short):
    mode = st.radio("Choose a list", ["Fixed for 2027", "2027 by draw", "Dec 27, 2026 · midday"], horizontal=True)
    if mode == "2027 by draw":
        a, b = st.columns(2)
        day = a.date_input("2027 date", value=date(2027,1,1), min_value=date(2027,1,1), max_value=date(2027,12,31))
        session = b.selectbox("Session", ["Midday", "Evening"])
        if day is None:
            st.info("Choose a date in 2027.")
            return
        picks = schedule.loc[(day.isoformat(),session)].tolist()
        st.caption("Calendar model · All 730 lists were produced before 2027. No 2027 results are used as inputs.")
        file = "schedule_2027.csv"
    elif mode == "Fixed for 2027":
        picks = fixed
        st.subheader("One list for all of 2027")
        st.write("These same **100 numbers** stay in place for every midday and evening draw from January 1 through "
                 "December 31, 2027. A hit means the exact result appears anywhere on this list. "
                 "Choose **2027 by draw** to see the separate lists for each date and session.")
        st.info(f"**006 is #{fixed.index('006')+1}** on this list. It came up at midday on December 27, 2026, "
                "before scoring began. That result does not count as a 2027 hit.")
        with st.expander("How did 006 get its rank?"):
            st.write("The model used 7,304 draws from December 27, 2016 through December 26, 2026. "
                     "For each candidate it counts three pairs of digits in their original positions. For 006, "
                     "00 appeared 85 times in the first two positions, 06 appeared 76 times in the outer positions and 06 appeared 81 times in the last two.")
            st.write("It adds one to each count, multiplies the three values and ranks all 1,000 candidates by "
                     "that score. For 006, 86 × 77 × 82 = 543,004, placing it 80th. We kept the first 100. The rank describes past patterns. On a fair draw, each "
                     "number has a 0.10% chance and the full list covers 10% of possible results.")
        file = "fixed_2027.csv"
    else:
        model = st.selectbox("Model", short.columns.tolist())
        picks = short[model].tolist()
        st.write("The midday result was **006** on December 27, 2026. None of the six lists prepared for that draw contained 006.")
        st.caption("The ensemble combines five model rankings. These results are separate from the 2027 tests.")
        file = "next_draw.csv"
    st.caption("Each three-digit number has a 0.10% chance per fair draw. A list of 100 covers 10% of outcomes.")
    query = st.text_input("Find a number", value="006", max_chars=3, key="top100_find").strip()
    if query and query.isascii() and query.isdigit():
        query = query.zfill(3)
        st.write(f"**{query}** is ranked **{picks.index(query)+1}**." if query in picks else f"**{query}** is outside this list.")
    elif query:
        st.error("Enter a number from 000 to 999.")
    html = "".join(f'<div class="{"selected" if val==query else ""}"><small>#{i}</small>{val}</div>' for i,val in enumerate(picks,1))
    st.markdown("""
<style>
.top100-grid {display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:6px;margin:4px 0 16px}
.top100-grid div {padding:7px 0;border-radius:8px;background:#819ab510;border:1px solid #8090a338;
 font:600 18px monospace;text-align:center}
.top100-grid small {display:block;font:11px monospace;opacity:.68;margin-bottom:3px}
.top100-grid .selected {background:#19a89028;border:2px solid #25bb9e;padding:6px 0}
@media(max-width:880px){.top100-grid {grid-template-columns:repeat(5,minmax(0,1fr))}}
</style>""" + f'<div class="top100-grid">{html}</div>', unsafe_allow_html=True)
    st.download_button("Download " + file, (ROOT/file).read_bytes(), file, "text/csv")


def forward(schedule, fixed):
    st.subheader("2027 results as they arrive")
    st.caption("The frozen lists are matched to the saved Daily 3 history by date and session. Missing draws are excluded.")
    d = data._read_csv("Daily 3")
    d = d[d.date.str.startswith("2027-")]
    checks = []
    for r in d.itertuples():
        for session in ("Midday","Evening"):
            result = getattr(r, session.lower())
            if result:
                picks = schedule.loc[(r.date,session)].tolist()
                checks.append({"Date":r.date, "Session":session, "Actual":result,
                               "Calendar hit":result in picks, "Fixed hit":result in fixed})
    if not checks:
        st.info("Waiting for the first recorded 2027 result. No 2027 accuracy is available yet.")
        return
    df = pd.DataFrame(checks)
    a,b,c = st.columns(3)
    a.metric("Draws scored", len(df))
    b.metric("Calendar list", f"{df['Calendar hit'].mean():.2%}")
    c.metric("Fixed list", f"{df['Fixed hit'].mean():.2%}")
    st.dataframe(df.iloc[::-1], width="stretch", hide_index=True)


def render():
    st.title("Daily 3 · Top 100")
    scores, schedule, fixed, short = load()
    a,b,c = st.tabs(["Top 100 lists", "2027 results", "Model comparison"])
    with a:
        list_view(schedule, fixed, short)
    with b:
        forward(schedule, fixed)
    with c:
        scorecard(scores)
