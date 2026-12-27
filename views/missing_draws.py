"""Interactive replay of the Daily 3 missing-draw experiment."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import binom

from lib import data, missing_draws, ui

PAST, BOTH, FAIR = "#62a4ff", "#f2ad69", "#97a6b5"
STYLES = """
<style>
.gap-board {border:1px solid #80889055;border-radius:16px;overflow:hidden;margin:2px 0 12px;
 background:linear-gradient(115deg,#4185e510,transparent 50%,#f2ad690b)}
.gap-board .stamp {text-align:center;font-size:14px;padding:13px 4px 0;font-weight:600}
.gap-board .slots {display:grid;grid-template-columns:1fr auto 1fr auto 1fr;align-items:center;
 max-width:750px;margin:auto;column-gap:6px;padding:12px 5px 18px;text-align:center}
.gap-board .slot {font:700 clamp(22px,4vw,42px) monospace;letter-spacing:.06em}
.gap-board .arrow {color:#8191a5;font-size:20px}
.gap-board small {font:500 13px sans-serif;letter-spacing:0;opacity:.8;display:block;margin:6px 0}
.gap-board .target {padding:7px 0;background:#44baa214;border:1px dashed #44baa2;border-radius:12px;color:#35bba3}
.gap-board .open {border-style:solid}
.gap-board .picks {display:grid;grid-template-columns:1fr 1fr;border-top:1px solid #80889055}
.gap-board .picks>div {text-align:center;padding:12px 4px}
.gap-board .picks>div+div {border-left:1px solid #80889055}
.gap-board .picks b {font:700 25px monospace;letter-spacing:1px;margin-left:8px}
.gap-board .picks span {font-weight:600;font-size:15px;vertical-align:3px}
@media(max-width:600px){.gap-board .picks b{display:block;margin:4px 0}.gap-board .picks span{font-size:13px}}
</style>
"""


@st.cache_data(ttl=3600, show_spinner="Replaying the ten-year training windows…")
def load(saved):
    return missing_draws.replay(data.stream(saved))


def reset():
    st.session_state.gap_index = 1
    st.session_state.gap_open = False


def step(delta):
    st.session_state.gap_index += delta
    st.session_state.gap_open = False


def toggle():
    st.session_state.gap_open = not st.session_state.gap_open


def board(r, opened):
    def pick(name, label, color):
        rank = r[name+"_rank"]
        if not opened:
            text = "Rank hidden"
        elif rank == 1:
            text = "Exact match"
        else:
            text = f"Actual rank {rank:,} / 1,000"
        return (f'<div><span>{label}</span><b style="color:{color}">{r[name+"_pick"]}</b>'
                f'<small>{text}</small></div>')

    answer = r.actual if opened else "???"
    state = "open" if opened else ""
    st.markdown(STYLES + f"""
<div class="gap-board">
<div class="stamp">{r.date} &nbsp; · &nbsp; {r.session} &nbsp; · &nbsp; Year {r.year} &nbsp; · &nbsp; Pass {r['mask']}</div>
<div class="slots">
<div class="slot"><small>Previous</small>{r.previous}</div><div class="arrow">→</div>
<div class="slot target {state}"><small>{'Actual result' if opened else 'Hidden draw'}</small>{answer}</div>
<div class="arrow">→</div><div class="slot"><small>Following</small>{r.following}</div>
</div><div class="picks">
{pick("past", "Past only", PAST)}{pick("both", "Both neighbors", BOTH)}
</div></div>""", unsafe_allow_html=True)


@st.fragment
def explorer(rows, years):
    modes = ["First pass · Year 11", "Choose a test year", "All test years", "Past-only matches", "Two-neighbor matches"]
    a, b, c = st.columns([2, 1.6, 1])
    mode = a.selectbox("Explore", modes, key="gap_mode", on_change=reset)
    if mode == modes[1]:
        year = b.selectbox("Test year", years.index.tolist(), key="gap_year", on_change=reset,
                           format_func=lambda i: f"{i} · {years.loc[i,'test_from'][:4]}–{years.loc[i,'test_to'][:4]}")
        shown = rows[rows.year == year]
    else:
        shown = rows
        if mode == modes[0]:
            shown = rows[(rows.year == 11) & (rows["mask"] == 1)]
        elif mode == modes[3]:
            shown = rows[rows.past_rank == 1]
        elif mode == modes[4]:
            shown = rows[rows.both_rank == 1]
        session = b.selectbox("Session", ["All"] + list(shown.session.unique()), key=f"gap_session_{mode}", on_change=reset)
        if session != "All":
            shown = shown[shown.session == session]
    n = len(shown)
    if n == 0:
        st.info("No results for this selection.")
        return
    index = c.number_input(f"Case of {n:,}", min_value=1, max_value=n, step=1, key="gap_index",
                           on_change=lambda: st.session_state.update(gap_open=False))
    opened = st.session_state.setdefault("gap_open", False)
    r = shown.iloc[index-1]
    board(r, opened)
    prev, reveal, nxt = st.columns(3)
    prev.button("← Previous", on_click=step, args=(-1,), disabled=index == 1, width="stretch")
    reveal.button("Hide result" if opened else "Reveal result", on_click=toggle, type="primary", width="stretch")
    nxt.button("Next →", on_click=step, args=(1,), disabled=index == n, width="stretch")
    y = years.loc[r.year]
    st.caption(f"Trained on {y.train_n:,} draws from {y.train_from} to {y.train_to}. "
               "The past-only model uses the previous result. The other model also sees the following result.")
    if r.no_history:
        st.info("This training window had no midday history. Every number tied, so both models displayed 000 by numerical order.")
    if mode in modes[3:]:
        st.caption("These examples were selected for exact matches. The charts below use every test case.")


def comparison(rows, years):
    st.subheader("How did the models compare with chance?")
    st.caption("Across all test years, regardless of the example selected above. A top 10 hit means the real number ranked first through tenth.")
    metric = st.radio("Count a hit in", ["Exact match", "Top 10", "Top 100"], horizontal=True, label_visibility="collapsed")
    k = {"Exact match": 1, "Top 10": 10, "Top 100": 100}[metric]
    n = len(rows)
    expected = n*k/1000
    past = years[f"past_top{k}"]
    both = years[f"both_top{k}"]
    cols = st.columns(3)
    for col, name, val in zip(cols, ["Past only", "Both neighbors", "Expected by chance"],
                              [f"{past.sum():,}", f"{both.sum():,}", f"{expected:,.2f}"]):
        col.metric(name, val)
    trend = st.segmented_control("Chart", ["Running total", "Each year"], default="Running total", label_visibility="collapsed")
    cumulative = trend != "Each year"
    fig = go.Figure()
    for name, color, counts in (("Past only", PAST, past), ("Both neighbors", BOTH, both),
                                ("Chance", FAIR, years.n*k/1000)):
        y = counts.cumsum() if cumulative else counts
        trace = dict(name=name, x=years.test_to.str[:4], y=y, customdata=years.test_from,
                     hovertemplate="%{y:,.2f}" if name == "Chance" else "%{y:,d}")
        if cumulative or name == "Chance":
            fig.add_scatter(**trace, mode="lines+markers", marker_size=5,
                            line=dict(color=color, width=2.6, dash="dash" if name == "Chance" else "solid"))
        else:
            fig.add_bar(**trace, marker_color=color)
    fig.update_layout(hovermode="x unified", barmode="group")
    fig.update_xaxes(title="Test year ending in August", type="category", dtick=4)
    fig.update_yaxes(rangemode="tozero", title="Hits")
    ui.show(ui.style(fig, 320))
    low, high = binom.interval(.95, n, k/1000)
    st.caption(f"Chance predicts {expected:,.2f} hits. The central 95% range for the past-only test is "
               f"{low:,.0f}–{high:,.0f}. Adjacent two-neighbor guesses can depend on each other, so that range applies only to past-only forecasts.")
    losses = [-np.log(rows[f"{m}_p"]).mean() for m in ("past", "both")]
    st.write(f"**Overall probability accuracy** · Log loss was **{losses[0]:.4f}** for past only, "
             f"**{losses[1]:.4f}** for both neighbors and **{np.log(1000):.4f}** for equal odds. Lower is better.")
    if min(losses) > np.log(1000):
        st.info("Equal odds gave better overall probabilities than either model. Each exact number has a 1 in 1,000 chance on a fair draw.")


def render():
    st.title("Daily 3 · Missing Draws")
    rows, years = load(data._read_csv("Daily 3"))
    st.caption(f"Ten years of training at a time · {len(years)} complete test years · {len(rows):,} hidden draws through "
               f"{years.test_to.iloc[-1]} · Saved results only")
    st.write("Can a model fill in the missing number? Compare the guesses, then reveal the recorded result.")
    explorer(rows, years)
    st.divider()
    comparison(rows, years)
    with st.expander("Training windows, method and downloads"):
        st.write("Each September, fit two models using only the preceding ten years. Hide roughly one result in five "
                 "in the next year. Five passes cover each interior draw exactly once. The endpoints stay visible and "
                 "no two gaps touch in the same pass. The first pass hides 63 of the 313 results in year 11.")
        st.write("The models learn digit frequencies and neighboring digit relationships separately for each position "
                 "and target session. They add one count per category, multiply position probabilities and rank 000–999. "
                 "Ties go to the smaller number. The second model reconstructs gaps using a future result, so it cannot "
                 "predict a live draw. The most recent partial year is excluded.")
        st.caption("In the CSV, past_p and both_p are the probabilities assigned to the actual result. Import number columns as text to preserve zeros.")
        st.dataframe(years.reset_index(), hide_index=True, width="stretch")
        a, b = st.columns(2)
        a.download_button("Download predictions", rows.to_csv(index=False), "missing-draws.csv", "text/csv")
        b.download_button("Download yearly results", years.to_csv(), "missing-years.csv", "text/csv")
