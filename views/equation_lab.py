"""Read-only experiment dashboard. Scheduled work runs outside Streamlit."""
import json
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import ui

ROOT = Path(__file__).resolve().parents[1] / "artifacts/automl5"
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
TEST_LABELS = {"locked": "Locked", "pending": "Awaiting draws", "partial": "In progress",
               "failed": "Failed", "accepted": "Passed"}
FACTORS = {"weekday": "Day of week", "month": "Month", "year": "Year", "session": "Draw time",
           "holiday": "Federal holiday", "day_of_month": "Day of month"}


def score_table(items):
    st.dataframe(pd.DataFrame([{
        "Test": name, "Hits": f'{m["hits"]} / {m["n"]:,}', "Exact": f'{m["exact"]:.3%}',
        "MAE": round(m["mae"], 2), "RMSE": round(m["rmse"], 2),
        "Distance score": f'{m["score"]:.2%}'
    } for name, m in items]), hide_index=True, width="stretch")


def show_formula(run):
    st.subheader("Which formula did the search select?")
    best = run["leader"]
    replay = run["replay_metrics"]
    st.code(f'forecast = (round({best["expr"]}) + offset) % 1000', language="python", wrap_lines=True)
    st.write(f'**{best["origin"]}** · Generation {best["generation"]} · '
             f'Offset by {best["kind"]}' if best["kind"] != "none"
             else f'**{best["origin"]}** · Generation {best["generation"]} · Zero offset')
    if replay["offsets"]:
        st.code(f'Replay offsets = {replay["offsets"]}\nFinal refit offsets = {run["offsets"]}')
    st.caption("Round to the nearest integer, add the fitted offset and keep the last three digits. "
               "Each prediction uses only past draws and the upcoming draw’s calendar information.")
    with st.expander("Inputs, calendar formulas and fitted offsets"):
        st.write("X, Y and Z are the last three results. L7 and L14 look back 7 and 14 draws. "
                 "D is the day of the month, W runs from Monday 1 to Sunday 7, M is the month and T is years since 2010. "
                 "S is 0 for midday and 1 for evening. H marks a US federal holiday or observance.")
        st.write("P marks a previous 000–100. R marks a previous 900–999. F checks the last five draws for a high. "
                 "G counts consecutive rises. B marks a completed climb from a low to a high through the middle range.")
        st.write("C chooses one of the seven formulas below. The search also tries monthly curves, annual trends and holiday shifts.")
        st.dataframe(pd.DataFrame({"Day": DAYS, "C": run["week"]}), hide_index=True, width="stretch")
        st.caption("An offset is the most frequent difference between the result and rounded estimate, modulo 1,000. "
                   "It can be shared or fitted separately by weekday, month or draw time, in calendar order. "
                   "Invalid values in later replays use 500 before applying the offset.")
    st.subheader("Did it work on later draws?")
    st.write(f'One fair pick per draw would average **{replay["n"]/1000:.2f} matches** in '
             f'{replay["n"]:,} draws. This formula matched **{replay["hits"]}**.')
    st.caption(f'Under independent fair draws, the probability of at least this many hits for a '
               f'single fixed rule is {replay["p"]:.2%}. Rechecking many formulas over time can '
               'produce unusually good historical scores by chance.')
    score_table([("2022–23 · used to select", run["select"])] +
                [(k+" · replay", v) for k, v in run["years"].items()] +
                [("2024–25 · combined", replay), ("Always 500 · same draws", run["comparisons"]["Center"])])
    st.caption("MAE is average absolute error. RMSE puts more weight on large errors. "
               "Distance score = 1 − RMSE / 999. A near miss earns zero exact hits. "
               "A constant near the middle can earn a high distance score without predicting the draw.")
    with st.expander("Compare the fixed hypotheses on 2024–2025"):
        score_table(run["comparisons"].items())
        st.code("\n".join(f'{k} = {v["expr"]}' for k,v in run["comparisons"].items()), wrap_lines=True)
    st.markdown("#### Inspect the predictions")
    data = pd.read_csv(ROOT/"replay.csv")
    data["Result"] = (data.actual == data.forecast).map({True:"Hit", False:"Miss"})
    data["Draw"] = data.S.map({0:"Midday", 1:"Evening"})
    options = {"All draws": data, "Hits": data[data.Result == "Hit"], "Misses": data[data.Result == "Miss"],
               "After 900–999": data[data.R == 1], "After a full climb": data[data.B == 1]}
    choice = st.radio("Filter the replay", list(options), horizontal=True, label_visibility="collapsed")
    chosen = options[choice].iloc[::-1].copy()
    for key in ("X", "forecast", "actual"):
        chosen[key] = chosen[key].map(lambda v: f"{v:03d}")
    st.dataframe(chosen[["date","Draw","X","forecast","actual","Result"]].rename(columns={
        "date":"Date", "X":"Previous", "forecast":"Forecast", "actual":"Actual"}),
        hide_index=True, width="stretch", height=310)
    if len(chosen) and (ROOT/"inputs.csv").exists():
        with st.expander("Work through a forecast"):
            choices = {f'{row.date} · {row.Draw} · {row.Result}':i for i,row in chosen.iterrows()}
            item = st.selectbox("Draw from the filtered results", list(choices))
            i = choices[item]
            values = pd.read_csv(ROOT/"inputs.csv").iloc[i]
            expr = re.sub(r"\b[A-Z][A-Z0-9]*\b", lambda m: f'{values[m.group()]:g}', best["expr"])
            st.code(f'{best["expr"]}\n= {expr}\n= {values.raw:.6g}\n'
                    f'(round({values.raw:.8g}) + {int(values.offset)}) % 1000 = {chosen.loc[i,"forecast"]}',
                    wrap_lines=True)
            st.write(f'Actual result **{chosen.loc[i,"actual"]}** · {chosen.loc[i,"Result"]}')
    st.download_button("Download all replay draws", (ROOT/"replay.csv").read_bytes(),
                       "daily3-equation-replay.csv", "text/csv")


def show_cycle(study):
    st.subheader("Does a climb to the 900s reset the sequence?")
    st.write("Start at 000–100. Rise through one or more numbers in 101–899, always increasing. "
             "Reach 900–999, then land in 000–100 on the very next draw. No draws are skipped.")
    t = {item["key"]:item for item in study["tests"]}
    strict = t["strict"]
    st.write(f'**{strict["hits"]} cycles in {strict["n"]:,} eligible starts** · '
             f'{strict["rate"]:.2%} observed · {strict["expected"]:.2%} expected by chance')
    climbs = study["completed_climbs"]
    if climbs:
        st.write(f'Of the **{climbs}** climbs that reached 900–999, **{strict["hits"]}** returned to '
                 f'000–100 on the next draw ({strict["hits"]/climbs:.2%}). '
                 'The chance of landing in 000–100 on any fair draw is 10.10%.')
    if study["examples"]:
        ex = st.selectbox("Explore a recorded cycle", study["examples"], format_func=lambda item:
                          item["first"] + (" evening" if item["session"] else " midday") + " → " + item["last"])
        vals = ex["numbers"]
        fig = go.Figure(go.Scatter(x=list(range(len(vals))), y=vals, mode="lines+markers+text",
            line=dict(color=ui.ACCENT, width=3), marker=dict(size=10),
            text=[f"{v:03d}" for v in vals], textposition=["bottom center" if v>830 else "top center" for v in vals],
            hovertemplate="Draw %{x} · %{text}<extra></extra>"))
        for low, high, color in [(0,100,ui.GOOD),(900,999,ui.EVENING)]:
            fig.add_hrect(y0=low,y1=high,fillcolor=color,opacity=.16,line_width=0)
        fig.update_xaxes(tickmode="array",tickvals=list(range(len(vals))),
                         ticktext=["Start"]+[f"+{i}" for i in range(1,len(vals))])
        fig.update_yaxes(range=[-30,1030],tickvals=[0,100,500,900,999])
        ui.show(ui.style(fig, 245, False))
    st.markdown("#### How often does each step happen?")
    st.dataframe(pd.DataFrame([{"Pattern":r["label"], "Count":f'{r["hits"]} / {r["n"]:,}',
        "Observed":f'{r["rate"]:.2%}', "Chance":f'{r["expected"]:.2%}',
        "95% chance range":f'{r["lower"]:.2%} – {r["upper"]:.2%}', "Adjusted p":round(r["p_adjusted"],4)}
        for r in t.values()]), width="stretch", hide_index=True)
    st.write(f'After a high, **{t["reset5"]["hits"]} of {t["reset5"]["n"]:,}** windows had at least one low in '
             f'the next five draws. All five were low in **{study["five_low"]}** windows.')
    st.caption(f'{study["n"]:,} draws in 2010–2025, midday followed by evening. '
               f'{study["simulations"]:,} simulated fair histories preserve overlapping windows. '
               'Holm adjustment covers five tests. An adjusted p below 0.05 flags a result to investigate.')
    if all(r["p_adjusted"] >= .05 for r in t.values()):
        st.info("None of the five patterns stood out from chance. The next number often rises after a low "
                "because most of 000–999 is above that starting point.")


def show_calendar(run):
    report = run["calendar"]
    st.subheader("Do dates or draw times help?")
    name = st.selectbox("Group the 2024–2025 replay by", list(FACTORS), format_func=FACTORS.get)
    groups = [g for g in report["groups"] if g["factor"] == name]
    fig = go.Figure(go.Bar(x=[str(g["label"]) for g in groups], y=[g["exact"] for g in groups],
        customdata=[[g["hits"],g["n"]] for g in groups], marker_color=ui.ACCENT,
        hovertemplate="%{x} · %{customdata[0]} / %{customdata[1]} hits<extra></extra>"))
    fig.add_hline(y=.001, line_dash="dot", line_color=ui.PRIME, annotation_text="Chance 0.10%")
    fig.update_xaxes(type="category")
    fig.update_yaxes(tickformat=".2%", rangemode="tozero")
    ui.show(ui.style(fig,245,False))
    score_table((g["label"],g) for g in groups)
    path = ROOT/"calendar_choices.json"
    if path.exists() and name != "year":
        study = json.loads(path.read_text())
        if study["date"] == run["date"]:
            alt = study["results"][name]
            st.markdown("#### What if each group gets its own formula?")
            st.write("For each group, choose the formula with the most exact hits in 2022–2023. "
                     "Break ties using the overall ranking, then replay 2024–2025 with each choice fixed.")
            score_table([("One overall formula", run["replay_metrics"]),
                         ("Separate formulas by " + FACTORS[name].lower(), alt["replay"])])
            st.dataframe(pd.DataFrame([{FACTORS[name]:row["label"], "Overall rank":row["rank"],
                 "Selection hits":row["select"]["hits"], "Replay hits":row["replay"]["hits"],
                 "Formula":row["expr"], "Offset":row["kind"]} for row in alt["rows"]]),
                 hide_index=True, width="stretch")
            st.caption("This comparison is exploratory. It cannot change the reward or unlock the 2026 test.")
            st.download_button("Download calendar formulas and offsets", path.read_bytes(),
                               "calendar-choices.json", "application/json")
    st.markdown("#### Digit associations")
    st.write(f'**{report["n_significant"]} of {report["n_tests"]} associations** between a calendar group '
             'and a drawn digit passed the 5% threshold after Holm adjustment.')
    st.caption("Small groups can have large swings from a single match. These digit tests describe associations. "
               "They cannot establish a cause or prove the model can forecast a draw.")
    with st.expander("Inspect the digit tests"):
        st.caption(report["holiday_definition"])
        st.dataframe(pd.DataFrame(report["tests"]),hide_index=True,width="stretch")


def show_search(r):
    st.subheader("What changed during training?")
    st.write(f'{r["count"]:,} candidates · {r["generations"]} generations · '
             f'{r["mutation"]:.0%} mutation setting · {r["prior_failures"]} prior consecutive days below target')
    progress = pd.DataFrame(r["progress"])
    fig = go.Figure(go.Bar(x=progress.generation, y=progress.gains, name="Gained points", marker_color=ui.GOOD))
    fig.add_bar(x=progress.generation,y=-progress.losses,name="Lost points",marker_color=ui.BAD)
    fig.update_layout(barmode="relative")
    fig.update_xaxes(title="Generation",dtick=1)
    fig.update_yaxes(title="Number of candidates")
    ui.show(ui.style(fig,270))
    st.caption("Each additional exact hit earns one point. A smaller bonus rewards lower error. "
               "More terms and fitted offsets cost points. A child’s reward is its score minus its parent’s.")
    st.code("points = exact hits + 0.5 × distance score − 0.002 × (expression size + offsets)")
    st.dataframe(pd.DataFrame([{"Generation":g["generation"], "Tried":g["count"],
        "Best hits":g["best"]["hits"], "Best exact":f'{g["best"]["exact"]:.3%}',
        "Rewards":g["gains"], "Penalties":g["losses"], "Net points":round(g["points"],2),
        "Leading expression":g["expr"]} for g in r["progress"]]), hide_index=True, width="stretch")
    st.markdown("#### Trace a formula back to its parent")
    trials = json.loads((ROOT/"candidates.json").read_text())
    methods = sorted(set(row["origin"] for row in trials))
    method = st.selectbox("Source", ["All"]+methods)
    selected = [t for t in trials if method == "All" or t["origin"] == method]
    st.dataframe(pd.DataFrame([{"Source":t["origin"], "Expression":t["expr"],
        "Offset":t["kind"], "Hits":t["select"]["hits"], "Reward":round(t["reward"],4) if t["reward"] is not None else None,
        "Parent":t["parent"][0] if t["parent"] else None} for t in selected]), width="stretch", hide_index=True, height=280)
    st.caption(f'PySR {r["pysr"]["pysr_version"]} on Julia {r["pysr"]["julia_version"]} supplied seeds '
               f'for {r["pysr_count"]} candidates. Qwen2.5-Coder contributed {r["model_proposals"]} unique valid formulas. '
               'Google DeepMind’s FunSearch database selects parents from five populations. '
               'Genetic programming combines or mutates their expressions. Formulas run only in a restricted math interpreter.')
    st.download_button("Download candidates and rewards", (ROOT/"candidates.json").read_bytes(), "candidates.json", "application/json")
    st.markdown("#### Daily log")
    log = [json.loads(line) for line in (ROOT/"history.jsonl").read_text().splitlines()]
    st.dataframe(pd.DataFrame([{"UTC date":l["date"],"Formulas":l["count"],"Selection":f'{l["select"]["exact"]:.3%}',
        "Replay":f'{l["replay_metrics"]["exact"]:.3%}',"Review":l["review"],"Expression":l["expr"]} for l in reversed(log)]),
        width="stretch",hide_index=True)
    st.caption("The daily search keeps 12 parent formulas. Every seven consecutive low-scoring selection days "
               "trigger a broader search with twice as many generations. The 2024–25 replay never awards points.")
    st.download_button("Download run log", (ROOT/"history.jsonl").read_bytes(), "history.jsonl")


def render():
    st.title("Finding the Equation")
    st.caption("AutoML 5  ·  Daily 3  ·  One exact number per draw  ·  Scheduled daily at 00:07 UTC")
    if not (ROOT/"latest.json").exists():
        st.info("The first equation search is running. Results will appear here after it completes.")
        return
    r = json.loads((ROOT/"latest.json").read_text())
    m = r["replay_metrics"]
    cols = st.columns(4)
    cols[0].metric("2024–25 exact hits", f'{m["hits"]} / {m["n"]:,}')
    cols[1].metric("Exact accuracy", f'{m["exact"]:.3%}', help="One exact three-digit match. Chance is 0.10% per draw.")
    cols[2].metric("Distance score", f'{m["score"]:.2%}', help="One minus RMSE divided by 999.")
    cols[3].metric("2026 test", TEST_LABELS[r["test"]["state"]])
    if r["test"]["state"] == "locked":
        st.info("The formula missed the 80% target. The 2026 results stay closed. "
                "A fair single pick has a 0.10% chance of matching each draw.")
    else:
        st.write(f'The formula frozen on {r["test"]["frozen_date"]} is the only one evaluated on 2026.')
        if "stats" in r["test"]:
            score_table([("2026",r["test"]["stats"])])
    st.caption(f'Latest run {r["date"]} UTC · {r["count"]:,} formulas · {r["n"]:,} historical draws · '
               f'{r["warmup"]} starting draws for lags · {r["missing"]} missing results skipped')
    tabs = st.tabs(["Rise and reset", "Formula and replay", "Calendar effects", "Training and rewards"])
    with tabs[0]:
        show_cycle(r["cycle"])
    with tabs[1]:
        show_formula(r)
    with tabs[2]:
        show_calendar(r)
    with tabs[3]:
        show_search(r)
    with st.expander("How the model qualifies for the 2026 test"):
        st.write("Fit on 2010–2021. Award points on 2022–2023. Freeze the structure, refit its offsets through "
                 "2023 and replay 2024 and 2025. These historical checks are reused across runs. "
                 "Only a formula with at least 80% exact matches and 80% distance score on selection and in "
                 "each replay year qualifies. After the final refit through 2025, only the first qualifying "
                 "formula can be tested on 2026. Its outcomes never influence the search.")
