"""AutoML 6. Interactive, descriptive checks and frozen two-period evidence."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from automl.equation_data import history
from automl.factor_lab import FOLDER, inspect_draw
from automl.factor_rules import GROUPS
from lib import ui


def slot(s):
    return "Evening" if s else "Midday"


def context():
    # The next slot has no target. Recent results here are display inputs only.
    rows = history(year=9999)
    last = rows.iloc[-1]
    day = dt.date.fromisoformat(last.date) + dt.timedelta(days=int(last.S))
    session = 1-int(last.S)
    options = ["Next draw after the saved results", "Replay a past draw"]
    mode = st.radio("Choose the draw",options,horizontal=True,label_visibility="collapsed")
    if mode == options[0]:
        rows.loc[len(rows)] = [day.isoformat(),session,-1]
        target = len(rows)-1
        st.caption(f'Checking {day:%b %d, %Y} · {slot(session)}. Latest saved result '
                   f'{last.date} · {slot(last.S)} · {last.actual:03d}. This is a description of recent history.')
    else:
        left,right = st.columns(2)
        day = left.date_input("Draw date",dt.date(2025,12,31),min_value=dt.date(2011,1,1),
                              max_value=dt.date(2025,12,31))
        session = int(right.selectbox("Draw time",["Midday","Evening"])=="Evening")
        ids = rows.index[(rows.date==day.isoformat()) & (rows.S==session)]
        if not len(ids):
            st.info("No result is recorded for that draw date and time.")
            return None
        target = int(ids[0])
    return rows,target,day,session


def check_number():
    st.subheader("Would this number be a repeat?")
    selection = context()
    if selection is None:
        return
    rows,index,day,session = selection
    actual = rows.actual.iloc[index]
    use_actual = actual>=0 and st.checkbox(f"Inspect the recorded result · {actual:03d}", value=True)
    if use_actual:
        number = int(actual)
    else:
        raw = st.text_input("Daily 3 number from 000 to 999",value="006",max_chars=3)
        if not raw.isascii() or not raw.isdigit():
            st.info("Enter one to three digits.")
            return
        number = int(raw)
    statuses,recent,last = inspect_draw(rows,index,number)
    times = recent.count(number)
    count = 1000-len(set(recent))
    cols = st.columns(3)
    cols[0].metric(f"{number:03d} in the prior 7 days",f"{times} of {len(recent)}")
    cols[1].metric("Numbers absent",f"{count:,} / 1,000")
    cols[2].metric("Last appearance",last[0] if last else "Unseen",
                   help=slot(last[1]) if last else "No previous result since January 2010.")
    st.write(f'**{number:03d}** {"was absent" if not times else "appeared"} in the previous seven complete '
             f'calendar days. In a fair draw, **{count/1000:.1%}** of results would be absent from that window. '
             'Each specific number has a 0.1% chance.')
    start = day-dt.timedelta(days=7)
    previous = rows.iloc[:index]
    week = previous[(previous.date>=start.isoformat()) & (previous.date<day.isoformat())]
    columns = []
    for offset in range(7):
        prior = start + dt.timedelta(days=offset)
        records = week[week.date==prior.isoformat()]
        labels = []
        for s in (0,1):
            vals = records.actual[records.S==s]
            code = f"{vals.iloc[0]:03d}" if len(vals) else "–"
            labels.append(f'<b style="color:#148a84">{code}</b>' if code==f"{number:03d}" else code)
        columns.append(f'<div><small>{prior:%b %d}</small><br>{labels[0]}<br>{labels[1]}</div>')
    st.markdown('<div style="display:grid;grid-template-columns:74px repeat(7,minmax(59px,1fr));'
                'overflow-x:auto;line-height:1.85;text-align:center;font-family:monospace;'
                'border:1px solid #8495a844;border-radius:10px;padding:10px 4px">'
                '<div><small>Date</small><br>Midday<br>Evening</div>'+''.join(columns)+'</div>',
                unsafe_allow_html=True)
    st.caption("Full calendar days exclude the target date. The last 14 draws include a recorded midday result "
               "when you inspect an evening draw. A dash means a missing result.")
    digits = np.array([[int(d) for d in f"{v:03d}"] for v in recent],dtype=int).reshape(-1,3)
    freqs = []
    for k,place in enumerate(["Hundreds","Tens","Ones"]):
        counts = np.bincount(digits[:,k],minlength=10)
        d = int(f"{number:03d}"[k])
        rare = ", ".join(map(str,np.flatnonzero(counts==counts.min())))
        freqs.append({"Position":place, "Your digit":str(d), "Times in position":int(counts[d]),
                      "Least frequent digits":rare, "Among least frequent":"Yes" if counts[d]==counts.min() else "No"})
    st.markdown("#### Which digits appeared least often?")
    st.dataframe(pd.DataFrame(freqs),hide_index=True,width="stretch")
    st.markdown(f"#### All 100 checks for {number:03d}")
    st.caption("Yes means the number fits the description. Inactive means the trigger did not occur. "
               "Many rules overlap, so a high count of matches does not imply better odds.")
    choice = st.radio("Filter factors",["All","Yes","No","Inactive"],horizontal=True,label_visibility="collapsed")
    shown = statuses if choice=="All" else statuses[statuses.matches==choice]
    st.dataframe(shown[["id","name","matches","eligible","definition"]].rename(columns={
        "id":"#","name":"Factor","matches":"Fits?","eligible":"Eligible / 1,000","definition":"Rule"}),
        hide_index=True,width="stretch",height=385)
    if len(shown):
        details = {f"{r.id:02d} · {r.name}":r for r in shown.itertuples()}
        selected = details[st.selectbox("Read a full rule",list(details))]
        st.caption(f"{selected.matches} · {selected.definition}")
    st.download_button("Download this number’s 100 checks",statuses.to_csv(index=False).encode("utf-8-sig"),
                       f"factors-{day}-{slot(session)}-{number:03d}.csv","text/csv")


def evidence(table):
    st.subheader("Which rules held up?")
    st.write("For each draw, count how many of the 1,000 possible numbers fit the rule. "
             "That count gives the chance of a match. Compare the expected total with the actual number of matches.")
    left,right = st.columns(2)
    group = left.selectbox("Factor group",["All groups",*GROUPS])
    word = right.text_input("Search factors",placeholder="Try 7 days, reset or pairs")
    filtered = table if group=="All groups" else table[table.group==group]
    if word.strip():
        filtered=filtered[(filtered.name+" "+filtered.definition).str.contains(word.strip(),case=False,regex=False)]
    if filtered.empty:
        st.info("No factors match these filters.")
        return
    display = pd.DataFrame({
        "#":filtered.id,"Factor":filtered.name,"Draws":filtered.replay_draws,
        "Matches":filtered.replay_hits,"Expected":filtered.replay_expected.round(2),
        "Difference":filtered.replay_excess.round(2),
        "Adjusted p":filtered.replay_holm.round(4),
        "Supported":filtered.supported.map({True:"Yes",False:"No"})})
    st.caption(f"{len(filtered)} of 100 rules · 2024–2025 replay. Conditional rules count only draws where the trigger occurred.")
    st.dataframe(display,hide_index=True,width="stretch",height=385)
    choices = {f"{r.id:02d} · {r.name}":r for r in filtered.itertuples()}
    label = st.selectbox("Examine one factor",list(choices))
    r = choices[label]
    st.write(r.definition)
    splits = ["2011–2023 · training","2024–2025 · replay"]
    fig = go.Figure()
    for name,values,color in [
        ("Observed", [r.fit_hits/r.fit_draws,r.replay_hits/r.replay_draws],ui.ACCENT),
        ("Fair draw", [r.fit_expected/r.fit_draws,r.replay_expected/r.replay_draws],ui.PRIME)]:
        fig.add_bar(name=name,x=splits,y=values,marker_color=color,
                    text=[f"{v:.2%}" for v in values],textposition="outside",
                    hovertemplate="%{x}<br>%{y:.3%}<extra></extra>",cliponaxis=False)
    fig.update_yaxes(tickformat=".1%",rangemode="tozero")
    fig.update_layout(barmode="group")
    ui.show(ui.style(fig,265))
    st.write(f'In training, **{r.fit_hits:,}** results matched compared with **{r.fit_expected:,.2f}** expected. '
             f'In the replay, **{r.replay_hits:,}** matched compared with **{r.replay_expected:,.2f}** expected.')
    if r.id == 1:
        st.write(f'Viewed as repeats, **{r.replay_draws-r.replay_hits}** results had appeared in the previous '
                 f'seven days. Chance predicts **{r.replay_draws-r.replay_expected:.2f}**.')
    st.caption(f"Adjusted p = {r.replay_holm:.4f}. A rule must score below 0.05 after correction and "
               "show the same direction of difference in both periods to qualify.")


def method(result):
    m = result["model"]
    st.subheader("Can the 100 factors work together?")
    c = st.columns(3)
    c[0].metric("Top 100 matches", f'{m["hits"]} / {m["n"]:,}')
    c[1].metric("Top 100 hit rate", f'{m["rate"]:.2%}')
    c[2].metric("Expected at random", f'{m["expected"]:.1f}')
    st.write("The model ranks 000–999 before each historical result. A hit means the actual result was among "
             "its first 100 choices. Every fair draw has a 10% chance of landing in any fixed list of 100 distinct numbers.")
    st.write(f'For the 2024–2025 replay, the chance of at least this many hits under fair independent draws '
             f'is **{m["p"]:.1%}**. The model’s average log loss was {m["log_loss"]:.5f}, '
             f'compared with {m["uniform"]:.5f} for equal probabilities. Lower is better.')
    st.markdown("#### How AutoML 6 checks a possible pattern")
    st.markdown(
        f'1. Use {result["warmup"]:,} results from 2010 to establish the first lookback windows. '
        'Skip missing results and keep leading zeroes.\n'
        f'2. Learn a weight for each of the 100 rules from {result["fit"]:,} draws in 2011–2023. '
        'A rule gets positive weight when more results match than expected, and negative weight when fewer match.\n'
        '3. Freeze the weights. For each 2024–2025 draw, recalculate each rule using only earlier results. '
        'Sum the weights for each candidate, rank the 1,000 candidates and record the result.\n'
        '4. Check each rule separately against fair draws and adjust for testing 100 ideas together. '
        'These are retrospective comparisons. This page does not change the equation search or unlock its 2026 test.'
    )
    with st.expander("Statistical details"):
        st.write("For each active draw, p is the number of eligible candidates divided by 1,000. "
                 "The expected count is the sum of p. The weight is the excess count divided by "
                 "10 × (25 + the sum of p × (1 − p)). This shrinks unstable estimates and dampens overlapping rules. "
                 "A softmax converts combined scores to model probabilities. A seeded shuffle breaks ranking ties.")
        st.write("The significance calculation allows overlapping lookback windows. For each fixed odds multiplier "
                 "r, multiply r raised to the hit indicator divided by (1 − p + p × r) across draws. "
                 "Average those likelihood ratios for r = 0.5, 0.8, 0.95 and their reciprocals. "
                 "The reciprocal of that average, capped at one, gives a conservative p-value. Apply Holm correction "
                 "across the 100 replay tests. The combined Top 100 check uses a one-sided binomial test.")


def render():
    st.title("100 factors for Daily 3")
    st.caption("AutoML 6 · Number history, digit frequency and movement between draws")
    if not (FOLDER/"summary.json").exists():
        st.info("The factor replay is awaiting its first report.")
        return
    result = json.loads((FOLDER/"summary.json").read_text())
    table = pd.read_csv(FOLDER/"factors.csv")
    m = result["model"]
    st.info(f'**{result["supported"]} of 100 factors** passed the statistical checks. '
            f'On {m["n"]:,} historical draws in 2024–2025 the combined Top 100 matched **{m["rate"]:.2%}** '
            'of results. The fair-draw baseline is **10%**.')
    tabs = st.tabs(["Check a number","All 100 factors","Combined model"])
    with tabs[0]:
        check_number()
    with tabs[1]:
        evidence(table)
    with tabs[2]:
        method(result)
    st.download_button("Download all 100 rules and historical scores",
                       table.to_csv(index=False).encode("utf-8-sig"),"daily3-100-factors.csv","text/csv")
