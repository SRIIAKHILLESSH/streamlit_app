"""Daily 3 Live Lab. Display only predictions issued by the background job."""
import csv
import io
import json
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from automl import daily_experiment as exp
from lib import ui

ET = ZoneInfo("America/New_York")
LABELS = {"nightly": "Overnight · primary", "update": "Evening update", "preview": "Day-ahead preview"}
PLACES = ["Hundreds", "Tens", "Ones"]
PAIRS = ["Hundreds + tens", "Hundreds + ones", "Tens + ones"]
FACTORS = {"weekday": "Weekday", "day_of_month": "Day of month", "month": "Month", "holiday": "Federal holiday"}
STYLE = """
<style>
.lab-pool{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:6px;margin:10px 0 18px}
.lab-pool button{position:relative;font:600 19px monospace;text-align:center;color:inherit;cursor:help;
  padding:7px 0 8px;background:#869ab811;border:1px solid #8796ad4d;border-radius:9px;touch-action:manipulation}
.lab-pool small{display:block;font:11px monospace;opacity:.65;margin-bottom:4px}
.lab-pool button:hover,.lab-pool button:focus,.lab-pool button.marked{background:#2dbfae22;border-color:#2dbfae;
  outline:1px solid #2dbfae;z-index:3}
.lab-pool .why{display:none;text-align:left;position:absolute;bottom:calc(100% + 5px);left:50%;transform:translateX(-50%);
  width:min(308px,68vw);font:13px/1.48 sans-serif;white-space:normal;border:1px solid #486379;border-radius:12px;
  background:#142738;color:#f0f5f9;padding:14px;box-shadow:0 6px 24px #0005;pointer-events:none}
.lab-pool .why b{color:#7fe0d4;font-size:15px;display:block;margin-bottom:4px}
.lab-pool .why span{display:block;margin-top:7px}
.lab-pool button:focus .why,.lab-pool button:hover .why{display:block}
.lab-pool:has(button:hover) button:focus:not(:hover) .why{display:none}
.lab-pool button:nth-child(10n+1) .why,.lab-pool button:nth-child(10n+2) .why{left:0;transform:none}
.lab-pool button:nth-child(10n) .why,.lab-pool button:nth-child(10n+9) .why{left:auto;right:0;transform:none}
@media(max-width:990px){.lab-pool{grid-template-columns:repeat(5,minmax(0,1fr))}
 .lab-pool button:nth-child(5n+1) .why,.lab-pool button:nth-child(5n+2) .why{left:0;right:auto;transform:none}
 .lab-pool button:nth-child(5n) .why,.lab-pool button:nth-child(5n+4) .why{left:auto;right:0;transform:none}}
</style>
"""


def local_time(iso):
    return datetime.fromisoformat(iso).astimezone(ET).strftime("%b %d, %Y · %I:%M %p %Z")


def evidence(r, number, terms):
    """Every displayed comparison is taken from the archived fit, never today's history."""
    digits = exp.DIGITS[int(number)]
    rows = []
    for i, (j,k) in enumerate(exp.PAIRS):
        key = 10*digits[j]+digits[k]
        counts = r["pairs"][i]
        rows.append((f"{PAIRS[i]} · {key:02d}", counts[key], sum(counts), sum(counts)/100))
    for j, digit in enumerate(digits):
        counts = r["links"][j]
        rows.append((f"{PLACES[j]} · {r['previous'][j]} → {digit}", counts[digit], sum(counts), sum(counts)/10))
    return sorted([(*v, float(t)) for v,t in zip(rows,terms)], key=lambda row: -row[4])


def explanation(record, number, rank, size, scores, terms, cutoff):
    """Describe the actual rank threshold and the strongest and weakest evidence."""
    facts = evidence(record, number, terms[int(number)])
    score = scores[int(number)]
    delta = score - cutoff
    if abs(delta) < 1e-13:
        reason = f"At the Top {size} cutoff. Ties favor the smaller number."
    else:
        side = "above" if delta > 0 else "below"
        reason = f"Mean score {abs(delta):.5f} {side} the Top {size} cutoff."
    if rank <= size and score <= 0:
        reason += " It qualifies by rank even with a nonpositive score."
    return reason, facts


def export_pool(record, scores, terms, cutoff):
    """Every row carries its own frozen evidence, including unfavorable terms."""
    size = exp.pool_size(record)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["date","session","stage","created_utc","pool_size","rank","number","score",
                     "cutoff_score","reason","evidence","previous","source_date","source_session"])
    for rank,num in enumerate(record["picks"],1):
        reason,facts = explanation(record,num,rank,size,scores,terms,cutoff)
        why = " | ".join(f"{k} · {h}/{n}, expected {ex:.2f}, term {t:+.6f}" for k,h,n,ex,t in facts)
        writer.writerow([record["date"],record["session"],record["stage"],record["created"],
                         size,rank,num,scores[int(num)],cutoff,reason,why,record["previous"],
                         record["cutoff"],record["source"]])
    return output.getvalue()


def pool(record):
    scores, terms = exp.explain(record)
    picks = record["picks"]
    size = exp.pool_size(record)
    order = exp.ranking(record)
    if picks != [f"{n:03d}" for n in order[:size]]:
        st.error("The archived ranking failed its consistency check.")
        return
    cutoff = scores[order[size-1]]
    st.caption(f"Top {size} of 1,000 · Cutoff score {cutoff:+.5f}. Hover, tap or focus a number for the "
               "strongest and weakest terms. Enter any number to see all six.")
    search,download = st.columns([1,1])
    query = search.text_input("Inspect number", placeholder="Check any number from 000 to 999",
                              max_chars=3, label_visibility="collapsed").strip()
    download.download_button(f"Download all {size} with explanations",export_pool(record,scores,terms,cutoff),
                    f"daily3-{record['date']}-{record['session']}-{record['stage']}-top{size}.csv",
                    "text/csv", width="stretch")
    if query and (not query.isascii() or not query.isdigit()):
        st.error("Use up to three digits.")
        query = ""
    if query:
        query = query.zfill(3)
        rank = int(np.flatnonzero(order == int(query))[0])+1
        reason,factors = explanation(record,query,rank,size,scores,terms,cutoff)
        label = "Inside" if rank <= size else "Outside"
        st.write(f"**{query}** ranks **#{rank}** of 1,000 · {label} the Top {size}. {reason}")
        table = pd.DataFrame(factors, columns=["Feature", "Count", "Draws", "Expected", "Score term"])
        st.dataframe(table.round({"Expected":2,"Score term":5}),hide_index=True,width="stretch")
        st.caption(f"Mean of six terms = {scores[int(query)]:+.5f}. The cutoff is {picks[-1]} at "
                   f"rank {size} with {cutoff:+.5f}. Expected counts use 1% for each pair and 10% for each digit.")
    ranges = {f"All {size}": (0,size)}
    if size>100:
        ranges.update({f"{i+1}–{i+100}":(i,i+100) for i in range(0,size,100)})
        show = st.radio("Show ranks",list(ranges),horizontal=True,label_visibility="collapsed")
        start,end = ranges[show]
    else:
        start,end = 0,size
    tiles = []
    for rank,number in enumerate(picks[start:end],start+1):
        reason,facts = explanation(record,number,rank,size,scores,terms,cutoff)
        notes = "".join(f"<span>{name} · {key}<br>{hits:,} of {n:,} · expected {expected:,.1f} · term {t:+.4f}</span>"
                        for name,(key,hits,n,expected,t) in [("Strongest",facts[0]),("Weakest",facts[-1])])
        highlight = 'marked' if query == number else ''
        tiles.append(f'<button type="button" class="{highlight}"><small>#{rank}</small>{number}'
                     f'<span class="why"><b>{number} · rank {rank} · score {scores[int(number)]:+.5f}</b>'
                     f'{reason}{notes}<span>Ranking scores do not measure winning odds.</span></span></button>')
    st.markdown(STYLE+'<div class="lab-pool">'+"".join(tiles)+'</div>',unsafe_allow_html=True)


def forecasts(archive, scores):
    results = {exp.forecast_key(s): s for s in scores}
    dates = sorted({r["date"] for r in archive},reverse=True)
    # Prefer the next pending primary list over an early preview for tomorrow.
    pending = {(r["date"],r["session"]) for r in archive if r["stage"]==exp.PRIMARY
               and exp.forecast_key(r) not in results}
    day = min(pending)[0] if pending else dates[0]
    a,b,c = st.columns([1,1,1.6])
    day = a.selectbox("Draw date",dates,index=dates.index(day))
    today = [r for r in archive if r["date"]==day]
    sessions = sorted({r["session"] for r in today},reverse=True)
    default = next((x for x in sessions if (day,x) in pending),sessions[0])
    session = b.selectbox("Session", sessions,index=sessions.index(default),format_func=str.title)
    available = sorted((r for r in today if r["session"]==session),
                       key=lambda r: (-exp.pool_size(r),list(LABELS).index(r["stage"])))
    options = {f'Top {exp.pool_size(r)} · {LABELS[r["stage"]]}':r for r in available}
    r = options[c.selectbox("Forecast", list(options))]
    size = exp.pool_size(r)
    dt = date.fromisoformat(day)
    st.markdown(f"#### {dt:%A, %B %d} · {session.title()} · Top {size} · {'Federal holiday' if r['holiday'] else 'Regular date'}")
    st.caption(f"Saved {local_time(r['created'])} · Trained on {r['trained']:,} draws through "
               f"{r['cutoff']} {r['source']} **{r['previous']}**")
    if r.get("expanded_from"):
        st.caption(f"The first 100 were saved {local_time(r['expanded_from'])}. Ranks 101–500 use that same frozen evidence.")
    outcome = results.get(exp.forecast_key(r))
    if outcome:
        st.info(f"Result **{outcome['actual']}** · " + (f"Hit at rank {outcome['rank']}" if outcome["rank"] else "Miss"))
    else:
        st.caption("Awaiting the posted result. The saved list stays fixed.")
    with st.expander("How to read the explanations"):
        lag = "same day" if r["cutoff"]==day else "next day"
        st.write(f"The model counts each digit pair in the target session. It also looks at the three positions of "
                 f"**{r['previous']}** separately. For instance, it checks how often the first digit in a {r['source']} "
                 f"draw was followed by the candidate’s first digit in a {session} draw ({lag}).")
        st.write("Each term compares an observed count with the expected count under fair draws. We add the equivalent "
                 "of 100 fair observations for stability. The score is the mean of the six natural log ratios. "
                 "Ties go to the smaller number. A negative term lowers the score. The list includes the highest "
                 f"{size} scores even if some are below zero.")
        st.code("pair term  = ln((count + 1)  / (expected + 1))\ndigit term = ln((count + 10) / (expected + 10))",language=None)
        st.write("The calendar and AutoML 6 factor checks are separate diagnostics. They do not change this ranking.")
    pool(r)


def track(scores, archive):
    st.subheader("Results recorded after publication")
    st.write(f"The Top {exp.POOL_SIZE} tracker counts only overnight lists toward 80%. It checks the cumulative "
             f"rate after at least {exp.MIN_DRAWS} scored overnight draws. At or above 80% it pauses new training. "
             "Earlier Top 100 results stay separate.")
    sizes = sorted({exp.pool_size(r) for r in archive},reverse=True)
    rows = []
    for size in sizes:
        for stage,name in LABELS.items():
            group = [r for r in scores if r["stage"]==stage and exp.pool_size(r)==size]
            hits = sum(int(r['hit']) for r in group)
            saved = sum(r["stage"]==stage and exp.pool_size(r)==size for r in archive)
            rows.append(dict(List=f"Top {size}",Version=name,Saved=saved,Scored=len(group),
                             Hits=hits,Misses=len(group)-hits,Rate=f"{hits/len(group):.2%}" if group else "Pending",
                             Chance=f"{size/1000:.0%}"))
    st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
    if (exp.OUT/exp.GOAL_FILE).exists():
        st.info("Training paused after reaching the defined goal. Review the score history before drawing conclusions.")
    primary = [int(r["hit"]) for r in scores if r["stage"]==exp.PRIMARY and exp.pool_size(r)==exp.POOL_SIZE]
    if primary:
        x = np.arange(1,len(primary)+1)
        fig = go.Figure(go.Scatter(x=x,y=100*np.cumsum(primary)/x,mode="lines+markers"))
        for y,label in [(exp.POOL_SIZE/10,"Chance"),(100*exp.GOAL,"Target")]:
            fig.add_hline(y=y,annotation_text=label,line_dash="dash")
        fig.update_yaxes(range=[0,100],ticksuffix="%")
        fig.update_xaxes(title=f"Scored Top {exp.POOL_SIZE} overnight predictions")
        ui.show(ui.style(fig,260,legend=False))
    else:
        st.info(f"The Top {exp.POOL_SIZE} chart starts after the first scored overnight result.")
    if scores:
        table = pd.DataFrame(scores).iloc[::-1]
        table = table[["date","session","stage","pool_size","actual","hit","rank","created","scored"]]
        st.dataframe(table,hide_index=True,width="stretch")
        st.download_button("Download score history",table.to_csv(index=False),"daily3-live-scores.csv","text/csv")


def calendar():
    report=json.loads((exp.OUT/"calendar.json").read_text(encoding="utf8"))
    st.subheader("Do calendar dates affect the digits?")
    st.caption(f"{report['draws']:,} draws through {report['cutoff']} {report['source']}. {report['holiday_definition']}")
    tests=pd.DataFrame(report["tests"])
    st.write(f"**{report['n_significant']} of {report['n_tests']}** comparisons passed the 5% threshold after Holm correction. "
             "These tests compare the distribution of digits across dates for each session and position.")
    if not report["n_significant"]:
        st.info("No reliable calendar association was detected. These tests cannot rule out small effects.")
    tests.factor=tests.factor.map(FACTORS)
    summary=tests.groupby('factor',sort=False).p_adjusted.min()
    fig=go.Figure(go.Bar(x=summary.index,y=summary.values,marker_color=ui.ACCENT,text=summary.round(3),textposition="auto"))
    fig.add_hline(y=.05,line_dash="dash",line_color="#f3af57")
    fig.update_yaxes(title="Smallest adjusted p",range=[0,1.05])
    ui.show(ui.style(fig,265,legend=False))
    st.caption("Only values below the dashed line would indicate evidence of an association. A p-value is not the chance of a particular number.")
    st.dataframe(tests.round(5),hide_index=True,width="stretch")


def render():
    st.title("Daily 3 · Live experiment")
    st.caption("500 ranked numbers per session · Each list covers 50% of a fair draw. Each individual number has a 0.10% chance.")
    archive=exp.load_archive()
    if not archive:
        st.info("Waiting for the first scheduled run.")
        return
    scores=exp.read_scores()
    a,b,c,d=st.tabs(["Top 500","Live accuracy","Calendar tests","How it runs"])
    with a:
        forecasts(archive,scores)
    with b:
        track(scores,archive)
    with c:
        calendar()
    with d:
        st.markdown("""
**Top 500** gives each session its own ranked list of 500 distinct numbers. Each group of 100 is part of that list. Increasing coverage raises the fair hit rate from 10% to 50%.

**After the evening draw** the model refits on all recorded Daily 3 history and saves both of tomorrow’s lists. These overnight forecasts are the primary test.

**After midday** it scores the midday forecast, fits again, saves a separate evening update and previews both sessions for tomorrow. The previews and updates have separate scores. They never replace the overnight lists.

**Timing** · GitHub Actions checks [Lottery USA](https://www.lotteryusa.com/michigan/) about every 20 minutes in the two hours after each draw, plus an overnight check. Schedules and posted results can be delayed. Repeated checks leave existing forecasts alone. Late predictions are skipped.

**Evidence** · The model uses recorded digit-pair and transition counts. Each explanation describes the ranking calculation. It cannot establish why a draw happened or guarantee 80% accuracy.

[Run history](https://github.com/SRIIAKHILLESSH/streamlit_app/actions/workflows/daily3-experiment.yml) · [Saved forecasts](https://github.com/SRIIAKHILLESSH/streamlit_app/tree/main/artifacts/daily_experiment)
""")
