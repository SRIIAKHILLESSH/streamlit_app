"""Inspect next-draw estimates and check the five-draw observation."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lib import data, next_draw as nd, ui


@st.cache_data(ttl=3600, show_spinner=False)
def calculate(df, history):
    # Include the actual input in the key so same-date corrections also refresh.
    s = data.stream(df, history)
    table, rules, actual = nd.forecast(s, history)
    events, test = nd.five_draws(s)
    return s, table, rules, actual, events, test


def numbers(table, rules, history, actual):
    st.subheader("Next draw probabilities")
    st.write("Every number has a **0.1000%** chance on a fair draw. No equation has reliably identified the next number.")
    peak = table["Equation estimate"].max()
    top = table.loc[table["Equation estimate"] == peak, "Number"]
    if len(top) <= 10:
        summary = f"**{', '.join(top)}** at **{peak:.4%}**"
        if len(actual) and -np.log(actual).mean() > np.log(1000):
            summary += f". Equal odds scored better than these estimates over {len(actual):,} draws."
        st.info("Highest experimental estimate · " + summary + " See Equation checks for the comparison.")
    st.caption("Direct equation outputs  ·  " + "   ·   ".join(
        f"{rule} **{num}**" for rule, num in zip(rules["Rule"], rules["Next output"])))
    a, b = st.columns([1, 2])
    query = a.text_input("Find a number", placeholder="000–999", max_chars=3).strip()
    order = b.selectbox("Show", ["All numbers", "Highest equation estimates first", "Only direct equation outputs"])
    view = table.drop(columns="History")
    if order == "Highest equation estimates first":
        view = view.sort_values("Equation estimate", ascending=False, kind="stable")
    elif order == "Only direct equation outputs":
        view = view[view.Equations != ""]
    if query:
        if query.isascii() and query.isdigit():
            view = view[view.Number == query.zfill(3)]
        else:
            st.error("Enter up to three digits.")
            view = view.iloc[:0]
    pct = ["Fair probability", "Equation estimate"]
    view = view.copy()
    view[pct] *= 100
    st.dataframe(view, width="stretch", hide_index=True, height=min(420, max(76, 38 + 36 * len(view))),
                 column_config={k: st.column_config.NumberColumn(format="%.4f%%") for k in pct})
    st.caption(f"{len(view):,} of 1,000 shown. Each probability column totals 100% before filtering and rounding. "
               "The Equations column lists direct outputs. Estimates account for past errors as well.")
    st.download_button("Download all 1,000 probabilities", table.to_csv(index=False),
                       f"daily3_{history.lower()}_probabilities.csv", "text/csv")
    st.caption("CSV probabilities are fractions. Import Number as text to preserve leading zeros.")


def pattern(events, test, history):
    st.subheader("Does 000–100 follow 900–999 within five draws?")
    st.caption("Both endpoints count. Every high starts a separate window, even when windows overlap. "
               "Only windows with five recorded results enter the rates. The separate High-Low page uses 000–099 over seven draws.")
    pending = events[events.Status == "Pending"]
    if len(pending):
        for _, row in pending.iterrows():
            seen = row[[f"+{k}" for k in range(1, 6)]].dropna()
            st.info(f"Pending · {row.Date} {row.Session} · **{row.High}** → "
                    f"{' → '.join(seen) if len(seen) else 'waiting for the first result'} ({len(seen)}/5)")
    if test is None:
        st.info("No completed windows yet.")
        return
    n, yes = test["n"], test["yes"]
    cols = st.columns(4)
    cols[0].metric("At least one low", f"{yes/n:.2%}", help=f"{yes:,} of {n:,}")
    cols[1].metric("Fair chance in five", f"{nd.ANY_LOW:.2%}")
    cols[2].metric("No lows", f"{n-yes:,}")
    cols[3].metric("All five low", f"{test['all_five']:,}")
    st.write(f"**{yes:,} of {n:,}** completed windows contained a low. Across all starting draws the rate was "
             f"**{test['any_start']:.2%}**. A low has a **10.10%** chance on each fair draw, so at least one in "
             f"five has chance 1 − 0.899⁵ = **{nd.ANY_LOW:.2%}**. All five have chance 0.101⁵ = **{nd.LOW**5:.5%}**.")
    st.write(f"The 95% range expected without an association is **{test['lower']:.2%}–{test['upper']:.2%}** "
             f"(two-sided p = {test['p']:.3f}). " +
             ("The history gives no reliable evidence that a high increases the chance of a low."
              if test["p"] >= .05 else "This difference deserves a fresh test on future draws."))
    with st.expander("How the comparison handles overlapping windows"):
        st.write("Keep every low at its actual position. Under independence, the highs could occupy any equal-sized "
                 "subset of completed starting positions outside 000–100. Counting those subsets gives an exact "
                 f"hypergeometric comparison, centered on {test['null_rate']:.2%}. This preserves overlap. "
                 "The p-value is for this history and rule only.")
    fig = go.Figure(go.Bar(x=[f"Draw +{k}" for k in range(1, 6)], y=test["offsets"] / n * 100,
                           text=[f"{k:,} · {k/n:.2%}" for k in test["offsets"]],
                           textposition="outside", marker_color=ui.ACCENT, hovertemplate="%{text}<extra></extra>"))
    fig.add_hline(y=10.1, line_dash="dash", line_color=ui.EVENING)
    fig.update_yaxes(ticksuffix="%", range=[0, max(14, 130 * max(test["offsets"]) / n)])
    st.markdown("#### How often each following draw was low")
    ui.show(ui.style(fig, 240, legend=False))
    st.caption("Dashed line = 10.10% per fair draw. A window with two lows counts in two bars.")
    st.markdown("#### Check every high")
    which = st.selectbox("Cases", ["All", "At least one low", "No low", "All five low", "Pending"])
    show = events.iloc[::-1]
    if which != "All":
        show = show[{"At least one low": (show["Lows seen"] > 0) & (show.Status != "Pending"),
                     "No low": show.Status == "None", "All five low": show.Status == "All five",
                     "Pending": show.Status == "Pending"}[which]]
    st.dataframe(show, hide_index=True, width="stretch", height=min(370, max(75, 38 + 36*len(show))))
    st.download_button("Download every five-draw window", events.to_csv(index=False),
                       f"daily3_{history.lower()}_five_draws.csv", "text/csv")


def comparison(s, rules, actual, events):
    st.subheader("Which approach should we check?")
    st.write("Use equal probabilities as the reference. Keep the equations fixed and score every new draw before "
             "adding its outcome to the error counts. For the range rule, count the next five draws after every "
             "900–999, including failures.")
    st.markdown("#### Frozen equations")
    st.dataframe(rules, hide_index=True, width="stretch")
    st.caption(f"X = {s.num.iloc[-1]}, Y = {s.num.iloc[-2]} (last two results, newest first). A, B, C are X’s digits. "
               "Lag(k) uses the kth previous draw. Modulo keeps the last three digits, or one digit per position for Digits. "
               f"Exact hits cover {len(actual):,} results from 2020 onward. The rules were chosen on earlier draws.")
    if len(actual):
        loss, baseline = -np.log(actual).mean(), np.log(1000)
        cols = st.columns(3)
        cols[0].metric("Results scored", f"{len(actual):,}")
        cols[1].metric("Equal odds · log loss", f"{baseline:.4f}")
        cols[2].metric("Equation model · log loss", f"{loss:.4f}")
        st.write("Lower log loss is better. " + ("Equal odds performed better in this replay." if loss > baseline else
                  "Use future draws to check whether the model can sustain an improvement."))
    with st.expander("How the equations estimate every number"):
        st.write("For each rule, subtract its output from the actual number and wrap the difference into 000–999. "
                 "For a candidate number, count how often its required difference occurred in earlier results since "
                 "2020. Add one count to each of the 1,000 differences so unseen ones still receive some probability.")
        st.code("error = (candidate - rule_output) % 1000\nP_rule = (prior_count[error] + 1) / (prior_draws + 1000)\nP_model = mean(P_scale, P_two_draws, P_lag, P_digits)", language=None)
        st.write("Each rule contributes one quarter. Log loss averages the negative natural log of the probability "
                 "assigned to the actual outcome using only earlier observations. This is a retrospective replay.")
    st.markdown("#### Track new results separately")
    future = actual[s.date.iloc[len(s)-len(actual):].to_numpy() >= nd.FORWARD]
    finished = events[(events.Date >= nd.FORWARD) & (events.Status != "Pending")]
    st.caption(f"Starting {nd.FORWARD}. The original observation used earlier history. Recheck on a fixed schedule "
               "without changing the thresholds, equations or window length.")
    st.write(f"**{len(future):,}** new draws · " +
             (f"equation log loss **{-np.log(future).mean():.4f}**" if len(future) else "waiting for results") +
             f" · **{len(finished):,}** completed high windows" +
             (f" · **{(finished['Lows seen'] > 0).mean():.2%}** with a low" if len(finished) else ""))


def render():
    st.title("Daily 3 · Next Draw")
    df, info = data.load("Daily 3")
    if info["error"]:
        st.warning("The live feed is unavailable. Using the saved history.")
    if info["gap"]:
        st.warning("There may be missing results. Sequences below use recorded draws only.")
    history = st.segmented_control("History", list(nd.RULES), default="Combined") or "Combined"
    s, table, rules, actual, events, test = calculate(df, history)
    last = s.iloc[-1]
    st.caption(f"{len(s):,} draws · Latest {last.date} {last.session} **{last.num}** · " +
               ("Midday then evening in date order." if history == "Combined" else f"Only {history.lower()} draws count."))
    a, b, c = st.tabs(["000–999 probabilities", "900–999 → next five", "Equation checks"])
    with a:
        numbers(table, rules, history, actual)
    with b:
        pattern(events, test, history)
    with c:
        comparison(s, rules, actual, events)
