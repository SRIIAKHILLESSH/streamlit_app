"""Daily 3 Draw Ledger — Streamlit app. Run with:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Daily 3 Draw Ledger", page_icon="🎲", layout="wide")

from lib import ui  # noqa: E402
from views import alldraws, automl1, automl2, automl3, automl4, clusters, coverage, daily_experiment, equation_lab, factor_lab, randomyear, randomfull, graphs, highlow, ledger, missing_draws, models, next_draw, patterns, tools, top100, weekly  # noqa: E402

ui.inject_css()

pages = [
    st.Page(ledger.render, title="Ledger", icon="📒", default=True),
    st.Page(alldraws.render, title="All Draws", icon="📋", url_path="all-draws"),
    st.Page(daily_experiment.render, title="Live experiment · 500", icon="🔬", url_path="live-experiment"),
    st.Page(equation_lab.render, title="Finding the Equation", icon="🧮", url_path="finding-the-equation"),
    st.Page(factor_lab.render, title="AutoML 6 · 100 factors", icon="📊", url_path="automl-6"),
    st.Page(missing_draws.render, title="Missing Draws", icon="🧪", url_path="missing-draws"),
    st.Page(top100.render, title="Top 100", icon="📉", url_path="top-100"),
    st.Page(next_draw.render, title="Next Draw", icon="🔎", url_path="next-draw"),
    st.Page(highlow.render, title="High-Low", icon="🔁", url_path="high-low"),
    st.Page(weekly.render, title="Weekly Patterns", icon="🗓️", url_path="weekly"),
    st.Page(patterns.render, title="Patterns & Odds", icon="📊", url_path="patterns"),
    st.Page(coverage.render, title="Number Coverage", icon="🔢", url_path="coverage"),
    st.Page(clusters.render, title="Clusters", icon="🧩", url_path="clusters"),
    st.Page(graphs.render, title="Graphs", icon="📈", url_path="graphs"),
    st.Page(automl1.render, title="AutoML 1 · XGBoost", icon="🤖", url_path="automl-1"),
    st.Page(automl2.render, title="AutoML 2 · Blind test", icon="🔒", url_path="automl-2"),
    st.Page(automl3.render, title="AutoML 3 · Coverage ladder", icon="🪜", url_path="automl-3"),
    st.Page(automl4.render, title="AutoML 4 · 2025 blind", icon="🎯", url_path="automl-4"),
    st.Page(randomyear.render, title="One Year Random", icon="🎰", url_path="one-year-random"),
    st.Page(randomfull.render, title="Random Twin · Full", icon="👯", url_path="random-twin"),
    st.Page(models.render, title="Models", icon="🧪", url_path="models"),
    st.Page(tools.render, title="Tools", icon="🧰", url_path="tools"),
]

with st.sidebar:
    st.markdown("### Daily 3 Draw Ledger")
    st.caption("Michigan Lottery Daily 3 & Daily 4 history, refreshed hourly from lotteryusa.com.")
    if st.button("Check for new results now", width="stretch"):
        st.cache_data.clear()
        st.rerun()

st.navigation(pages, position="sidebar").run()

st.sidebar.caption("Every number has the same 1-in-1,000 chance on every draw. For entertainment only — "
                   "Michigan problem gambling helpline: 1-800-270-7117.")
