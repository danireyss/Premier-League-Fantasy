"""Live match analysis dashboard.

    uv run streamlit run app.py

This app only reads. The ingest daemon is a separate process — start it first
or every panel here will be empty.

This file is the entry point and nothing else: it sets up the page, draws the
sidebar every page shares, and hands over to `st.navigation`. Each page lives
in `ui/views/`, shared reads and palettes in `ui/common.py`. Unlike `st.tabs`,
which ran every tab's code on every interaction, only the page on screen runs.
"""

from __future__ import annotations

import streamlit as st

from flive import queries

st.set_page_config(
    page_title="BeManager Lab", page_icon=":material/sports_soccer:", layout="wide"
)

VIEWS = "ui/views"

pages = {
    "This week": [
        st.Page(f"{VIEWS}/home.py", title="This Gameweek", icon=":material/home:", default=True),
        st.Page(f"{VIEWS}/my_team.py", title="My Team", icon=":material/shield:"),
    ],
    "Plan": [
        st.Page(f"{VIEWS}/projection.py", title="Projection", icon=":material/insights:"),
        st.Page(f"{VIEWS}/players.py", title="Players", icon=":material/groups:"),
        st.Page(f"{VIEWS}/compare.py", title="Compare", icon=":material/compare_arrows:"),
        st.Page(f"{VIEWS}/fixtures.py", title="Fixtures", icon=":material/calendar_month:"),
        st.Page(f"{VIEWS}/prices.py", title="Prices", icon=":material/trending_up:"),
        st.Page(f"{VIEWS}/rivals.py", title="Rivals", icon=":material/account_balance_wallet:"),
    ],
    "Live": [
        st.Page(f"{VIEWS}/matches.py", title="Matches", icon=":material/sports_soccer:"),
        st.Page(f"{VIEWS}/fantasy.py", title="Fantasy", icon=":material/scoreboard:"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.subheader("Settings")
    # Keyed so the live pages can read it from session state: the sidebar is
    # drawn before the page runs, so the value is always set by then.
    window = st.slider("Momentum window (minutes)", 5, 45, 15, step=5, key="window")
    st.caption(
        "Momentum compares each player's current totals against their totals "
        f"{window} minutes ago."
    )
    st.divider()
    counts = queries.coverage()
    if not any(counts.values()):
        st.warning("No data yet. Start the ingest daemon with `uv run flive-ingest`.")
    # Diagnostics, not something a manager reads every visit.
    with st.expander("Data status"):
        for table, n in counts.items():
            st.text(f"{n:>10,}  {table}")

nav.run()
