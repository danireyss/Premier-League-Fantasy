"""Live scores, xG timelines and momentum."""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

from flive import queries

from ui.common import (
    REFRESH,
    _kickoff_note,
    _live_fixtures,
    _momentum,
    _next_fixtures,
    _results,
    _timeline,
)

# Set by the slider in app.py's sidebar, which renders before any page.
window: int = st.session_state.get("window", 15)

@st.fragment(run_every=REFRESH)
def live_panel() -> None:
    fx = _live_fixtures()
    if fx.is_empty():
        # The live loop writes only while a match is in progress, so
        # between gameweeks these tables are empty and stay that way for
        # days. The schedule is what there is to show, and it is not
        # nothing: results just played, and what is coming.
        st.info(
            "Nothing has been in play since the daemon started, so there "
            "are no live snapshots yet. " + _kickoff_note()
        )
        results, ahead = _results(10), _next_fixtures(10)
        if results.is_empty() and ahead.is_empty():
            st.caption(
                "No fixture list either — the slow loop writes it on its "
                "first tick."
            )
            return
        left, right = st.columns(2)
        with left:
            st.subheader("Latest results")
            if results.is_empty():
                st.caption("Nothing played yet this season.")
            else:
                st.dataframe(
                    results.select(
                        pl.col("gw").alias("GW"),
                        pl.col("home_name").alias("Home"),
                        pl.col("home_score").alias("H"),
                        pl.col("away_score").alias("A"),
                        pl.col("away_name").alias("Away"),
                    ),
                    hide_index=True,
                    width="stretch",
                )
        with right:
            st.subheader("Coming up")
            if ahead.is_empty():
                st.caption("No fixtures scheduled.")
            else:
                st.dataframe(
                    ahead.select(
                        pl.col("gw").alias("GW"),
                        pl.col("kickoff_time").dt.strftime("%a %d %b %H:%M").alias("Kickoff"),
                        pl.col("home_name").alias("Home"),
                        pl.col("away_name").alias("Away"),
                        # Not "H diff" — this table sits beside one whose
                        # H and A columns hold scores, where "diff" reads
                        # as goal difference.
                        pl.col("home_difficulty").alias("Home FDR"),
                        pl.col("away_difficulty").alias("Away FDR"),
                    ),
                    hide_index=True,
                    width="stretch",
                )
        st.caption(
            "**FDR** is FPL's fixture difficulty for that side, 1 easiest to 5; "
            "venue makes the two differ. Expected points are on Projection."
        )
        return

    in_play = fx.filter(pl.col("state").is_in(queries.LIVE_STATES))
    shown = in_play if not in_play.is_empty() else fx.head(10)

    if in_play.is_empty():
        st.caption("Nothing in play. Showing the ten most recent fixtures.")

    st.dataframe(
        shown.select(
            pl.col("home_name").alias("Home"),
            pl.col("home_score").alias("H"),
            pl.col("away_score").alias("A"),
            pl.col("away_name").alias("Away"),
            pl.col("minute").alias("Min"),
            pl.col("state").alias("State"),
            pl.col("home_xg").round(2).alias("Home xG"),
            pl.col("away_xg").round(2).alias("Away xG"),
            pl.col("xg_diff").round(2).alias("xG diff"),
        ),
        hide_index=True,
        width="stretch",
    )

    labels = {
        f"{r['home_name']} v {r['away_name']}": r["fixture_id"]
        for r in shown.iter_rows(named=True)
    }
    choice = st.selectbox("Inspect a fixture", list(labels), key="fixture_choice")
    fixture_id = labels[choice]

    left, right = st.columns([3, 2])

    with left:
        tl = _timeline(fixture_id)
        if tl.height < 2:
            st.caption("Not enough snapshots yet to draw a timeline.")
        else:
            long = tl.select("minute", "home_xg", "away_xg").unpivot(
                index="minute", variable_name="side", value_name="xg"
            )
            # Step interpolation, not linear: xG only moves when a shot is
            # processed, so a smooth line would imply chances that never happened.
            chart = (
                alt.Chart(long.to_pandas())
                .mark_line(interpolate="step-after", strokeWidth=2)
                .encode(
                    x=alt.X("minute:Q", title="Minute"),
                    y=alt.Y("xg:Q", title="Cumulative xG"),
                    color=alt.Color("side:N", title=None),
                )
                .properties(height=280)
            )
            st.altair_chart(chart, width="stretch")
            st.caption("Cumulative expected goals for each side; each step is a shot.")

    with right:
        mo = _momentum(window)
        if mo.is_empty():
            st.caption("No player snapshots in the window.")
        else:
            movers = mo.filter(pl.col("fixture_id") == fixture_id).head(10)
            if movers.is_empty():
                st.caption("No players from this fixture in the window.")
            else:
                st.dataframe(
                    movers.select(
                        pl.col("web_name").alias("Player"),
                        pl.col("d_xgi").round(3).alias(f"xGI +{window}m"),
                        pl.col("d_bps").alias("BPS"),
                        pl.col("xgi").round(2).alias("xGI total"),
                    ),
                    hide_index=True,
                    width="stretch",
                )

live_panel()
