"""Live gameweek scoring."""

from __future__ import annotations

import polars as pl
import streamlit as st

from ui.common import (
    REFRESH,
    _fantasy,
    _kickoff_note,
)

# Set by the slider in app.py's sidebar, which renders before any page.
window: int = st.session_state.get("window", 15)

@st.fragment(run_every=REFRESH * 2)
def fantasy_panel() -> None:
    board = _fantasy(window)
    if board.is_empty():
        # This board is live gameweek scoring, so unlike the Matches tab
        # there is no standing-in for it — season totals are a different
        # question and the Players tab already answers it. Say when it
        # will fill and point at what does work now.
        st.info(
            "This board shows live gameweek scoring, so it fills once a "
            "gameweek is under way. " + _kickoff_note()
        )
        st.caption(
            "In the meantime: **Players** has season totals, **Projection** "
            "has expected points for the fixtures ahead."
        )
        return

    if "bonus_final" in board.columns and not board["bonus_final"].fill_null(False).any():
        st.warning(
            "Bonus points are provisional. BPS moves during matches and "
            "only settles afterwards, so these totals will change."
        )

    cols = [
        pl.col("web_name").alias("Player"),
        pl.col("team_name").alias("Team"),
        pl.col("position").alias("Pos"),
        pl.col("price").round(1).alias("€M"),
        pl.col("total_points").alias("Pts"),
        pl.col("bps").alias("BPS"),
        pl.col("minutes").alias("Min"),
        pl.col("xgi").round(2).alias("xGI"),
        pl.col("selected_by_pct").alias("Owned %"),
    ]
    if "d_xgi" in board.columns:
        cols.insert(-1, pl.col("d_xgi").round(3).alias(f"xGI +{window}m"))

    st.dataframe(
        board.filter(pl.col("minutes") > 0).select(cols).head(50),
        hide_index=True,
        width="stretch",
        column_config={"€M": st.column_config.NumberColumn(
            "€M", format="€%.1fM", help="Mister market value; blank if Mister does not list him.")},
    )

fantasy_panel()
