"""Season totals, the xG/xA scatter and positional profiles — all from the
league's own Mister match lines (Sofascore stats, Mister rating and points)."""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

from flive import queries

from ui.common import (
    OUTFIELD,
    PALETTE,
    _gameweeks,
    _labels,
    _name_match,
    _theme,
    ink,
    surface,
)
from ui.drilldown import selected_player, show_player
from ui.profiles import MISTER_KEY, _mister_players, _profile_section, profile_notes

pb = _mister_players(MISTER_KEY)
if pb.is_empty():
    st.info(
        "No player data yet. The slow loop writes this on its first tick — "
        "start the ingest daemon with `uv run flive-ingest`."
    )
else:
    # Filters in one row above the chart.
    # What buying him costs: his release clause if a manager owns him, his
    # market value if he is free.
    pb = pb.with_columns(
        pl.when(pl.col("owner").is_not_null() & pl.col("clause_m").is_not_null())
        .then(pl.col("clause_m"))
        .otherwise(pl.col("price"))
        .alias("buy_cost")
    )
    f1, f2, f3, f5, f4 = st.columns([2, 2, 2, 2, 1.4])
    with f1:
        pos = st.multiselect(
            "Position", ["GKP", "DEF", "MID", "FWD"], default=["DEF", "MID", "FWD"]
        )
    with f2:
        teams = st.multiselect(
            "Team", sorted(pb["team_name"].drop_nulls().unique().to_list())
        )
    with f3:
        max_min = int(pb["minutes"].max() or 0)
        min_minutes = st.slider(
            "Minimum minutes",
            0,
            max(max_min, 1),
            min(90, max_min),
            help=(
                "Sofascore minutes from the Mister match lines. Hides players "
                "below the bar. It does not change anybody's "
                "percentile — those are always against the same pool of "
                f"regulars ({queries.peer_pool_minutes(pb)}+ minutes)."
            ),
        )
    with f5:
        # Uneven steps: most players cost under €30M, a few clauses run to
        # hundreds, and a linear slider made the cheap end impossible to hit.
        steps = [0, 1, 2, 3, 5, 7.5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, "Any"]
        cost_lo, cost_hi = st.select_slider(
            "Cost €M", steps, value=(0, "Any"),
            format_func=lambda v: v if v == "Any" else f"€{v:g}M",
            help=(
                "What buying him would cost you: his release clause if another "
                "manager owns him, his market value if he is free."
            ),
        )
    with f4:
        basis = st.radio("Basis", ["Totals", "Per 90"], horizontal=True)

    view = pb.filter(pl.col("minutes") >= min_minutes)
    if pos:
        view = view.filter(pl.col("position").is_in(pos))
    if teams:
        view = view.filter(pl.col("team_name").is_in(teams))
    if cost_lo != 0 or cost_hi != "Any":
        lo = 0.0 if cost_lo == "Any" else float(cost_lo)
        cost_ok = pl.col("buy_cost") >= lo
        if cost_hi != "Any":
            cost_ok = cost_ok & (pl.col("buy_cost") <= float(cost_hi))
        view = view.filter(cost_ok.fill_null(False))

    s1, s2 = st.columns([6, 1.4], vertical_alignment="bottom")
    with s1:
        search = st.text_input("Search player", placeholder="surname…")
    with s2, st.popover("How to read this", width="stretch"):
        st.markdown(
            "Every number here is from the league's Mister match lines: "
            "Sofascore's per-match stats plus the Mister rating and points. "
            "**Avg rating** is the mean Mister rating · **Pts/G** Mister "
            "points per match played · **xG / xA** Sofascore expected goals "
            "and assists · **Pass %**, **Duel %** success rates over the "
            "season. Percentiles rank each player within his Mister position "
            "against regulars only."
        )
        profile_notes()
    if search:
        view = view.filter(_name_match(search))

    if view.is_empty():
        st.warning("No players match those filters.")
    else:
        per90 = basis == "Per 90"
        sfx = " /90" if per90 else ""

        def stat(name: str) -> pl.Expr:
            """A summed Mister counter, per 90 when the basis asks for it —
            only from a full match up, as the profiles do."""
            if not per90:
                return pl.col(name)
            return (
                pl.when(pl.col("minutes") >= 90)
                .then(pl.col(name) / (pl.col("minutes") / 90))
                .otherwise(None)
            )

        view = view.sort("points", descending=True, nulls_last=True)
        shown_n = min(view.height, 200)
        st.caption(
            f"{view.height} players match"
            + (f", showing the top {shown_n} by Mister points" if view.height > shown_n else "")
            + "."
        )

        table = view.select(
            pl.col("web_name").alias("Player"),
            pl.col("team_name").alias("Team"),
            pl.col("position").alias("Pos"),
            pl.col("price").alias("€M"),
            pl.col("buy_cost").round(1).alias("Cost €M"),
            queries.owner_expr(),
            pl.col("matches").alias("Matches"),
            pl.col("minutes").cast(pl.Int64).alias("Min"),
            pl.col("rating").round(2).alias("Avg rating"),
            stat("points").round(1).alias(f"Pts{sfx}"),
            pl.col("ppg").round(2).alias("Pts/G"),
            stat("ss_goals").round(2).alias(f"G{sfx}"),
            stat("ss_goalAssist").round(2).alias(f"A{sfx}"),
            stat("ss_expectedGoals").round(2).alias(f"xG{sfx}"),
            stat("ss_expectedAssists").round(2).alias(f"xA{sfx}"),
            stat("ss_keyPass").round(2).alias(f"Key passes{sfx}"),
            pl.col("pass_pct").round(1).alias("Pass %"),
            stat("ss_wonContest").round(2).alias(f"Dribbles{sfx}"),
            stat("ss_totalTackle").round(2).alias(f"Tackles{sfx}"),
            stat("ss_interceptionWon").round(2).alias(f"Int{sfx}"),
            pl.col("duel_pct").round(1).alias("Duel %"),
        )

        chart_data = view.filter(
            pl.col("position").is_in(OUTFIELD) & (pl.col("minutes") > 0)
        )
        if chart_data.height >= 2:
            chart_plot = chart_data.select(
                pl.col("web_name").alias("player"),
                pl.col("team_name").alias("team"),
                pl.col("position").alias("pos"),
                stat("ss_expectedGoals").alias("x"),
                stat("ss_expectedAssists").alias("y"),
                pl.col("minutes").alias("mins"),
                pl.col("rating").alias("rating"),
            ).drop_nulls(["x", "y"])
            plot = chart_plot.to_pandas()

            colors = PALETTE[_theme()]
            ink_c, ring = ink(), surface()

            # Recessive axes: faint grid, few ticks, no domain rule.
            ax = dict(
                grid=True, gridOpacity=0.18, gridColor=ink_c, tickCount=7,
                domain=False, ticks=False, labelColor=ink_c, titleColor=ink_c,
                labelFontSize=11, titleFontSize=12, titlePadding=8,
            )
            # The surface ring keeps overlapping markers separable — the
            # bottom-left is dense by nature, since most players create little.
            pts = alt.Chart(plot).mark_circle(
                size=110, opacity=0.8, stroke=ring, strokeWidth=1.5
            ).encode(
                x=alt.X("x:Q", title=f"Expected goals{sfx}", axis=alt.Axis(**ax)),
                y=alt.Y("y:Q", title=f"Expected assists{sfx}", axis=alt.Axis(**ax)),
                color=alt.Color(
                    "pos:N",
                    title="Position",
                    scale=alt.Scale(domain=OUTFIELD, range=colors),
                    legend=alt.Legend(labelColor=ink_c, titleColor=ink_c, symbolStrokeWidth=0),
                ),
                tooltip=[
                    alt.Tooltip("player:N", title="Player"),
                    alt.Tooltip("team:N", title="Team"),
                    alt.Tooltip("pos:N", title="Pos"),
                    alt.Tooltip("x:Q", title=f"xG{sfx}", format=".2f"),
                    alt.Tooltip("y:Q", title=f"xA{sfx}", format=".2f"),
                    alt.Tooltip("rating:Q", title="Avg rating", format=".2f"),
                    alt.Tooltip("mins:Q", title="Minutes"),
                ],
            )
            # Name only the standouts; every point labelled is unreadable.
            labels = (
                alt.Chart(_labels(chart_plot).to_pandas())
                .mark_text(align="left", dx=9, dy=-5, fontSize=11, color=ink_c)
                .encode(x="x:Q", y="y:Q", text="player:N")
            )
            st.altair_chart(
                (pts + labels)
                .properties(height=380, padding={"right": 70, "top": 5})
                .configure_view(strokeOpacity=0),
                width="stretch",
            )
            st.caption(
                "Outfield players' Sofascore expected goals against expected "
                "assists — "
                "further right scores more, higher up creates more. Standouts "
                "are named."
            )

        # --- position profiles -----------------------------------------
        pool_minutes = queries.peer_pool_minutes(pb)
        _profile_section("MID", view, pool_minutes, per90, sfx, rank=True)
        _profile_section("DEF", view, pool_minutes, per90, sfx, rank=True)
        _profile_section("FWD", view, pool_minutes, per90, sfx, rank=True)

        st.caption("Select a row to open the player's next-gameweek rating breakdown.")
        event = st.dataframe(
            table.head(200), hide_index=True, width="stretch",
            on_select="rerun", selection_mode="single-row", key="players_table",
            column_config={
                "€M": st.column_config.NumberColumn(
                    "€M", format="€%.1fM",
                    help="Mister market value. Blank: Mister does not list him.",
                ),
                "Min": st.column_config.NumberColumn(help="Sofascore minutes played."),
                "Avg rating": st.column_config.NumberColumn(help="Mean Mister rating."),
                f"Pts{sfx}": st.column_config.NumberColumn(help="Mister points."),
                "Pts/G": st.column_config.NumberColumn(help="Mister points per match played."),
                f"A{sfx}": st.column_config.NumberColumn(help="Assists (Sofascore)."),
                f"xG{sfx}": st.column_config.NumberColumn(help="Sofascore expected goals."),
                f"xA{sfx}": st.column_config.NumberColumn(help="Sofascore expected assists."),
                "Pass %": st.column_config.NumberColumn(help="Accurate passes / passes."),
                f"Dribbles{sfx}": st.column_config.NumberColumn(help="Successful dribbles."),
                f"Int{sfx}": st.column_config.NumberColumn(help="Interceptions."),
                "Duel %": st.column_config.NumberColumn(help="Duels won / duels contested."),
            },
        )
        # `table` is a row-for-row select over `view`, so the same head(200)
        # of `view` maps a selected position back to its player. This page
        # has no gameweek picker, so the drill-down looks at the next one.
        next_gw = _gameweeks()[:1]
        if next_gw and (
            pid := selected_player(event, view.head(200), key="players_drill")
        ) is not None:
            show_player(pid, next_gw)
