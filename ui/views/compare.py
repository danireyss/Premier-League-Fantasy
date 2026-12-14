"""Two to four players side by side."""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

from flive import queries

from ui.common import (
    eur,
    COMPARE_PALETTE,
    MAX_COMPARE,
    METRIC_KEY,
    _compare,
    _players,
    _slots,
    _theme,
    ink as _ink,
)

pool = _players()
if pool.is_empty():
    st.info(
        "No player data yet. The slow loop writes this on its first tick — "
        "start the ingest daemon with `uv run flive-ingest`."
    )
else:
    c1, c2 = st.columns([6.5, 2])
    with c2:
        cmp_basis = st.radio(
            "Basis", ["Totals", "Per 90"], horizontal=True, key="cmp_basis"
        )

    # The same pool the Players tab ranks against, so a player reads the
    # same percentile on both. This was a slider, honestly labelled — but
    # an honest label does not stop two tabs disagreeing about a number
    # that has one right answer.
    pool_min = queries.peer_pool_minutes(pool)
    cmp_per90 = cmp_basis == "Per 90"
    board = _compare(pool_min, cmp_per90, METRIC_KEY)
    options = {
        f"{r['web_name']} · {r['team_name']} ({r['position']})": r["fpl_id"]
        for r in board.iter_rows(named=True)
    }
    with c1:
        picked = st.multiselect(
            "Players",
            list(options),
            max_selections=MAX_COMPARE,
            placeholder="Pick two to four players…",
        )

    if len(picked) < 2:
        st.info("Pick at least two players to compare.")
    else:
        ids = [options[label] for label in picked]
        slots = _slots(ids)
        rows = {
            label: board.filter(pl.col("fpl_id") == options[label]).row(0, named=True)
            for label in picked
        }
        # Short names for the chart; the full label stays on the cards.
        # Two players can share a web_name, and the table below keys its
        # columns by this name: an undisambiguated pair collapsed into one
        # column, which then took two values per metric and threw a
        # ShapeError against the metric list. The club separates them.
        bare = [label.split(" · ")[0] for label in picked]
        short = {
            label: (
                f"{name} · {rows[label]['team_name']}"
                if bare.count(name) > 1
                else name
            )
            for label, name in zip(picked, bare)
        }
        order = list(short.values())

        theme = _theme()
        colors = [COMPARE_PALETTE[theme][slots[options[label]]] for label in picked]
        ink = _ink()

        sfx = " /90" if cmp_per90 else ""

        cards = st.columns(len(picked))
        for col, label in zip(cards, picked):
            r = rows[label]
            with col:
                st.markdown(
                    f"<span style='color:{colors[picked.index(label)]};"
                    f"font-size:1.6rem;line-height:0'>●</span> "
                    f"**{r['web_name']}**  \n"
                    f"{r['team_name']} · {r['position']} · {eur(r.get('price'))}",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"{r['minutes']:,} min · {r['total_points']} pts · "
                    f"{r['selected_by_pct']:.1f}% owned"
                )

        thin = [label for label in picked if rows[label]["minutes"] < pool_min]
        if thin:
            st.caption(
                f"Unranked (under {pool_min} minutes): "
                + ", ".join(short[label] for label in thin)
                + ". The bars leave them out; their raw numbers are in the table."
            )

        # --- percentile profile -------------------------------------------
        plot = pl.DataFrame(
            [
                {
                    "player": short[label],
                    "stat": stat,
                    "pct": rows[label][f"p_{queries.COMPARE_STATS[stat][0]}"],
                    "value": rows[label][f"v_{queries.COMPARE_STATS[stat][0]}"],
                }
                for stat in queries.PROFILE_STATS
                for label in picked
            ],
            schema={"player": pl.Utf8, "stat": pl.Utf8, "pct": pl.Float64, "value": pl.Float64},
        ).drop_nulls("pct")

        if plot.is_empty():
            st.caption(
                f"None of these players has the {pool_min} minutes needed for a "
                "ranking, so there are no bars. Read the table instead."
            )
        else:
            pdf = plot.to_pandas()
            # A fixed row height keeps the chart the same size whether two
            # players or four are on it; the bars thin out instead. Letting
            # Vega size the rows from the bar count collapsed the plot to
            # 90px for two players and it silently dropped every other
            # metric label.
            ranked_n = plot["player"].n_unique()
            row_h = 46
            bar_h = min(16, int(34 / ranked_n))
            ax = dict(
                grid=True, gridOpacity=0.18, gridColor=ink, tickCount=5,
                domain=False, ticks=False, labelColor=ink, titleColor=ink,
                labelFontSize=11, titleFontSize=12, titlePadding=8,
            )
            scale = alt.Scale(domain=order, range=colors)
            base = alt.Chart(pdf).encode(
                y=alt.Y(
                    "stat:N",
                    sort=queries.PROFILE_STATS,
                    title=None,
                    axis=alt.Axis(
                        domain=False, ticks=False, labelColor=ink,
                        labelFontSize=11, labelPadding=8, labelLimit=200,
                    ),
                ),
                yOffset=alt.YOffset("player:N", sort=order),
                x=alt.X(
                    "pct:Q",
                    title="Percentile among positional peers",
                    scale=alt.Scale(domain=[0, 100]),
                    axis=alt.Axis(**ax),
                ),
            )
            # An explicit bar height rather than a full offset band: the
            # slack becomes the surface gap that separates one player's bar
            # from the next, without drawing a border around either.
            bars = base.mark_bar(cornerRadiusEnd=4, height=bar_h).encode(
                color=alt.Color(
                    "player:N",
                    title=None,
                    scale=scale,
                    sort=order,
                    legend=alt.Legend(
                        labelColor=ink, orient="top", symbolStrokeWidth=0, symbolType="square"
                    ),
                ),
                tooltip=[
                    alt.Tooltip("player:N", title="Player"),
                    alt.Tooltip("stat:N", title="Metric"),
                    alt.Tooltip("value:Q", title=f"Value{sfx}", format=".2f"),
                    alt.Tooltip("pct:Q", title="Percentile", format=".0f"),
                ],
            )
            # Name the bars once, on the top group only. Identity then does
            # not rest on colour alone, and 28 labels do not fight the axis.
            names = (
                base.transform_filter(alt.datum.stat == queries.PROFILE_STATS[0])
                .mark_text(align="left", dx=6, fontSize=10, color=ink)
                .encode(text="player:N")
            )
            st.altair_chart(
                (bars + names)
                .properties(
                    height=row_h * len(queries.PROFILE_STATS),
                    padding={"right": 80, "top": 5},
                )
                .configure_view(strokeOpacity=0),
                width="stretch",
            )
            # ICT is left off the bars: it is the sum of Influence, Creativity
            # and Threat, so it would count the same performance twice.
            st.caption(
                f"Percentiles against players in the same position with "
                f"{pool_min}+ minutes"
                + (", on a per-90 basis" if cmp_per90 else "")
                + ". Longer bar, better than more peers."
            )

        # --- the numbers ---------------------------------------------------
        table = {"Metric": [], **{short[label]: [] for label in picked}}
        if len(picked) == 2:
            table["Δ"] = []
        for stat, (column, scalable) in queries.COMPARE_STATS.items():
            table["Metric"].append(stat + (" /90" if cmp_per90 and scalable else ""))
            vals = [rows[label][f"v_{column}"] for label in picked]
            for label, value in zip(picked, vals):
                table[short[label]].append(value)
            if len(picked) == 2:
                both = vals[0] is not None and vals[1] is not None
                table["Δ"].append(vals[0] - vals[1] if both else None)

        st.dataframe(
            pl.DataFrame(table).with_columns(
                pl.col(pl.Float64).round(2)
            ),
            hide_index=True,
            width="stretch",
        )
        if len(picked) == 2:
            st.caption(f"Δ is {short[picked[0]]} minus {short[picked[1]]}.")
