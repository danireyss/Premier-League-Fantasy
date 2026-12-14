"""Fixture ticker: every club's next run of gameweeks, easiest first."""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

from flive import insight

from ui.common import DARK_INK_FLIP, DIVERGING, _theme, ink as theme_ink

_BLANK = {"light": "#f0efec", "dark": "#262624"}


@st.cache_data(ttl=300, show_spinner=False)
def _ticker(n_gws: int) -> pl.DataFrame:
    return insight.fixture_ticker_long(n_gws)


n_gws = st.slider("Gameweeks ahead", 3, 8, 6, key="fixtures_n")
long = _ticker(int(n_gws))

if long.is_empty():
    st.info(
        "No fixture list yet. The slow loop writes it on its first tick — "
        "start the ingest daemon with `uv run flive-ingest`."
    )
else:
    theme = _theme()
    ink = theme_ink()
    measure = long["measure"][0]

    # Centre and half-width of the scale. xGD is centred on an even fixture and
    # stretched to the largest value on screen; FDR is FPL's fixed 1-5.
    if measure == insight.MEASURE_FDR:
        mid, half = 3.0, 2.0
    else:
        mid = 0.0
        half = max(float(long["difficulty"].abs().max() or 0.0), 0.5)

    # DIVERGING runs red (0) to blue (100). Hard is red, so a percent goes down
    # as difficulty goes up; the domain is listed ascending, colours reversed.
    stops, colours = DIVERGING[theme]
    scale = alt.Scale(
        domain=[mid + (50 - p) / 50 * half for p in reversed(stops)],
        range=list(reversed(colours)),
        clamp=True,
        # RGB, as the profile matrix does: Vega's default HCL blend swings
        # through teal and brown between the near-neutral midpoint and a pole.
        interpolate="rgb",
    )

    order = (
        long.group_by("club")
        .agg(pl.col("difficulty").mean().alias("avg"))
        .sort("avg", nulls_last=True)["club"]
        .to_list()
    )
    cells = long.with_columns(
        pl.col("label").fill_null("—").str.replace_all(", ", "\n").alias("text"),
        (50 - 50 * (pl.col("difficulty") - mid) / half).clip(0, 100).alias("pct"),
        (pl.col("n_fixtures") == 0).alias("blank"),
        (pl.col("n_fixtures") > 1).alias("double"),
        pl.format("GW{}", pl.col("gw")).alias("gw_label"),
    )
    gw_order = [f"GW{g}" for g in sorted(cells["gw"].unique().to_list())]
    df = cells.to_pandas()

    base = alt.Chart(df).encode(
        x=alt.X(
            "gw_label:N", sort=gw_order, title=None,
            axis=alt.Axis(orient="top", labelAngle=0, domain=False, ticks=False,
                          labelColor=ink, labelFontSize=12, labelPadding=6),
        ),
        y=alt.Y(
            "club:N", sort=order, title=None,
            axis=alt.Axis(domain=False, ticks=False, labelColor=ink,
                          labelFontSize=12, labelPadding=8, labelLimit=160,
                          labelOverlap=False),
        ),
        tooltip=[
            alt.Tooltip("club:N", title="Club"),
            alt.Tooltip("gw:O", title="GW"),
            alt.Tooltip("label:N", title="Fixture"),
            alt.Tooltip("difficulty:Q", title="Difficulty", format=".2f"),
            alt.Tooltip("fdr:Q", title="FPL FDR", format=".1f"),
            alt.Tooltip("n_fixtures:Q", title="Fixtures"),
        ],
    )
    # A double gets an ink outline on top of its two-line label.
    played = base.transform_filter("!datum.blank").mark_rect(
        cornerRadius=3, stroke=ink,
    ).encode(
        color=alt.Color("difficulty:Q", scale=scale, legend=None),
        strokeWidth=alt.condition("datum.double", alt.value(2.5), alt.value(0)),
    )
    blanks = base.transform_filter("datum.blank").mark_rect(
        cornerRadius=3, fill=_BLANK[theme], stroke=ink, strokeOpacity=0.5,
        strokeDash=[3, 3], strokeWidth=1,
    )
    # Light keeps one ink throughout. Dark flips to dark ink at the bright
    # poles, while a blank sits on dark grey and keeps light ink.
    text_colour = alt.value("#0b0b0b")
    if theme == "dark":
        text_colour = alt.condition(
            f"!datum.blank && (datum.pct < {DARK_INK_FLIP[0]} || datum.pct > {DARK_INK_FLIP[1]})",
            alt.value("#0b0b0b"),
            alt.value("#ffffff"),
        )
    labels = base.mark_text(fontSize=10, lineBreak="\n", lineHeight=12).encode(
        text="text:N",
        color=text_colour,
    )

    st.altair_chart(
        alt.layer(played, blanks, labels).properties(
            width=alt.Step(104), height=alt.Step(34)
        ),
    )

    if measure == insight.MEASURE_FDR:
        st.caption(
            "Colour is FPL's 1–5 difficulty: blue easy, red hard, grey a 3. "
            "Outlined cells are doubles; dashed grey cells are blanks."
        )
    else:
        st.caption(
            "Colour is expected goal difference against, from the same club "
            "ratings the projection uses: blue a favourable scoreline, red a "
            "hard one, grey even. Outlined cells are doubles; dashed grey "
            "cells are blanks."
        )
