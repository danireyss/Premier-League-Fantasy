"""One player, opened from any table: the band histogram behind the xP.

    event = st.dataframe(shown, on_select="rerun", selection_mode="single-row", key="t")
    if (pid := selected_player(event, frame)) is not None: show_player(pid, gws)

`frame` is the frame `shown` was selected from, row for row, with `fpl_id`
still on it. Streamlit reports selected rows by their position in the data
passed in, not in the order the viewer has sorted the table into, so the two
only have to agree before display.
"""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

from flive import insight, queries

from ui.common import (
    eur,
    DIVERGING,
    PALETTE,
    _calibration,
    _league_projections,
    _players,
    _theme,
)

_INK = {"light": "#52514e", "dark": "#c3c2b7"}
_TEXT = {"light": "#1f1e1c", "dark": "#ecebe4"}

# The band table pays from -4 to +12, so zero is not the middle of it. Each arm
# of the diverging ramp is stretched over its own side: the red arm over -4..0,
# the blue arm over 0..12, with the neutral stop on 0 points.
_PTS_MIN, _PTS_MAX = -4, 12


def _pct_to_points(pct: float) -> float:
    return (pct - 50) / 50 * (-_PTS_MIN if pct < 50 else _PTS_MAX)


def points_scale(theme: str) -> alt.Scale:
    """Diverging colour scale over band points: negative red, positive blue."""
    stops, colours = DIVERGING[theme]
    return alt.Scale(
        domain=[_pct_to_points(p) for p in stops], range=colours, clamp=True,
        # RGB, as the profile matrix does: Vega's default HCL blend swings
        # through teal and brown between the near-neutral midpoint and a pole.
        interpolate="rgb",
    )


def weight_label(obs_weight: float | None) -> str:
    """The Projection table's "Player weight", as header text."""
    return f"player weight {(obs_weight or 0.0):.0%}"


def _breakdown(rows: pl.DataFrame) -> None:
    """rating_mu split into position level + fixture + player, averaged over
    the selected fixtures, and the start probability it is blended by."""
    need = ("rating_base", "r_context", "effect", "p_start")
    if any(c not in rows.columns for c in need) or rows["rating_base"].is_null().all():
        return
    base = float(rows["rating_base"].mean())
    ctx = float(rows["r_context"].mean())
    eff = float(rows["effect"].mean())
    st.markdown("**Where the rating comes from**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Position level", f"{base:.2f}",
              help="His position's usual rating, as a mix of a start and a "
                   "cameo, weighted by his chance of starting.")
    c2.metric("Fixture", f"{ctx:+.2f}", delta=f"{ctx:+.2f}", delta_color="normal",
              help="Opponent and venue: expected goals for and against, and home.")
    c3.metric("Player", f"{eff:+.2f}", delta=f"{eff:+.2f}", delta_color="normal",
              help="His own record against his position's level, shrunk by how "
                   "little a few matches say.")
    c4.metric("Starts, given he plays", f"{float(rows['p_start'].mean()):.0%}",
              help="Chance he plays 60+ minutes when he features. A cameo "
                   "rates near 6.6.")
    st.caption(f"{base:.2f} {ctx:+.2f} {eff:+.2f} = {base + ctx + eff:.2f} mean rating.")


def selected_player(event, frame, id_col: str = "fpl_id", key: str = "drilldown"):
    """The id on the row a single-row `st.dataframe` selection points at.

    Returns None when nothing is selected, and also when the selection is the
    same one already returned: a selection outlives the dialog it opened, so
    without this every later rerun of the page, a slider nudge included, would
    open the dialog again. Give each table on a page its own `key`.
    """
    try:
        rows = list(event.selection.rows)
    except AttributeError:
        try:
            rows = list((event or {}).get("selection", {}).get("rows", []))
        except AttributeError:
            rows = []
    memo = f"_selected_{key}"
    if not rows or frame is None:
        st.session_state.pop(memo, None)
        return None
    idx = rows[0]
    if idx >= len(frame) or id_col not in frame.columns:
        return None
    col = frame[id_col]
    value = col[idx] if isinstance(frame, pl.DataFrame) else col.iloc[idx]
    if value is None:
        return None
    value = int(value)
    if st.session_state.get(memo) == value:
        return None
    st.session_state[memo] = value
    return value


@st.cache_data(ttl=300, show_spinner=False)
def _player_rows(fpl_id: int, gws: tuple[int, ...]) -> pl.DataFrame:
    proj = _league_projections(gws)
    if proj.is_empty():
        return proj
    return proj.filter(pl.col("fpl_id") == fpl_id).sort(["gw", "kickoff_time"])


def _fixture_title(r: dict) -> str:
    return f"GW{r['gw']} · {r['opponent']} ({r['venue']})"


def _band_chart(bands: pl.DataFrame, theme: str, faceted: bool):
    ink = _INK[theme]
    order = bands["band_label"].unique(maintain_order=True).to_list()
    df = bands.with_columns(
        pl.when(pl.col("points") > 0)
        .then(pl.format("+{}", pl.col("points")))
        .otherwise(pl.col("points").cast(pl.Utf8))
        .alias("pts_label"),
    ).to_pandas()

    base = alt.Chart(df).encode(
        x=alt.X(
            "band_label:N", sort=order, title="Rating band",
            axis=alt.Axis(labelAngle=-50, labelColor=ink, titleColor=ink,
                          domain=False, ticks=False, labelFontSize=10,
                          labelOverlap=False),
        ),
        y=alt.Y(
            "prob:Q", title="Probability",
            axis=alt.Axis(format="%", grid=True, gridOpacity=0.18, gridColor=ink,
                          domain=False, ticks=False, labelColor=ink,
                          titleColor=ink, tickCount=4),
        ),
        tooltip=[
            alt.Tooltip("band_label:N", title="Band"),
            alt.Tooltip("points:Q", title="Points"),
            alt.Tooltip("prob:Q", title="Probability", format=".1%"),
        ],
    )
    bars = base.mark_bar(
        cornerRadiusTopLeft=3, cornerRadiusTopRight=3,
        stroke=ink, strokeOpacity=0.35, strokeWidth=0.5,
    ).encode(
        color=alt.Color("points:Q", scale=points_scale(theme), legend=None),
    )
    labels = base.mark_text(dy=-6, fontSize=9, color=_TEXT[theme]).encode(
        text="pts_label:N"
    )
    chart = alt.layer(bars, labels)
    if faceted:
        return chart.properties(width=300, height=170).facet(
            facet=alt.Facet("fixture:N", title=None, sort=alt.SortField("order"),
                            header=alt.Header(labelColor=ink, labelFontSize=12)),
            columns=2,
        )
    return chart.properties(height=230)


def _history_chart(hist: pl.DataFrame, theme: str):
    ink = _INK[theme]
    ax = dict(domain=False, ticks=False, labelColor=ink, titleColor=ink,
              grid=True, gridOpacity=0.18, gridColor=ink)
    base = alt.Chart(hist.to_pandas()).encode(
        x=alt.X("gw:O", title="Gameweek", axis=alt.Axis(labelAngle=0, **ax)),
        y=alt.Y("rating:Q", title="Sofascore",
                scale=alt.Scale(zero=False, padding=12), axis=alt.Axis(**ax)),
        tooltip=[
            alt.Tooltip("gw:O", title="GW"),
            alt.Tooltip("rating:Q", title="Rating", format=".1f"),
            *([alt.Tooltip("points:Q", title="Points")] if "points" in hist.columns else []),
        ],
    )
    colour = PALETTE[theme][0]
    return (
        alt.layer(
            base.mark_line(color=colour, strokeWidth=2),
            base.mark_point(color=colour, filled=True, size=50),
        ).properties(height=160)
    )


@st.dialog("Player", width="large")
def show_player(fpl_id: int, gws: list[int]) -> None:
    gws_t = tuple(sorted(int(g) for g in gws))
    theme = _theme()
    rows = _player_rows(int(fpl_id), gws_t) if gws_t else pl.DataFrame()

    if not rows.is_empty():
        head = rows.row(0, named=True)
    else:
        board = _players()
        hit = board.filter(pl.col("fpl_id") == fpl_id) if not board.is_empty() else board
        if hit.is_empty():
            st.info("No data for this player.")
            return
        head = hit.row(0, named=True)

    obs_n = int(head.get("obs_n") or 0)
    st.subheader(head.get("web_name") or str(fpl_id))
    price = head.get("price")
    own = head.get("selected_by_pct")
    st.caption(" · ".join(x for x in (
        head.get("team_name"),
        head.get("position"),
        eur(price),
        f"Owner: {queries.owner_label(head.get('owner'), price)}" if price is not None else None,
        f"{own:.1f}% owned" if own is not None else None,
        weight_label(head.get("obs_weight")),
        f"{obs_n} rating{'s' if obs_n != 1 else ''} recorded",
    ) if x))

    if rows.is_empty():
        st.info("No fixture for this player in the selected gameweeks.")
    else:
        p10 = 1.0 - float((1.0 - rows["p_excellent"]).product())
        pneg = 1.0 - float((1.0 - rows["p_negative"]).product())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("xP", f"{rows['xp'].sum():.2f}")
        m2.metric("Mean rating", f"{rows['rating_mu'].mean():.2f}")
        m3.metric("P(10+)", f"{p10:.0%}")
        m4.metric("P(negative)", f"{pneg:.0%}")
        _breakdown(rows)

        bands = insight.player_band_distribution(rows, int(fpl_id))
        if not bands.is_empty():
            n_fix = bands["fixture_id"].n_unique() if "fixture_id" in bands.columns else 1
            faceted = n_fix > 1
            if faceted:
                titles = {
                    r["fixture_id"]: (i, _fixture_title(r))
                    for i, r in enumerate(rows.iter_rows(named=True))
                }
                bands = bands.with_columns(
                    pl.col("fixture_id").replace_strict(
                        {k: v[1] for k, v in titles.items()}, return_dtype=pl.Utf8
                    ).alias("fixture"),
                    pl.col("fixture_id").replace_strict(
                        {k: v[0] for k, v in titles.items()}, return_dtype=pl.Int32
                    ).alias("order"),
                )
            st.altair_chart(_band_chart(bands, theme, faceted), width="stretch")
            st.caption(
                "The distribution the xP is averaged over, starts and cameos "
                "combined. Bands are 0.2 wide, so a projection near an edge is "
                "close to a coin-flip between two payouts."
            )

        st.dataframe(
            rows.select(
                pl.col("gw").alias("GW"),
                pl.col("opponent").alias("Opponent"),
                pl.col("venue").alias("Venue"),
                pl.col("xmins").round(0).alias("xMins"),
                pl.col("rating_mu").round(2).alias("Rating"),
                pl.col("xp").round(2).alias("xP"),
            ),
            hide_index=True, width="stretch",
        )

    recorded = _calibration()
    if not recorded.is_empty() and "rating" in recorded.columns:
        hist = (
            recorded.filter((pl.col("fpl_id") == fpl_id) & pl.col("rating").is_not_null())
            .sort("gw")
        )
        if not hist.is_empty():
            st.markdown("**Recorded ratings**")
            st.altair_chart(_history_chart(hist, theme), width="stretch")
