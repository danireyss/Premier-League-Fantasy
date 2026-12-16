"""Positional percentile profiles from the league's own match lines: the
matrix and the side-by-side ranking.

Every number here comes from Mister — Sofascore's per-match stats, the Mister
rating and Mister points — never from FPL.
"""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

from flive import queries
from ui.common import (
    DARK_INK_FLIP,
    DIVERGING,
    MATRIX_ROWS,
    PALETTE,
    RANK_ROWS,
    _theme,
)
from ui.common import ink as _ink, surface as _surface


# Keyed on the metric set for the reason ui.common.METRIC_KEY gives: Streamlit
# cannot see a module constant, so a board cached under an older registry would
# come back short of a column the profile asks for.
MISTER_KEY = ",".join(queries.MISTER_STATS) + "|" + ",".join(
    f"{pos}:{','.join(profile)}"
    for pos, profile in sorted(queries.MISTER_PROFILES.items())
)


@st.cache_data(ttl=300, show_spinner=False)
def _mister_players(metrics: str = MISTER_KEY) -> pl.DataFrame:
    return queries.mister_board()


@st.cache_data(ttl=300, show_spinner=False)
def _mister_compare(
    min_minutes: int, per_90: bool, metrics: str = MISTER_KEY
) -> pl.DataFrame:
    return queries.mister_compare_board(min_minutes, per_90, _mister_players(metrics))


@st.cache_data(ttl=300, show_spinner=False)
def _mister_scores(
    position: str, min_minutes: int, per_90: bool, metrics: str = MISTER_KEY
) -> pl.DataFrame:
    return queries.mister_position_scores(
        position, min_minutes, per_90, _mister_players(metrics)
    )


PROFILE_LABEL = {"MID": "midfielder", "DEF": "defender", "FWD": "forward"}
# Which ordering each position opens on, chosen out of sample: side scores built
# on GW1-6 and Spearman-correlated with the same players' avg Mister rating and
# points per game over GW7-12 (players with 3+ matches there, totals basis).
#   MID (n=84): Creativity +0.37 / +0.35, Impact +0.23 / +0.28,
#               All-round +0.27 / +0.26, Ball-winning -0.00 / -0.09.
#   DEF (n=83): Defending +0.34 / +0.31, All-round +0.24 / +0.24,
#               Impact +0.21 / +0.20, Creativity -0.01 / +0.02.
#   FWD (n=45): Involvement +0.28 / +0.28, Creativity +0.24 / +0.13,
#               All-round +0.20 / +0.17, Finishing -0.13 / -0.08.
#               (Small sample; finishing volume did not carry forward —
#               big chances missed rise with shots, and that side docks them.)
# Per 90 gives the same winners. In-sample the Impact side wins easily, but it
# is built from the rating and points it would be scored against, so that test
# is circular and was not used.
PROFILE_DEFAULT_RANK = {"MID": "Creativity", "DEF": "Defending", "FWD": "Involvement"}
# Shown in the Players page's "How to read this" popover.
PROFILE_NOTE = {
    "MID": (
        "**Impact** is what he returns (rating, goals, xG, points per game), "
        "**Creativity** what he makes, **Ball-winning** what he wins back. "
        "Possession lost is inverted, so 100 is still best. Opens on "
        "Creativity: it predicted later ratings and points best."
    ),
    "FWD": (
        "**Finishing** (goals, xG, shots on target, big chances missed — "
        "inverted), **Creativity**, and **Involvement** (rating, points per "
        "game, touches, aerials, duels, fouls won). Opens on Involvement: it "
        "predicted later ratings and points best; finishing did not."
    ),
    "DEF": (
        "**Defending** leads; *Errors* (leading to a shot or goal) is "
        "inverted, so 100 is still best. Opens on Defending: it predicted "
        "later ratings and points best."
    ),
}


def profile_notes() -> None:
    """The metric notes for every profile, for a page's help popover."""
    for position, note in PROFILE_NOTE.items():
        st.markdown(f"**{PROFILE_LABEL[position].capitalize()} profile** — {note}")


def _profile_section(
    position: str,
    view: pl.DataFrame,
    pool_minutes: int,
    per90: bool,
    sfx: str,
    rank: bool,
) -> None:
    """Draw one position's percentile profile: the matrix, and optionally the
    all-round ranking above it.

    The ranking is orderable by any side as well as by the all-round mean, and
    which a position opens on is set by PROFILE_DEFAULT_RANK rather than
    assumed. The dumbbell keeps every side visible whichever order is chosen,
    so the trade is never hidden.
    """
    profile = queries.MISTER_PROFILES[position]
    sides = queries.mister_profile_sides(position)
    noun = PROFILE_LABEL[position]

    pool = view.filter(pl.col("position") == position)
    if pool.is_empty():
        return

    # Two players can share a web_name, and both charts key rows by the label —
    # an undisambiguated pair would silently collapse into one row of somebody
    # else's numbers. Resolved across the whole position, not per chart, so a
    # player keeps the same label in both.
    labelled = pool.with_columns(
        pl.when(pl.col("web_name").is_duplicated())
        .then(pl.col("web_name") + pl.lit(" · ") + pl.col("team_name"))
        .otherwise(pl.col("web_name"))
        .alias("label")
    )
    cols = {stat: queries.MISTER_STATS[stat][0] for stat in profile}
    # Percentiles come from the compare board, which ranks within position: 5
    # tackles means nothing next to a centre-back's and everything next to
    # another midfielder's. The pool is every player at the position clearing
    # `queries.peer_pool_minutes` — not the ones left after the filters above
    # it. None of them belong in it. Filtering to one club would rank its
    # players against each other and call the best of them elite; wiring the
    # pool to the minutes slider made a percentile move when a viewer was only
    # decluttering the table, which is the same fault wearing a friendlier hat.
    board = _mister_compare(pool_minutes, per90, MISTER_KEY)
    # Belt as well as braces on the cache key above: whatever the reason a board
    # arrives without a metric's percentile column, say so and draw nothing
    # rather than dying inside a select and taking the whole page with it.
    wanted = [f"{p}_{c}" for c in cols.values() for p in ("p", "v")]
    missing = [c for c in wanted if c not in board.columns]
    if missing:
        st.caption(
            f"The {PROFILE_LABEL[position]} profile is a metric behind the "
            "board it reads from. Clear the cache — press **C**, or *Clear "
            "cache* in the ⋮ menu — and it will rebuild."
        )
        return
    ranked = board.select("fpl_id", *wanted)
    grid = labelled.select("fpl_id", "label").join(
        ranked, on="fpl_id", how="left"
    )

    cells_all = pl.DataFrame(
        [
            {
                "player": r["label"],
                "stat": stat,
                "side": side,
                "pct": r[f"p_{cols[stat]}"],
                "value": r[f"v_{cols[stat]}"],
            }
            for r in grid.iter_rows(named=True)
            for stat, side in profile.items()
        ],
        schema={
            "player": pl.Utf8, "stat": pl.Utf8, "side": pl.Utf8,
            "pct": pl.Float64, "value": pl.Float64,
        },
    ).drop_nulls("pct")

    st.markdown(f"**{noun.capitalize()} profile**")
    if cells_all.is_empty():
        st.caption(
            f"No {noun} on screen has the {pool_minutes} minutes needed for the "
            "ranked pool. Widen the filters to bring in regulars."
        )
        return

    theme = _theme()
    ink, surface = _ink(), _surface()
    ramp_domain, ramp = DIVERGING[theme]

    complete = (
        labelled.select("fpl_id", "label")
        .join(
            _mister_scores(position, pool_minutes, per90, MISTER_KEY),
            on="fpl_id",
            how="inner",
        )
        .rename({"label": "player"})
    )

    rank_by, rank_col = "All-round", "score"
    if rank and not complete.is_empty():
        # Ranking on one side rather than the mean asks a question that has
        # an answer: best ball-winner is not best creator, and a stay-at-home
        # centre-back never wins an all-round race against a full-back. Two
        # sides rank on their mean (e.g. creativity + impact); none or all
        # three is the all-round score.
        default = PROFILE_DEFAULT_RANK.get(position)
        picked = st.pills(
            "Rank by",
            sides,
            selection_mode="multi",
            default=[default] if default in sides else None,
            key=f"rank_sides_{position}",
            help=(
                "Pick one side to rank on it alone, two to rank on their "
                "mean, or none (or all three) for the all-round score: the "
                "mean of the three side scores, each side averaged first so "
                "none is weighted by how many columns it has."
            ),
        )
        picked = [x for x in sides if x in (picked or [])]
        if len(picked) == 1:
            rank_by, rank_col = picked[0], picked[0]
        elif 1 < len(picked) < len(sides):
            rank_by, rank_col = " + ".join(picked), "picked_mean"
            complete = complete.with_columns(
                pl.mean_horizontal(*picked).alias("picked_mean")
            )
    complete = complete.sort(rank_col, descending=True, nulls_last=True)

    if rank and not complete.is_empty():
        _profile_ranking(
            complete, sides, rank_col, rank_by, theme, ink, surface, noun
        )

    row_order = "Points"
    if rank and not complete.is_empty():
        row_order = st.radio(
            "Matrix rows",
            ["Points", "Ranking order"],
            horizontal=True,
            key=f"matrix_order_{position}",
            help=(
                "Which players the matrix below draws, and in what order: top "
                "points scorers, or the order of the ranking above."
            ),
        )
    if row_order == "Ranking order":
        picked_rows = complete["player"].to_list()[:MATRIX_ROWS]
    else:
        picked_rows = labelled.sort(
            "points", descending=True, nulls_last=True
        )["label"].to_list()[:MATRIX_ROWS]

    cells = cells_all.filter(pl.col("player").is_in(picked_rows))
    order = [r for r in picked_rows if r in set(cells["player"])]
    if not order:
        st.caption(f"No {noun} here holds a full profile to draw.")
        return

    cdf = cells.to_pandas()
    base = alt.Chart(cdf).encode(
        x=alt.X(
            "stat:N",
            sort=list(profile),
            title=None,
            # Up to eighteen columns across three sides, so the labels are
            # angled up off narrow cells rather than setting each width.
            axis=alt.Axis(
                orient="top", domain=False, ticks=False, labelColor=ink,
                labelFontSize=10, labelAngle=-40, labelAlign="left",
                labelBaseline="middle", labelPadding=4, labelLimit=110,
                labelOverlap=False,
            ),
        ),
        y=alt.Y(
            "player:N",
            sort=order,
            title=None,
            axis=alt.Axis(
                domain=False, ticks=False, labelColor=ink,
                labelFontSize=11, labelPadding=8, labelLimit=160,
            ),
        ),
    )
    # The 2px surface stroke is the gap between cells, not a border: drawn in
    # the surface colour it separates without adding a line to read.
    heat = base.mark_rect(
        cornerRadius=3, stroke=surface, strokeWidth=2
    ).encode(
        color=alt.Color(
            "pct:Q",
            title=f"Percentile among {noun}s",
            # Interpolate in RGB explicitly. Vega defaults a continuous colour
            # scale to HCL, and the midpoint here is a near-neutral whose hue is
            # arbitrary — HCL swept from it round to blue through green and
            # clamped out of gamut on the way, so the 60-70 band rendered teal
            # however the stops were chosen.
            scale=alt.Scale(
                domain=ramp_domain, range=ramp, interpolate="rgb", clamp=True
            ),
            legend=alt.Legend(
                orient="bottom", direction="horizontal",
                gradientLength=200, gradientThickness=10,
                labelColor=ink, titleColor=ink,
                labelFontSize=11, titleFontSize=12,
            ),
        ),
        tooltip=[
            alt.Tooltip("player:N", title="Player"),
            alt.Tooltip("stat:N", title="Metric"),
            alt.Tooltip("value:Q", title=f"Value{sfx}", format=".2f"),
            alt.Tooltip("pct:Q", title="Percentile", format=".0f"),
        ],
    )
    nums = base.mark_text(fontSize=11).encode(
        text=alt.Text("pct:Q", format=".0f"),
        color=(
            alt.value("#0b0b0b")
            if theme == "light"
            else alt.condition(
                f"datum.pct < {DARK_INK_FLIP[0]} || datum.pct > {DARK_INK_FLIP[1]}",
                alt.value("#0b0b0b"),
                alt.value("#ffffff"),
            )
        ),
    )
    st.altair_chart(
        alt.layer(heat, nums)
        .properties(width=alt.Step(42), height=alt.Step(30))
        .facet(
            column=alt.Column(
                "side:N",
                sort=sides,
                title=None,
                header=alt.Header(
                    labelColor=ink, labelFontSize=12,
                    labelFontWeight=600, labelPadding=4,
                ),
            ),
            spacing=10,
        )
        .resolve_scale(x="independent")
        .configure_view(strokeOpacity=0)
        .configure_axis(labelLimit=160),
        width="stretch",
    )
    ranked_on = "points" if row_order == "Points" else rank_by.lower()
    st.caption(
        f"Top {len(order)} {noun}s by {ranked_on}, as percentiles against "
        f"every {noun} with {pool_minutes}+ minutes"
        + (", per 90" if per90 else "")
        + f". Blue is above the median {noun}, red below."
    )


def _profile_ranking(
    complete: pl.DataFrame,
    sides: list[str],
    rank_col: str,
    rank_by: str,
    theme: str,
    ink: str,
    surface: str,
    noun: str,
) -> None:
    """The ranking: one dot per side score per player, joined from the lowest
    to the highest.

    The score is a mean, so a bar of it says very little — everyone near the
    top lands between 60 and 85 and the bars come out the same length. The
    sides are what actually differ, so plot each one and let the spread between
    them be the shape of the player; row order and the printed score carry the
    ranking. The axis stays 0-100 — cropping it would inflate small gaps.
    """
    board_n = min(RANK_ROWS, complete.height)
    top_all = complete.head(board_n).with_columns(
        pl.min_horizontal(*sides).alias("lo"),
        pl.max_horizontal(*sides).alias("hi"),
    )
    bdf = top_all.to_pandas()
    rank_order = top_all["player"].to_list()
    dumb = top_all.unpivot(
        on=sides, index="player", variable_name="side", value_name="side_pct"
    ).to_pandas()

    ax = dict(
        grid=True, gridOpacity=0.18, gridColor=ink, tickCount=6,
        domain=False, ticks=False, labelColor=ink, titleColor=ink,
        labelFontSize=11, titleFontSize=12, titlePadding=8,
    )
    y_enc = alt.Y(
        "player:N",
        sort=rank_order,
        title=None,
        axis=alt.Axis(
            domain=False, ticks=False, labelColor=ink,
            labelFontSize=11, labelPadding=8, labelLimit=160,
        ),
    )
    # The connector is drawn first and kept faint: it is there to tie a
    # player's dots together, not to be read itself.
    connector = alt.Chart(bdf).mark_rule(
        strokeWidth=2, opacity=0.35, color=ink
    ).encode(
        y=y_enc,
        x=alt.X("lo:Q", scale=alt.Scale(domain=[0, 100])),
        x2=alt.X2("hi:Q"),
    )
    dots = alt.Chart(dumb).mark_circle(
        size=130, opacity=0.95, stroke=surface, strokeWidth=1.5
    ).encode(
        y=y_enc,
        x=alt.X(
            "side_pct:Q",
            title=f"Percentile among {noun}s",
            scale=alt.Scale(domain=[0, 100]),
            axis=alt.Axis(**ax),
        ),
        color=alt.Color(
            "side:N",
            title=None,
            scale=alt.Scale(domain=sides, range=PALETTE[theme][: len(sides)]),
            legend=alt.Legend(
                orient="top", labelColor=ink,
                symbolStrokeWidth=0, labelFontSize=11,
            ),
        ),
        tooltip=[
            alt.Tooltip("player:N", title="Player"),
            alt.Tooltip("side:N", title="Side"),
            alt.Tooltip("side_pct:Q", title="Percentile", format=".1f"),
        ],
    )
    # The score, printed past whichever dot sits furthest right so it never
    # lands on one.
    rank_nums = alt.Chart(bdf).mark_text(
        align="left", dx=12, fontSize=11, fontWeight=600, color=ink,
    ).encode(
        y=y_enc,
        x=alt.X("hi:Q", scale=alt.Scale(domain=[0, 100])),
        # The number printed is the one the order is built on, so the column
        # always reads as descending. Printing the all-round score while
        # sorting on a side made the list look unsorted.
        text=alt.Text(f"{rank_col}:Q", format=".0f"),
        tooltip=[
            alt.Tooltip("player:N", title="Player"),
            alt.Tooltip("score:Q", title="All-round", format=".1f"),
            *[alt.Tooltip(f"{s}:Q", title=s, format=".1f") for s in sides],
            alt.Tooltip("flat:Q", title="Flat mean", format=".1f"),
        ],
    )
    heading = (
        f"Most complete {noun}s"
        if rank_by == "All-round"
        else f"Best {noun}s on {rank_by.lower()}"
    )
    st.markdown(f"**{heading}**")
    st.altair_chart(
        (connector + dots + rank_nums)
        # An exact band step rather than a total height: the legend and axis eat
        # into a fixed height and squeezed the rows to about 21px, close enough
        # to run the names together.
        .properties(height=alt.Step(28), padding={"right": 50, "top": 5})
        .configure_view(strokeOpacity=0),
        width="stretch",
    )
    named = [x.lower() for x in sides]
    if rank_by == "All-round":
        basis = f"the mean of {', '.join(named[:-1])} and {named[-1]}"
    elif " + " in rank_by:
        a, b = rank_by.lower().split(" + ")
        basis = f"the mean of {a} and {b}"
    else:
        basis = f"{rank_by.lower()} alone"
    st.caption(
        f"Top {board_n} of {complete.height} {noun}s on {basis}. The number is "
        f"what the order uses; the spread of the dots shows how lopsided a "
        f"{noun} is. 50 is the median."
    )

