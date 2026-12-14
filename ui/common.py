"""Cached reads, palettes and helpers shared by every page."""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

from flive import league, queries

REFRESH = 30


# Cache the read, not the render. A short TTL means several fragments in one
# pass share a single parquet scan instead of each triggering their own.
@st.cache_data(ttl=15, show_spinner=False)
def _live_fixtures() -> pl.DataFrame:
    return queries.live_fixtures()


@st.cache_data(ttl=15, show_spinner=False)
def _momentum(window: int) -> pl.DataFrame:
    return queries.player_momentum(window)


@st.cache_data(ttl=15, show_spinner=False)
def _timeline(fixture_id: int) -> pl.DataFrame:
    return queries.xg_timeline(fixture_id)


@st.cache_data(ttl=30, show_spinner=False)
def _fantasy(window: int) -> pl.DataFrame:
    return queries.fantasy_board(window)


@st.cache_data(ttl=300, show_spinner=False)
def _market() -> pl.DataFrame:
    return queries.mister_market()


@st.cache_data(ttl=300, show_spinner=False)
def _captures() -> int:
    return queries.mister_captures()


# Mister market values run from €0.16M to about €26M, so the price filter's
# ceiling sits just above the dearest player.
PRICE_CAP = 30.0
NO_VALUE = "not on Mister"


def eur(m: float | None) -> str:
    """A Mister value in €M as the UI writes it: €10.5M, or a flag when Mister
    does not list the player — never €0.0M, which would read as free."""
    return f"€{m:.1f}M" if m is not None else NO_VALUE


@st.cache_data(ttl=300, show_spinner=False)
def _players() -> pl.DataFrame:
    return queries.player_board()


# Both boards below are shaped by queries.COMPARE_STATS and POSITION_PROFILES,
# and Streamlit keys a cache entry on the wrapper's own source and arguments —
# never on a module constant the wrapper happens to read. Adding a metric
# therefore changed the board's columns without changing anything the cache
# could see, and a board cached under the previous metric set was handed back
# to a profile that then asked it for a percentile column it had never been
# built with. Passing the metric set in as an argument is what makes that
# dependency visible to the cache.
METRIC_KEY = ",".join(queries.COMPARE_STATS) + "|" + ",".join(
    f"{pos}:{','.join(profile)}"
    for pos, profile in sorted(queries.POSITION_PROFILES.items())
)


@st.cache_data(ttl=300, show_spinner=False)
def _compare(min_minutes: int, per_90: bool, metrics: str = METRIC_KEY) -> pl.DataFrame:
    return queries.compare_board(min_minutes, per_90)


@st.cache_data(ttl=300, show_spinner=False)
def _pos_scores(
    position: str, min_minutes: int, per_90: bool, metrics: str = METRIC_KEY
) -> pl.DataFrame:
    return queries.position_scores(position, min_minutes, per_90)


def _name_match(term: str) -> pl.Expr:
    """Search both the display name and the full one.

    FPL's `web_name` is the surname alone for most players, so a search for
    "geovany quenda" — or any first name — misses a player who is plainly
    there. `full_name` carries both halves.
    """
    needle = term.strip().lower()
    return pl.any_horizontal(
        pl.col(c).fill_null("").str.to_lowercase().str.contains(needle, literal=True)
        for c in ("web_name", "full_name")
    )


def _excluded_note(named: pl.DataFrame, min_mins: int, max_price: float,
                   pos_pick: list[str], team_pick: list[str],
                   cap: float = PRICE_CAP, cost_col: str = "price",
                   cost_word: str = "") -> str:
    """Why the players a search found were then filtered away.

    Worth spelling out: the default 90-minute bar hides every squad player who
    has only come off the bench, and "no players match those filters" gives no
    hint that the player exists and it was the bar that removed him.
    """
    reasons = []
    for r in named.unique(subset=["fpl_id"], keep="first").head(4).iter_rows(named=True):
        if r["minutes"] < min_mins:
            why = f"{r['minutes']} minutes played, under the {min_mins} bar"
        elif r[cost_col] is None and max_price < cap:
            why = f"{NO_VALUE}, so the €{max_price:.1f}M cap can't be checked"
        elif r[cost_col] is not None and r[cost_col] > max_price:
            why = f"{cost_word}{eur(r[cost_col])}, over the €{max_price:.1f}M cap"
        elif pos_pick and r["position"] not in pos_pick:
            why = f"a {r['position']}, not in the position filter"
        elif team_pick and r["team_name"] not in team_pick:
            why = f"at {r['team_name']}, not in the team filter"
        else:
            why = "not expected on the pitch for these fixtures"
        reasons.append(f"**{r['web_name']}** ({r['team_name']}) — {why}")
    found = named["fpl_id"].n_unique()
    more = f" …and {found - 4} more." if found > 4 else ""
    return "Found, but filtered out: " + "; ".join(reasons) + "." + more


@st.cache_data(ttl=300, show_spinner=False)
def _league_projections(gws: tuple[int, ...]) -> pl.DataFrame:
    return queries.league_projections(list(gws))


@st.cache_data(ttl=60, show_spinner=False)
def _observed_ratings() -> pl.DataFrame:
    return league.observed_ratings()


@st.cache_data(ttl=60, show_spinner=False)
def _calibration() -> pl.DataFrame:
    return league.calibration()


@st.cache_data(ttl=300, show_spinner=False)
def _gameweeks() -> list[int]:
    return queries.upcoming_gameweeks()


@st.cache_data(ttl=300, show_spinner=False)
def _strength() -> pl.DataFrame:
    return queries.team_strength()


@st.cache_data(ttl=300, show_spinner=False)
def _results(limit: int) -> pl.DataFrame:
    return queries.recent_results(limit)


@st.cache_data(ttl=300, show_spinner=False)
def _next_fixtures(limit: int) -> pl.DataFrame:
    return queries.next_fixtures(limit)


@st.cache_data(ttl=300, show_spinner=False)
def _next_kickoff():
    return queries.next_kickoff()


def _kickoff_note() -> str:
    """One line on when there will next be something live to show."""
    when = _next_kickoff()
    if when is None:
        return "No fixtures left to play."
    delta = when - queries.store.now()
    hours = delta.total_seconds() / 3600
    if hours < 0:
        return "The next fixture has kicked off; the daemon polls every minute."
    if hours < 24:
        return f"Next kickoff is in about {hours:.0f} hours ({when:%a %H:%M UTC})."
    return f"Next kickoff is {when:%a %d %b, %H:%M UTC} — in {hours / 24:.0f} days."


# Categorical slots 1-3 of the reference palette, which are the three that clear
# the all-pairs CVD and normal-vision floors a scatter needs. Goalkeepers are
# left off the attacking chart anyway — their xG is 0.00 — so three is enough.
PALETTE = {
    "light": ["#2a78d6", "#eb6834", "#1baf7a"],
    "dark": ["#3987e5", "#d95926", "#199e70"],
}
OUTFIELD = ["DEF", "MID", "FWD"]

# The midfield matrix. A percentile is a position either side of the median
# midfielder, so the scale is diverging rather than sequential: neutral at the
# 50th, both poles saturating outward. Blue-red is the documented diverging
# pair — the two poles read as opposite and the grey midpoint reads as nothing
# to see, which blue-aqua does not.
#
# Each arm has to hold one hue, which is what decides the stops. Light blends
# toward near-white, and that holds hue on its own, so three stops is the whole
# ramp. Dark cannot: its midpoint is near-black, and running a bright pole
# straight into it desaturates and darkens at the same time — rendered, the
# blue arm came out teal and the red arm brown, both arms reading as a hue
# nobody put there. Each dark arm therefore gets an explicit on-hue step, so
# only lightness moves along it and the hue stays at 0° and 213°.
DIVERGING = {
    "light": ([0, 50, 100], ["#e34948", "#f0efec", "#2a78d6"]),
    "dark": (
        [0, 25, 50, 75, 100],
        ["#e66767", "#9c4242", "#383835", "#1c5cab", "#3987e5"],
    ),
}
# Where the in-cell number stops being legible against the cell under it. Every
# stop on the light ramp holds at least 4.46:1 against primary ink, so light
# keeps one colour throughout. Dark has to flip at both poles, where the cell
# is at full brightness: white across the middle, dark ink at the ends.
DARK_INK_FLIP = (12, 92)
MATRIX_ROWS = 12
RANK_ROWS = 15

# Slots 1-4. Grouped bars are read against their neighbours, so the adjacent
# pairlist applies and the fourth slot is available here even though the scatter
# above has to stop at three.
COMPARE_PALETTE = {
    "light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
    "dark": ["#3987e5", "#d95926", "#199e70", "#c98500"],
}
MAX_COMPARE = 4

# The BeManager stack. Three components, not nine: the rating is one number
# that already contains everything a player did, and only the goal and assist
# bonuses sit outside it. Slots 1-3 of the categorical order, which is the run
# that stays separable for a colourblind reader.
# Red cards take the diverging ramp's red pole: a deduction, not a third gain.
LEAGUE_STACK = {
    "light": {"Rating": "#2a78d6", "Goal bonus": "#eb6834", "Red cards": "#e34948"},
    "dark": {"Rating": "#3987e5", "Goal bonus": "#d95926", "Red cards": "#e66767"},
}
LEAGUE_STACK_ORDER = ["Rating", "Goal bonus", "Red cards"]
# Ceiling and floor are worth ranking on directly in a league whose table pays
# down to -4: one format pays for hauls, this one also charges for bad games.
LEAGUE_RANKS = ["Total", "Rating", "Ceiling", "Floor"]
LEAGUE_RANK_COL = {
    "Total": "xp", "Rating": "rating_mu",
    "Ceiling": "p_excellent", "Floor": "p_negative",
}


def _theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


# Chart ink and surface. The surface matches the page background in
# .streamlit/config.toml, so a ring or gap drawn in it reads as empty space.
_INK = {"light": "#52514e", "dark": "#c3c2b7"}
_SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}


def ink() -> str:
    """Secondary text colour for axes, labels and legends."""
    return _INK[_theme()]


def surface() -> str:
    """The page background, for marker rings and cell gaps."""
    return _SURFACE[_theme()]


def _labels(df: pl.DataFrame, n: int = 6) -> pl.DataFrame:
    """Pick the standouts to name, skipping any that would overprint another.

    Altair does no collision avoidance, and the players worth labelling cluster:
    two forwards on 2.3 xG and 0.1 xA land on the same pixel and render as
    illegible overstrike. Walk them by combined output and keep one only if it
    clears everything already kept, measured as a fraction of each axis range.
    """
    ranked = df.with_columns((pl.col("x") + pl.col("y")).alias("_r")).sort(
        "_r", descending=True
    )
    span_x = (df["x"].max() or 0) - (df["x"].min() or 0) or 1.0
    span_y = (df["y"].max() or 0) - (df["y"].min() or 0) or 1.0

    kept: list[dict] = []
    for row in ranked.iter_rows(named=True):
        if len(kept) >= n:
            break
        clear = all(
            abs(row["x"] - k["x"]) / span_x > 0.05
            or abs(row["y"] - k["y"]) / span_y > 0.07
            for k in kept
        )
        if clear:
            kept.append(row)
    return pl.DataFrame(kept, schema=ranked.schema) if kept else ranked.head(0)


def _slots(ids: list[int]) -> dict[int, int]:
    """Hold each player's colour slot for as long as he is selected.

    Colouring by position in the selection would repaint the survivors when one
    player is dropped, and a reader who has learned that Salah is the blue bar
    should not have to relearn it. Assign the lowest free slot on the way in,
    release it on the way out.
    """
    held: dict[int, int] = st.session_state.setdefault("compare_slots", {})
    for gone in [k for k in held if k not in ids]:
        del held[gone]
    for fpl_id in ids:
        if fpl_id not in held:
            held[fpl_id] = next(s for s in range(MAX_COMPARE) if s not in held.values())
    return held
