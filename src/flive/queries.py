"""Read side. Everything is a LazyFrame until the last moment.

The point of storing snapshots rather than current state is that these queries
become possible. FPL tells you a player has 0.61 xG. It will not tell you that
0.4 of it arrived in the last twelve minutes — that is yours to derive, and it
is the difference between a scoreboard and an analytical app.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from . import config, league, project, store

# Stats that only ever increase within a gameweek, so last minus first over a
# window is the amount added during it.
CUMULATIVE = [
    "xg",
    "xa",
    "xgi",
    "bps",
    "total_points",
    "minutes",
    "threat",
    "creativity",
    "influence",
    "tackles",
    "recoveries",
    "cbi",
    "goals_scored",
    "assists",
]

LIVE_STATES = ["LIVE", "PROV"]


def _latest_per(lf: pl.LazyFrame, keys: list[str]) -> pl.LazyFrame:
    """Most recent snapshot for each key."""
    return lf.sort("captured_at").group_by(keys, maintain_order=True).agg(pl.all().last())


def live_fixtures() -> pl.DataFrame:
    """Current state of every fixture we have seen, most recent first."""
    return (
        _latest_per(store.scan("fixture_snapshots"), ["fixture_id"])
        .with_columns(
            (pl.col("home_xg") - pl.col("away_xg")).alias("xg_diff"),
            (pl.col("home_score") - pl.col("away_score")).alias("goal_diff"),
        )
        .sort("captured_at", descending=True)
        .collect()
    )


def xg_timeline(fixture_id: int) -> pl.DataFrame:
    """Team xG as a stepped series.

    Plot with step interpolation, not linear — xG only moves when a shot is
    registered and processed, so a smooth line implies chances that did not
    happen. These totals are summed from the live per-player xG of each side.
    """
    return (
        store.scan("fixture_snapshots")
        .filter(pl.col("fixture_id") == fixture_id)
        .select("captured_at", "minute", "home_xg", "away_xg", "home_score", "away_score")
        .sort("captured_at")
        .unique(subset=["minute", "home_xg", "away_xg"], keep="first", maintain_order=True)
        .collect()
    )


def player_momentum(window_minutes: int = 15, min_snapshots: int = 2) -> pl.DataFrame:
    """How much each player has accumulated in the trailing window.

    Grouped by gameweek as well as player: totals reset to zero at a gameweek
    boundary, and a window straddling one would read that reset as a large
    negative move. Players who came off the pitch flatline and fall to the
    bottom on their own.
    """
    lf = store.scan("player_snapshots")
    cutoff = lf.select(pl.col("captured_at").max()).collect().item()
    if cutoff is None:
        return pl.DataFrame()
    start = cutoff - timedelta(minutes=window_minutes)

    windowed = lf.filter(pl.col("captured_at") >= start).sort("captured_at")

    return (
        windowed.group_by(["gw", "fpl_id"], maintain_order=True)
        .agg(
            pl.col("web_name").last(),
            pl.col("team_id").last(),
            pl.col("fixture_id").last(),
            pl.col("position").last(),
            pl.len().alias("snapshots"),
            *[
                (pl.col(c).drop_nulls().last() - pl.col(c).drop_nulls().first()).alias(f"d_{c}")
                for c in CUMULATIVE
            ],
            *[pl.col(c).drop_nulls().last().alias(c) for c in CUMULATIVE],
        )
        .filter(pl.col("snapshots") >= min_snapshots)
        .sort("d_xgi", descending=True, nulls_last=True)
        .collect()
    )


def fantasy_board(window_minutes: int = 15) -> pl.DataFrame:
    """Live FPL points beside the underlying performance driving them.

    One provider means one keyspace: the live stat line and the price/ownership
    metadata are both keyed by fpl_id, so this is a plain join. There is no
    cross-provider id mapping to maintain and nothing to re-run after a transfer
    window.
    """
    live = _latest_per(store.scan("player_snapshots"), ["fpl_id"]).collect()
    meta = _latest_per(store.scan("fpl_players"), ["fpl_id"]).collect()
    if live.is_empty() or meta.is_empty():
        return pl.DataFrame()

    momentum = player_momentum(window_minutes)

    board = live.select(
        "fpl_id", "gw", "web_name", "position", "team_id", "minutes", "total_points",
        "bonus", "bps", "goals_scored", "assists", "xg", "xa", "xgi", "threat",
        "bonus_final",
    ).join(
        meta.select("fpl_id", "team_name", "now_cost", "selected_by_pct", "form", "status"),
        on="fpl_id",
        how="left",
    )

    if not momentum.is_empty():
        board = board.join(
            momentum.select(["fpl_id", "d_xgi", "d_xg", "d_bps", "d_total_points"]),
            on="fpl_id",
            how="left",
        )

    board = with_mister_values(board)
    return board.with_columns(
        (pl.col("total_points") / pl.col("price")).alias("points_per_million"),
    ).sort("total_points", descending=True, nulls_last=True)


# The manager name the user plays under on Mister (config.MY_MANAGER, from the
# FLIVE_MANAGER env var / .env). A player whose `owner` is this is in the
# user's own squad.
MY_MANAGER = config.MY_MANAGER

MISTER_COLUMNS = ["price", "owner", "clause_m", "value_change_m", "value_trend",
                  "values_captured_at"]


def with_mister_values(board: pl.DataFrame, values: pl.DataFrame | None = None) -> pl.DataFrame:
    """Price `board` (keyed by fpl_id, carrying FPL's `now_cost`) in Mister terms.

    The league's money is the Mister market value in euros, so `price` becomes
    that value in €M and FPL's own price is kept as `fpl_price`. Also adds
    `owner` (league manager, null when free), `clause_m` (€M, when owned),
    `value_change_m` (€M since the previous capture, null with one capture),
    `value_trend` (Mister's arrow) and `values_captured_at`.

    A player Mister does not list keeps a null `price` — never 0, which would
    make him look free and win every value-per-€M ranking.
    """
    if values is None:
        from . import mister  # mister imports this module

        try:
            values = mister.latest_values()
        except Exception:  # no captures yet, or a store mid-write
            values = pl.DataFrame()
    board = board.with_columns(
        ((pl.col("now_cost") / 10) if "now_cost" in board.columns
         else pl.lit(None, pl.Float64)).alias("fpl_price")
    ).drop([c for c in MISTER_COLUMNS if c in board.columns])
    if values.is_empty():
        return board.with_columns(
            pl.lit(None, pl.Float64).alias("price"),
            pl.lit(None, pl.Utf8).alias("owner"),
            pl.lit(None, pl.Float64).alias("clause_m"),
            pl.lit(None, pl.Float64).alias("value_change_m"),
            pl.lit(None, pl.Int8).alias("value_trend"),
            pl.lit(None, pl.Datetime("us", "UTC")).alias("values_captured_at"),
        )
    vals = values.select(
        pl.col("fpl_id").cast(board.schema["fpl_id"]),
        (pl.col("value") / 1e6).alias("price"),
        pl.col("owner"),
        (pl.col("clause") / 1e6).alias("clause_m"),
        (pl.col("value_change") / 1e6).alias("value_change_m"),
        pl.col("trend").alias("value_trend"),
        pl.col("captured_at").alias("values_captured_at"),
    ).unique("fpl_id", keep="last")
    return board.join(vals, on="fpl_id", how="left")


def owner_label(owner: str | None, price: float | None) -> str:
    """How the UI names a player's owner: "You", the manager, "Free" when Mister
    lists him unowned, "—" when Mister does not list him at all."""
    if price is None:
        return "—"
    if owner is None:
        return "Free"
    return "You" if owner == MY_MANAGER else owner


def owner_expr_for(owner: str = "owner", price: str = "price") -> pl.Expr:
    """`owner_label` as an expression over the named columns, named "Owner"."""
    return (
        pl.when(pl.col(price).is_null()).then(pl.lit("—"))
        .when(pl.col(owner).is_null()).then(pl.lit("Free"))
        .when(pl.col(owner) == MY_MANAGER).then(pl.lit("You"))
        .otherwise(pl.col(owner))
        .alias("Owner")
    )


def owner_expr() -> pl.Expr:
    """`owner_label` over a board's own `owner` and `price` columns."""
    return owner_expr_for()


def my_mister_squad() -> list[int]:
    """fpl_ids Mister lists under the user's manager name in the latest capture.

    The user's real squad, as opposed to the one saved on the My Team page.
    Empty when no values capture exists yet.
    """
    board = player_board()
    if "owner" not in board.columns:
        return []
    return board.filter(pl.col("owner") == MY_MANAGER)["fpl_id"].to_list()


def next_deadline_gw() -> int | None:
    """The first gameweek none of whose matches has kicked off yet.

    That is the one a lineup or captain can still be set for. The upcoming
    list keeps a gameweek until its last match is over, so its first entry
    can be one already under way; kickoff times are used rather than the
    schedule's `started` flags, which are only as fresh as the last capture.
    """
    sched = latest_schedule()
    if sched.is_empty():
        return None
    now = store.now()
    first = sched.group_by("gw").agg(pl.col("kickoff_time").min().alias("first"))
    ahead = first.filter(pl.col("first") > now).sort("gw")
    return int(ahead["gw"][0]) if ahead.height else None


def mister_market() -> pl.DataFrame:
    """Every Mister-valued player with his board identity, for the Prices page.

    Columns: fpl_id, web_name, team_name, position, price (€M), owner,
    clause_m, value_change_m, value_trend, values_captured_at. Empty when no
    values have been imported.
    """
    board = player_board()
    if board.is_empty() or "price" not in board.columns:
        return pl.DataFrame()
    return board.filter(pl.col("price").is_not_null()).select(
        "fpl_id", "web_name", "full_name", "team_name", "position", *MISTER_COLUMNS,
    ).sort("price", descending=True)


def mister_captures() -> int:
    """How many distinct value captures are stored; movement needs two."""
    try:
        return store.scan("mister_values").select(pl.col("captured_at").n_unique()).collect().item()
    except Exception:
        return 0


def player_board() -> pl.DataFrame:
    """Season-to-date totals for every player, one row each.

    Reads the slow loop's bootstrap snapshots rather than the live table: these
    are accumulated season figures, and only bootstrap-static carries them.

    A note on key passes: FPL publishes no raw key-pass count — no pass, shot or
    chance-creation counter exists anywhere in the API. `creativity` is Opta's
    chance-creation index and `xa` the expected value of chances created; those
    two are the honest stand-ins, and xa is arguably the better metric anyway
    since it weights the quality of a chance rather than counting it.
    """
    board = _latest_per(store.scan("fpl_players"), ["fpl_id"]).collect()
    if board.is_empty():
        return board

    per_90 = pl.col("minutes") / 90
    return with_mister_values(board).with_columns(
        # FPL ships per-90s for xG/xA/xGI only; derive the rest ourselves, and
        # only where a player has actually played enough for it to mean anything.
        *[
            pl.when(pl.col("minutes") >= 90)
            .then(pl.col(c) / per_90)
            .otherwise(None)
            .alias(f"{c}_per_90")
            for c in ("ict_index", "creativity", "threat", "influence")
        ],
    ).sort("total_points", descending=True, nulls_last=True)


def price_watch(hours: int = 24) -> pl.DataFrame:
    """Players whose price or ownership has moved since the oldest snapshot in
    the window. Only the slow loop feeds this, so it updates a few times a day."""
    lf = store.scan("fpl_players")
    latest_ts = lf.select(pl.col("captured_at").max()).collect().item()
    if latest_ts is None:
        return pl.DataFrame()
    start = latest_ts - timedelta(hours=hours)

    return (
        lf.filter(pl.col("captured_at") >= start)
        .sort("captured_at")
        .group_by("fpl_id", maintain_order=True)
        .agg(
            pl.col("web_name").last(),
            pl.col("position").last(),
            pl.col("team_name").last(),
            (pl.col("now_cost").last() - pl.col("now_cost").first()).alias("cost_delta"),
            (pl.col("selected_by_pct").last() - pl.col("selected_by_pct").first()).alias(
                "ownership_delta"
            ),
            (pl.col("now_cost").last() / 10).alias("price"),
            pl.col("selected_by_pct").last().alias("ownership"),
        )
        .filter((pl.col("cost_delta") != 0) | (pl.col("ownership_delta").abs() > 0.5))
        .sort("ownership_delta", descending=True, nulls_last=True)
        .collect()
    )


def coverage() -> dict[str, int]:
    """Row counts per table, for the status strip. Cheap: parquet metadata only."""
    out = {}
    for table in store.SCHEMAS:
        try:
            out[table] = store.scan(table).select(pl.len()).collect().item()
        except Exception:
            out[table] = 0
    return out


# Metrics the compare view ranks: label -> (column, per-90-able). Rates like
# points-per-game and ownership are already normalised, so dividing them by
# minutes again would be meaningless — hence the flag.
COMPARE_STATS: dict[str, tuple[str, bool]] = {
    "Points": ("total_points", True),
    "Goals": ("goals_scored", True),
    "Assists": ("assists", True),
    "xG": ("xg", True),
    "xA": ("xa", True),
    "xGI": ("xgi", True),
    "Threat": ("threat", True),
    "Creativity": ("creativity", True),
    "Influence": ("influence", True),
    "ICT": ("ict_index", True),
    "BPS": ("bps", True),
    "Defensive contribution": ("defensive_contribution", True),
    "Tackles": ("tackles", True),
    "Recoveries": ("recoveries", True),
    "Clearances, blocks & int.": ("cbi", True),
    "Clean sheets": ("clean_sheets", True),
    "Points per game": ("points_per_game", False),
    "Owned %": ("selected_by_pct", False),
}

# The subset drawn as percentile bars — the shape of a player rather than his
# volume. ICT is left out on purpose: it is the sum of the three beside it, so
# plotting it as a fourth axis would count the same performance twice.
PROFILE_STATS = [
    "xG",
    "xA",
    "Threat",
    "Creativity",
    "Influence",
    "BPS",
    "Defensive contribution",
]

# The midfield profile: label -> which side of a midfielder's job it measures.
# Dict order is the order the matrix draws, impact first.
#
# Four of the metrics a midfield profile wants do not exist in this API and are
# not approximated here: touches, pass accuracy, accurate long balls and duels
# won. FPL publishes no pass, touch or duel counter of any kind, so there is
# nothing honest to put in their place -- see `player_board` on key passes.
# Creativity is Opta's chance-creation index and stands in for key passes and
# big chances created; interceptions arrive only inside `cbi`, bundled with
# clearances and blocks, and FPL never separates them.
#
# `defensive_contribution` is deliberately absent: for a midfielder it is the
# sum of the three ball-winning rows below it, so giving it a row of its own
# would count the same tackle twice -- the reason ICT is left out of
# PROFILE_STATS above.
#
# The first side is "Impact" rather than "Creation", for the reason the
# defender profile gives: against the returns recorded from this league's
# table, Creativity ordered ten midfielders at a Spearman of -0.09 — no
# relationship at all — while Influence managed +0.67 and goals +0.87. The two
# players it flattered hardest are the argument: McAtee carries the second
# highest creativity per 90 in that group and pays 4.8 a match, and Schade the
# lowest and pays 8.8. Creativity measures chances created, and this league
# pays for a rating, which a chance created does not move unless someone
# finishes it.
#
# Ball-winning stays, and stays honest about what it is. It ordered the same
# ten at -0.02, so it earns no place in a ranking of who scores well here; it
# keeps its side because it is a real part of the job and the "Rank by" control
# lets it be asked for on its own. For this league the side worth ranking on is
# Impact, which alone orders those ten at +0.76.
MIDFIELD_PROFILE: dict[str, str] = {
    "Influence": "Impact",
    "Goals": "Impact",
    "xA": "Impact",
    "Tackles": "Ball-winning",
    "Clearances, blocks & int.": "Ball-winning",
    "Recoveries": "Ball-winning",
}
# The defender profile. Same split into two sides, but note which way round
# the weight sits: defending is the job and everything else is the bonus.
#
# Six of the thirteen stats a defender profile wants are not in this API and
# are not faked here: accurate passes, pass accuracy, accurate long balls,
# aerial duels won and ground duels won have no counter of any kind, and there
# is no shot counter either, so shots on target has none. Threat is Opta's
# shooting-threat index and stands in for it; creativity and xA stand in for
# key passes, as they do in the midfield profile.
#
# Interceptions, clearances and blocked shots are three separate asks that FPL
# publishes only as one summed `cbi` column, so they arrive here as one row and
# cannot be pulled apart.
#
# Clean sheets is a team outcome wearing a player's name: a defender in a
# well-drilled side collects them whatever he personally does, so it ranks the
# team as much as the man. It is on the chart because it is a real part of how
# a defender is judged, and called out in the caption because it is not his
# own work the way a tackle is.
#
# The second side is "Impact" rather than "Attacking", and reads Influence
# first. Ranking a defender's bonus side on Threat and Creativity was measuring
# the wrong thing for this league: of the five defenders topping its table, two
# carried xGI per 90 of 0.05 and 0.10 — no attacking output worth the name —
# and a sixth with three times their threat sat mid-table. Influence is Opta's
# match-impact index, the one column here built from the event stream a
# Sofascore rating is built from rather than from the aggregates the rest of
# this feed flattens, and across the returns recorded from the league table it
# ordered players better than anything else available. Goals joins it because
# every one of those five had scored; xA stays as the creation counter. Threat
# and Creativity come off this side — they are shooting and chance-creation
# indices, and a centre-back is not asked for either.
DEFENDER_PROFILE: dict[str, str] = {
    "Tackles": "Defending",
    "Clearances, blocks & int.": "Defending",
    "Recoveries": "Defending",
    "Clean sheets": "Defending",
    "Influence": "Impact",
    "Goals": "Impact",
    "xA": "Impact",
}
POSITION_PROFILES: dict[str, dict[str, str]] = {
    "MID": MIDFIELD_PROFILE,
    "DEF": DEFENDER_PROFILE,
}


# --- the peer pool -------------------------------------------------------
# A percentile is only readable if the pool behind it holds still, so the pool
# is the app's rule rather than a control anyone drags. Wiring it to a display
# filter meant a player read 90th with the filter down and 60th with it up, on
# identical numbers, and neither figure was wrong -- they answered different
# questions, and nothing on screen said which.
#
# The bar scales with the season instead of sitting at a constant. A fixed
# 450-minute bar is the right shape for "a regular" in May and empties the pool
# outright in August, when nobody has played 450 minutes yet.
PEER_POOL_SHARE = 0.30
PEER_POOL_FLOOR = 90


def peer_pool_minutes(board: pl.DataFrame) -> int:
    """The minutes a player clears to enter the percentile pool.

    Thirty per cent of what the busiest player in the league has played --
    near enough "has been part of his side's season" at any point in it --
    floored at a full match so the pool is never so thin that a cameo ranks.
    The floor also matches `compare_board`, which declines to scale a per-90
    figure below 90 minutes: one bright substitute appearance divided by a
    tenth of a match outranks a season otherwise.
    """
    if board.is_empty():
        return PEER_POOL_FLOOR
    busiest = int(board["minutes"].max() or 0)
    return max(PEER_POOL_FLOOR, int(busiest * PEER_POOL_SHARE))


def profile_sides(position: str) -> list[str]:
    """The sides a position's profile splits into, in the order it draws them."""
    return list(dict.fromkeys(POSITION_PROFILES[position].values()))


def position_scores(
    position: str, min_minutes: int = 90, per_90: bool = False
) -> pl.DataFrame:
    """Each player's two side scores and their mean, keyed by `fpl_id`.

    Each side of the position's profile is averaged first and the two side means
    are then averaged together, so each side carries one vote. A flat mean of
    the metrics would not: the sides hold different numbers of them, and the
    ones on a side largely count the same work, so a flat mean would weight a
    side by how many columns it happens to own rather than by how much it
    matters. `flat` carries that reading anyway, since it is the other
    defensible one.

    Only players holding the complete profile are scored. Percentiles arrive
    all-or-nothing -- a player short of the pool threshold has every one of them
    null -- but averaging whatever happens to be present would flatter a partial
    profile, so the count is checked rather than assumed.

    A caller wanting a single "best all-rounder" ranking out of this should
    think about whether the position's two sides really are equally the job,
    and should not assume the answer. Measured against the returns recorded
    from the league this app is played in, a defender's two sides both carry
    signal and their mean beats either alone. A midfielder's do not: Impact
    orders him at +0.76 and Ball-winning at +0.01, so `score` halves the only
    signal there is and drops a creator who does not tackle from first to
    forty-seventh. `score` is still a mean of the sides, because weighting one
    of them here would bake this season's evidence into the query layer; the
    app chooses which ordering to open on instead.
    """
    board = compare_board(min_minutes, per_90)
    columns = {stat: COMPARE_STATS[stat][0] for stat in POSITION_PROFILES[position]}
    return _side_scores(board, position, POSITION_PROFILES[position], columns)


def _side_scores(
    board: pl.DataFrame,
    position: str,
    profile: dict[str, str],
    columns: dict[str, str],
) -> pl.DataFrame:
    """Side means, flat mean and all-round score for one position of a
    percentile board. `profile` maps stat label -> side, `columns` stat label ->
    the board column whose `p_` percentile it reads. Shared by the FPL and the
    Mister boards; see `position_scores` for why each side gets one vote."""
    sides = list(dict.fromkeys(profile.values()))
    by_side: dict[str, list[str]] = {}
    for stat, side in profile.items():
        by_side.setdefault(side, []).append(f"p_{columns[stat]}")
    every = [c for cols in by_side.values() for c in cols]

    if board.is_empty() or any(c not in board.columns for c in every):
        return pl.DataFrame(
            schema={
                "fpl_id": pl.Int32,
                **{side: pl.Float64 for side in sides},
                "flat": pl.Float64,
                "score": pl.Float64,
            }
        )

    return (
        board.filter(pl.col("position") == position)
        .select(
            "fpl_id",
            *[pl.mean_horizontal(cols).alias(side) for side, cols in by_side.items()],
            pl.mean_horizontal(every).alias("flat"),
            pl.sum_horizontal(pl.col(c).is_not_null() for c in every).alias("_held"),
        )
        .filter(pl.col("_held") == len(profile))
        .drop("_held")
        .with_columns(pl.mean_horizontal(sides).alias("score"))
        .sort("score", descending=True, nulls_last=True)
    )


def compare_board(min_minutes: int = 90, per_90: bool = False) -> pl.DataFrame:
    """Season board with each metric's value and its percentile among peers.

    Percentiles are what makes a comparison readable: 0.42 xA means nothing on
    its own, but 83rd among midfielders places it. The pool is players at the
    same position clearing `min_minutes` — ranking a defender's threat against a
    striker's would flatter every striker, and leaving cameos in the pool would
    let one bright ten minutes outrank a season.

    Every player is returned, including those short of the threshold; they
    simply carry a null percentile, so you can still put a fringe player's raw
    numbers next to a regular's without silently ranking him against nobody.
    """
    board = player_board()
    if board.is_empty():
        return board

    per_90_expr = pl.col("minutes") / 90
    values = []
    for column, scalable in COMPARE_STATS.values():
        if not (per_90 and scalable):
            values.append(pl.col(column).cast(pl.Float64).alias(f"v_{column}"))
        elif f"{column}_per_90" in board.columns:
            values.append(pl.col(f"{column}_per_90").alias(f"v_{column}"))
        else:
            values.append(
                pl.when(pl.col("minutes") >= 90)
                .then(pl.col(column) / per_90_expr)
                .otherwise(None)
                .alias(f"v_{column}")
            )
    board = board.with_columns(values)

    return _rank_within_position(
        board, [(column, False) for column, _ in COMPARE_STATS.values()], min_minutes
    )


def _rank_within_position(
    board: pl.DataFrame, specs: list[tuple[str, bool]], min_minutes: int
) -> pl.DataFrame:
    """Add a `p_<column>` percentile for each `v_<column>` in `specs`, ranked
    within position among players clearing `min_minutes`. Everyone else keeps
    their row with a null percentile. `specs` pairs each column with whether
    lower is better, which ranks it on the negated value so 100 stays best."""
    pool = board.filter(pl.col("minutes") >= max(min_minutes, 1))
    if pool.is_empty():
        return board.with_columns(
            [pl.lit(None, pl.Float64).alias(f"p_{c}") for c, _ in specs]
        )

    # Rank counts non-nulls only, so the divisor has to as well or a metric with
    # gaps would top out below 100.
    def pct(column: str, lower_better: bool) -> pl.Expr:
        v = pl.col(f"v_{column}")
        v = -v if lower_better else v
        return (
            v.rank("average").over("position")
            / v.count().over("position")
            * 100
        ).alias(f"p_{column}")

    ranked = pool.select("fpl_id", *[pct(c, low) for c, low in specs])
    return board.join(ranked, on="fpl_id", how="left")


# --- the Mister board ------------------------------------------------------
# Everything below reads the league's own match lines: Sofascore's per-match
# stats as Mister stores them (`mister.matches()`), plus the Mister rating and
# points. Nothing from FPL beyond who a player is and what Mister values him at.

# What `mister_board` keeps from `player_board`: identity and the Mister market
# columns, never an FPL stat.
MISTER_IDENTITY = ["fpl_id", "web_name", "full_name", "team_id", "team_name",
                   "position", "status", *MISTER_COLUMNS]

# Season rates built from two summed counters. Not per-90 scaled — a share is
# already a rate — and null wherever the denominator is zero rather than a 0%
# that would read as a player who tried and failed every time.
MISTER_RATES: dict[str, tuple[str, str | tuple[str, str]]] = {
    "pass_pct": ("ss_accuratePass", "ss_totalPass"),
    "dribble_pct": ("ss_wonContest", "ss_totalContest"),
    "duel_pct": ("ss_duelWon", ("ss_duelWon", "ss_duelLost")),
    "aerial_pct": ("ss_aerialWon", ("ss_aerialWon", "ss_aerialLost")),
    "long_ball_pct": ("ss_accurateLongBalls", "ss_totalLongBalls"),
    "cross_pct": ("ss_accurateCross", "ss_totalCross"),
}

# Metrics the Mister profile ranks: label -> (column, per-90-able, lower is
# better). Labels are the short forms the matrix prints, since a side now holds
# up to nine columns. Rates, the rating and points per game are already
# normalised, so they are never divided by minutes again.
MISTER_STATS: dict[str, tuple[str, bool, bool]] = {
    "Avg rating": ("rating", False, False),
    "Points": ("points", True, False),
    "Pts/game": ("ppg", False, False),
    "Goals": ("ss_goals", True, False),
    "Assists": ("ss_goalAssist", True, False),
    "xG": ("ss_expectedGoals", True, False),
    "xA": ("ss_expectedAssists", True, False),
    "Key passes": ("ss_keyPass", True, False),
    "Big chances created": ("ss_bigChanceCreated", True, False),
    "Acc. passes": ("ss_accuratePass", True, False),
    "Pass %": ("pass_pct", False, False),
    "Acc. long balls": ("ss_accurateLongBalls", True, False),
    "Long ball %": ("long_ball_pct", False, False),
    "Acc. crosses": ("ss_accurateCross", True, False),
    "Cross %": ("cross_pct", False, False),
    "Dribbles": ("ss_wonContest", True, False),
    "Dribble %": ("dribble_pct", False, False),
    "Tackles": ("ss_totalTackle", True, False),
    "Intercept.": ("ss_interceptionWon", True, False),
    "Duels won": ("ss_duelWon", True, False),
    "Duel %": ("duel_pct", False, False),
    "Aerials won": ("ss_aerialWon", True, False),
    "Aerial %": ("aerial_pct", False, False),
    "Clearances": ("ss_totalClearance", True, False),
    "Blocks": ("ss_outfielderBlock", True, False),
    "Poss. lost": ("ss_possessionLostCtrl", True, True),
    "Errors": ("errors", True, True),
    "Shots on target": ("ss_onTargetScoringAttempt", True, False),
    "Big chances missed": ("ss_bigChanceMissed", True, True),
    "Touches": ("ss_touches", True, False),
    "Fouls won": ("ss_wasFouled", True, False),
}

# The profiles: label -> side, in drawing order. Three sides for a midfielder —
# what he returns, what he creates, what he wins back — and the same three for
# a defender with defending first, since that is the job.
#
# Possession lost and errors leading to a shot or goal are lower-is-better and
# their percentiles are inverted, so 100 is still the best on the chart.
MISTER_MIDFIELD_PROFILE: dict[str, str] = {
    "Avg rating": "Impact",
    "Goals": "Impact",
    "xG": "Impact",
    "Pts/game": "Impact",
    "Key passes": "Creativity",
    "Big chances created": "Creativity",
    "xA": "Creativity",
    "Acc. passes": "Creativity",
    "Pass %": "Creativity",
    "Acc. long balls": "Creativity",
    "Acc. crosses": "Creativity",
    "Dribbles": "Creativity",
    "Dribble %": "Creativity",
    "Tackles": "Ball-winning",
    "Intercept.": "Ball-winning",
    "Duels won": "Ball-winning",
    "Duel %": "Ball-winning",
    "Poss. lost": "Ball-winning",
}
MISTER_DEFENDER_PROFILE: dict[str, str] = {
    "Tackles": "Defending",
    "Intercept.": "Defending",
    "Clearances": "Defending",
    "Blocks": "Defending",
    "Aerials won": "Defending",
    "Duel %": "Defending",
    "Errors": "Defending",
    "Key passes": "Creativity",
    "xA": "Creativity",
    "Acc. passes": "Creativity",
    "Pass %": "Creativity",
    "Acc. long balls": "Creativity",
    "Acc. crosses": "Creativity",
    "Avg rating": "Impact",
    "Goals": "Impact",
    "Pts/game": "Impact",
}
# A forward: what he finishes, what he makes for others, and how much he is
# in the game — a striker who touches the ball, holds it up and draws fouls
# rates well even on a day he does not score. Big chances missed is
# lower-is-better (Sofascore docks it), inverted like the other negatives.
MISTER_FORWARD_PROFILE: dict[str, str] = {
    "Goals": "Finishing",
    "xG": "Finishing",
    "Shots on target": "Finishing",
    "Big chances missed": "Finishing",
    "Key passes": "Creativity",
    "xA": "Creativity",
    "Big chances created": "Creativity",
    "Dribbles": "Creativity",
    "Dribble %": "Creativity",
    "Avg rating": "Involvement",
    "Pts/game": "Involvement",
    "Touches": "Involvement",
    "Aerials won": "Involvement",
    "Duel %": "Involvement",
    "Fouls won": "Involvement",
}
MISTER_PROFILES: dict[str, dict[str, str]] = {
    "FWD": MISTER_FORWARD_PROFILE,
    "MID": MISTER_MIDFIELD_PROFILE,
    "DEF": MISTER_DEFENDER_PROFILE,
}


def mister_profile_sides(position: str) -> list[str]:
    """The sides a position's Mister profile splits into, in drawing order."""
    return list(dict.fromkeys(MISTER_PROFILES[position].values()))


def mister_board(matches: pl.DataFrame | None = None) -> pl.DataFrame:
    """Season totals from the league's own match lines, one row per player.

    Every `player_board` player is kept for identity and Mister value; one with
    no Mister rows has 0 matches and 0 minutes and nulls everywhere else, so he
    can be listed but never ranks. `position` is the one Mister scores him at
    (his latest match line), falling back to FPL's for a player with none — the
    goal bonus is paid on Mister's position, so that is the one to rank within.

    `minutes` here is Sofascore's minutes played, not FPL's, so the page's
    minutes filter and `peer_pool_minutes` both read the league's own number.
    `matches` counts appearances with minutes on the clock; `ppg` divides the
    Mister points by it.

    `matches` is injectable for tests and for back-testing on a slice of
    gameweeks.
    """
    if matches is None:
        from . import mister

        try:
            matches = mister.matches()
        except Exception:
            matches = pl.DataFrame()
    board = player_board()
    if board.is_empty():
        return board
    ident = board.select([c for c in MISTER_IDENTITY if c in board.columns])

    ss = [c for c in matches.columns if c.startswith("ss_")] if not matches.is_empty() else []
    if matches.is_empty() or "fpl_id" not in matches.columns:
        out = ident.with_columns(
            pl.lit(0, pl.Int64).alias("matches"), pl.lit(0.0).alias("minutes")
        )
        return out.sort("web_name")

    played = pl.col("ss_minutesPlayed").fill_null(0) > 0
    totals = (
        matches.filter(pl.col("fpl_id").is_not_null())
        .sort("gw")
        .group_by("fpl_id")
        .agg(
            pl.col("position").drop_nulls().last().alias("_mister_pos"),
            played.sum().cast(pl.Int64).alias("matches"),
            pl.col("ss_minutesPlayed").sum().cast(pl.Float64).alias("minutes"),
            pl.col("rating").mean().alias("rating"),
            pl.col("points").sum().cast(pl.Float64).alias("points"),
            *[pl.col(c).sum().cast(pl.Float64) for c in ss if c != "ss_minutesPlayed"],
        )
    )

    def ratio(num: str, den) -> pl.Expr:
        d = (
            pl.col(den[0]) + pl.col(den[1]) if isinstance(den, tuple) else pl.col(den)
        )
        return pl.when(d > 0).then(pl.col(num) / d * 100).otherwise(None)

    totals = totals.with_columns(
        pl.when(pl.col("matches") > 0)
        .then(pl.col("points") / pl.col("matches"))
        .otherwise(None)
        .alias("ppg"),
        (pl.col("ss_errorLeadToAShot") + pl.col("ss_errorLeadToAGoal")).alias("errors"),
        *[ratio(num, den).alias(name) for name, (num, den) in MISTER_RATES.items()],
    )
    return (
        ident.join(totals, on="fpl_id", how="left")
        .with_columns(
            pl.coalesce("_mister_pos", "position").alias("position"),
            pl.col("matches").fill_null(0),
            pl.col("minutes").fill_null(0.0),
        )
        .drop("_mister_pos")
        .sort("points", descending=True, nulls_last=True)
    )


def mister_compare_board(
    min_minutes: int = 90,
    per_90: bool = False,
    board: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """`mister_board` with a `v_` value and a `p_` percentile per MISTER_STATS
    metric, ranked within position among players clearing `min_minutes` of
    Sofascore minutes — the same rule as `compare_board`, on the league's own
    numbers. Per 90 is only taken from a full match up, as there."""
    board = mister_board() if board is None else board
    if board.is_empty():
        return board
    per_90_expr = pl.col("minutes") / 90
    values = []
    for column, scalable, _ in MISTER_STATS.values():
        if column not in board.columns:
            values.append(pl.lit(None, pl.Float64).alias(f"v_{column}"))
        elif per_90 and scalable:
            values.append(
                pl.when(pl.col("minutes") >= 90)
                .then(pl.col(column) / per_90_expr)
                .otherwise(None)
                .alias(f"v_{column}")
            )
        else:
            values.append(pl.col(column).cast(pl.Float64).alias(f"v_{column}"))
    board = board.with_columns(values)
    specs = list(dict.fromkeys((c, low) for c, _, low in MISTER_STATS.values()))
    return _rank_within_position(board, specs, min_minutes)


def mister_position_scores(
    position: str,
    min_minutes: int = 90,
    per_90: bool = False,
    board: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Each player's Mister side scores, flat mean and all-round score. Same
    construction as `position_scores`: each side averaged first, so a nine-
    column Creativity side does not outvote a four-column Impact one."""
    ranked = mister_compare_board(min_minutes, per_90, board)
    profile = MISTER_PROFILES[position]
    columns = {stat: MISTER_STATS[stat][0] for stat in profile}
    return _side_scores(ranked, position, profile, columns)


def _played_matches() -> pl.DataFrame:
    """team_id -> matches completed, from the fixture list.

    Has to come from fixtures, not from minutes: a club that has had someone
    sent off has played the same number of matches with fewer player-minutes,
    and every rate in the projection divides by this.
    """
    sched = latest_schedule()
    if sched.is_empty():
        return pl.DataFrame(schema={"team_id": pl.Int32, "matches": pl.UInt32})
    done = sched.filter(pl.col("finished"))
    if done.is_empty():
        return pl.DataFrame(schema={"team_id": pl.Int32, "matches": pl.UInt32})
    return (
        pl.concat(
            [
                done.select(pl.col("home_team_id").alias("team_id")),
                done.select(pl.col("away_team_id").alias("team_id")),
            ]
        )
        .group_by("team_id")
        .agg(pl.len().alias("matches"))
    )


def latest_schedule() -> pl.DataFrame:
    """The fixture list as of the most recent slow-loop write.

    The schedule is rewritten whole on every tick rather than appended to, so
    the newest capture is the truth — an earlier one may still show a fixture
    at a date it has since been moved from.
    """
    lf = store.scan("fixtures")
    latest = lf.select(pl.col("captured_at").max()).collect().item()
    if latest is None:
        return pl.DataFrame()
    return lf.filter(pl.col("captured_at") == latest).collect()


def upcoming_gameweeks(limit: int = 8) -> list[int]:
    """Gameweeks with at least one fixture still to be played."""
    sched = latest_schedule()
    if sched.is_empty():
        return []
    return (
        sched.filter(~pl.col("finished"))
        .select("gw")
        .unique()
        .sort("gw")
        .head(limit)["gw"]
        .to_list()
    )


def projections(gws: list[int] | None = None) -> pl.DataFrame:
    """Expected points per player per upcoming fixture.

    One row per fixture, so a double gameweek shows as two rows for the same
    player and a blank as none. The caller decides whether to sum them.
    """
    sched = latest_schedule()
    if sched.is_empty():
        return pl.DataFrame()

    upcoming = sched.filter(~pl.col("finished"))
    if gws:
        upcoming = upcoming.filter(pl.col("gw").is_in(gws))
    if upcoming.is_empty():
        return pl.DataFrame()

    players = player_board()
    if players.is_empty():
        return pl.DataFrame()

    return project.expected_points(players, upcoming, _played_matches())


def league_projections(gws: list[int] | None = None) -> pl.DataFrame:
    """Expected points per player per upcoming fixture, under BeManager scoring.

    Same shape as `projections`, from the same three inputs, but scored through
    the Sofascore rating band table rather than FPL's event tariff. Keeping
    both is the point: where they disagree is where the league being played
    diverges from the one this data was published for.
    """
    sched = latest_schedule()
    if sched.is_empty():
        return pl.DataFrame()
    upcoming = sched.filter(~pl.col("finished"))
    if gws:
        upcoming = upcoming.filter(pl.col("gw").is_in(gws))
    if upcoming.is_empty():
        return pl.DataFrame()
    players = player_board()
    if players.is_empty():
        return pl.DataFrame()
    return league.expected_points(players, upcoming, _played_matches())


def team_strength() -> pl.DataFrame:
    """The club ratings the projection is built on, for inspection.

    Worth surfacing rather than hiding: a projection that looks wrong is
    usually a club rating that looks wrong, and this is where you see it.
    """
    players = player_board()
    if players.is_empty():
        return pl.DataFrame()
    gws = upcoming_gameweeks(1)
    ratings = project.team_ratings(
        players, _played_matches(), before_gw=gws[0] if gws else None
    )
    if ratings.is_empty():
        return ratings
    names = (
        players.select("team_id", "team_name").unique(subset=["team_id"])
    )
    return ratings.join(names, on="team_id", how="left").sort("attack", descending=True)


def next_kickoff() -> datetime | None:
    """When the next unplayed fixture starts, or None if the season is over."""
    sched = latest_schedule()
    if sched.is_empty():
        return None
    ahead = sched.filter(~pl.col("started") & pl.col("kickoff_time").is_not_null())
    if ahead.is_empty():
        return None
    return ahead["kickoff_time"].min()


def recent_results(limit: int = 10) -> pl.DataFrame:
    """Finished fixtures, most recent first.

    Read from the schedule rather than fixture_snapshots: the live loop only
    writes while a match is in progress, so between gameweeks the snapshot
    tables are empty and this is the only record of what has been played.
    """
    sched = latest_schedule()
    if sched.is_empty():
        return sched
    return (
        sched.filter(pl.col("finished"))
        .sort("kickoff_time", descending=True, nulls_last=True)
        .head(limit)
    )


def next_fixtures(limit: int = 10) -> pl.DataFrame:
    """Fixtures not yet kicked off, soonest first."""
    sched = latest_schedule()
    if sched.is_empty():
        return sched
    return (
        sched.filter(~pl.col("started"))
        .sort("kickoff_time", nulls_last=True)
        .head(limit)
    )
