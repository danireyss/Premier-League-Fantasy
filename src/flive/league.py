"""Expected points under BeManager scoring.

`project.py` models FPL: a sum of paid events, where a goal is five points and
the arithmetic is addition. This league works differently. It converts the
Sofascore match rating through a fixed band table and pays a goal bonus on top,
which changes what is worth owning:

  * Involvement beats end product. The rating assesses a performance rather
    than tallying paid events, so a midfielder who creates and tackles all
    afternoon rates well having scored nothing.
  * A bad game costs you. The table runs to -4, and errors, missed big chances
    and lost challenges all drag a rating down. FPL has no floor below zero.
  * Short appearances are cheap rather than wasted. Sofascore rates a player
    from ten minutes, starting from 6.5 like everyone else, so a substitute who
    does nothing wrong banks the baseline.
  * Goals still matter enormously — the bonus is paid on top of a rating the
    goal has already lifted.

So the model projects a *rating*, converts it through the table, and adds the
bonus. Because the table is a step function, the conversion integrates a
distribution across the bands rather than looking up a point estimate: with
bands 0.2 wide, a projection sitting on an edge is worth close to a point
either way.

    xP = P(features) x E[band points | rating ~ N(mu, sigma)]
         + goal bonus x xG + assist bonus x xA

## What this model can and cannot do

Sofascore publishes the shape of its system but not its weights, and states
that its algorithm "assigns a value to each offensive, defensive, and
goalkeeping action based on its context and impact" — a progressive pass is
not a backwards one. A fixed per-action tariff cannot represent that. So the
structural estimate here is a cold start, not a reconstruction, and it is
wrong in a way no amount of tuning fixes.

It is also blind, and `FACTORS` below says exactly how blind. Sofascore names
sixteen key factors; against the 109 fields bootstrap-static publishes, six
have a direct counter, two have only a proxy, three arrive bundled inside a
summed column, and five have no counter of any kind.

Two things follow. Four of the five missing factors are negatives — errors
leading to goals, penalties conceded, unsuccessful dribbles and lost
challenges — so the model sees most of what lifts a rating and little of what
drags one down, and runs optimistic by construction. And the three bundled
ones are a clearance off the line, a last-man tackle and a diving save: all
high-value *specific* actions that reach this feed as ordinary clearances,
tackles and saves. The context Sofascore weights most heavily is precisely the
context this feed flattens away.

One level up, the same gap by category: of shooting, passing, dribbling,
defending and goalkeeping, the feed carries no pass count, no accuracy, no
dribble attempts and no duels at all.

`mu` used to blend that structural estimate with the player's raw mean rating
(`config.OBSERVED_PRIOR_MATCHES`). Once the league's own ratings were in, the
walk-forward backtest showed the blend losing to the league mean of earlier
ratings, so `rating_mu` and `rating_sigma` now come from `rating_model`: a
position x start/cameo mixture fitted to the recorded ratings, with an
empirical-Bayes player effect and a fixture-context term (see that module and
`config.RATING_MODEL`). The structural estimate is still computed — its
`r_*` components are what the UI breaks a rating into, and `structural_mu`
stays in the output — but it no longer sets the number. RATING_MODEL =
"structural" restores the old blend.

Source for every [DOC] constant: https://corporate.sofascore.com/about/rating
"""

from __future__ import annotations

import io
import math

import numpy as np
import polars as pl

from . import config as _config
from . import project, store
from .config import (
    TEAM_NEWS,
    ASSIST_BONUS,
    FIT_MIN_ROWS,
    GOAL_BONUS,
    GOAL_BONUS_BY_POSITION,
    INFLUENCE_MIN_MINUTES,
    MIN_RATED_MINUTES,
    OBSERVED_PRIOR_MATCHES,
    RATING_BANDS,
    RATING_CEILING,
    RATING_CLEAN_SHEET,
    RATING_FLOOR,
    RATING_INFLUENCE_CAP,
    RATING_KEEPER_BASE,
    RATING_MIXTURE_POINTS,
    RATING_MODEL,
    RATING_PER_ASSIST,
    RATING_PER_BIG_CHANCE,
    RATING_PER_CONCEDED,
    RATING_PER_DEF_ACTION,
    RATING_PER_GOAL,
    RATING_PER_INFLUENCE,
    RATING_PER_OWN_GOAL,
    RATING_PER_PEN_MISS,
    RATING_PER_PEN_SAVE,
    RATING_PER_RED,
    RATING_PER_SAVE,
    RATING_PER_XG_MISS,
    RATING_PER_YELLOW,
    RATING_SIGMA_BASE,
    RATING_SIGMA_MINUTES,
    RATING_START,
    RED_CARD_PENALTY,
    TOP_BAND_POINTS,
)

# Rating at or above which a return is "excellent" on the league's table (10+),
# and below which it goes negative.
EXCELLENT_FROM = 7.95
NEGATIVE_BELOW = 5.95


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    """P(Z <= z) for standard normal Z.

    Abramowitz & Stegun 7.1.26, accurate to ~1.5e-7 — far tighter than the
    weights feeding it deserve, and it keeps the dependencies at numpy, which
    polars already brings.
    """
    a = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)
    p = 0.3275911
    x = z / math.sqrt(2.0)
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + p * ax)
    poly = ((((a[4] * t + a[3]) * t + a[2]) * t + a[1]) * t + a[0]) * t
    return 0.5 * (1.0 + sign * (1.0 - poly * np.exp(-ax * ax)))


def band_points(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Expected league points from a rating distributed N(mu, sigma).

    The table is a step function, so the expectation is the sum over bands of
    (points in band) x (probability of landing in it). Taking the points for
    E[rating] instead is wrong by a band or more wherever the distribution
    straddles an edge, which at this width is most of them.
    """
    edges = np.array([edge for edge, _ in RATING_BANDS], dtype=float)
    points = np.array([pts for _, pts in RATING_BANDS] + [TOP_BAND_POINTS], dtype=float)
    sigma = np.clip(sigma, 1e-6, None)
    cdf = _norm_cdf((edges[None, :] - mu[:, None]) / sigma[:, None])
    lower = np.concatenate([np.zeros((len(mu), 1)), cdf], axis=1)
    upper = np.concatenate([cdf, np.ones((len(mu), 1))], axis=1)
    return ((upper - lower) * points[None, :]).sum(axis=1)


def _tail(mu: np.ndarray, sigma: np.ndarray, threshold: float, above: bool) -> np.ndarray:
    sigma = np.clip(sigma, 1e-6, None)
    below = _norm_cdf((threshold - mu) / sigma)
    return 1.0 - below if above else below


def _rate(column: str) -> pl.Expr:
    """A season total as a per-90 rate, zero below a full match of evidence."""
    return (
        pl.when(pl.col("minutes") >= 90)
        .then(pl.col(column).fill_null(0.0) * 90.0 / pl.col("minutes"))
        .otherwise(0.0)
        .fill_null(0.0)
    )


def _scores() -> pl.DataFrame:
    """`league_scores`, one row per (gw, fpl_id): the latest capture wins.

    The table is append-only, so re-importing a gameweek writes a second copy
    of every row. Readers dedupe here rather than the writer deleting, which
    keeps a correction as simple as importing again.
    """
    try:
        scores = store.scan("league_scores").collect()
    except Exception:
        return store.empty("league_scores")
    if scores.is_empty():
        return scores
    return (
        scores.sort("captured_at")
        .group_by(["gw", "fpl_id"], maintain_order=True)
        .agg(pl.all().last())
    )


_OBS_SCHEMA = {"fpl_id": pl.Int32, "obs_mean": pl.Float64,
               "obs_n": pl.UInt32, "obs_sd": pl.Float64}


def observed_ratings() -> pl.DataFrame:
    """Each player's recorded ratings: mean, count and spread.

    This is the half of `expected_points` that is evidence rather than
    assumption. Empty until returns are entered.

    A points-only return carries a rating *interval* (one band of the table)
    rather than a rating. Until Phase 3 scores those with a proper interval
    likelihood, this stop-gap counts the interval's midpoint as the rating —
    within a tenth of the truth for every band but the wide top and bottom
    ones, and unbiased only if ratings spread evenly across a band.
    """
    scores = _scores()
    if scores.is_empty():
        return pl.DataFrame(schema=_OBS_SCHEMA)
    value = pl.coalesce(
        pl.col("rating"), (pl.col("rating_lo") + pl.col("rating_hi")) / 2.0
    ).alias("_r")
    frame = scores.with_columns(value).filter(pl.col("_r").is_not_null())
    if frame.is_empty():
        return pl.DataFrame(schema=_OBS_SCHEMA)
    return (
        frame.group_by("fpl_id")
        .agg(
            pl.col("_r").mean().alias("obs_mean"),
            pl.len().alias("obs_n"),
            pl.col("_r").std().alias("obs_sd"),
        )
        .cast(_OBS_SCHEMA)
    )


def expected_points(
    players: pl.DataFrame,
    schedule: pl.DataFrame,
    played: pl.DataFrame,
    obs: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """One row per player per upcoming fixture, rating and points broken out.

    Shares its shape and its three inputs with `project.expected_points`, so
    the two are swappable and directly comparable.

    `obs` is the per-player observed-ratings frame (columns as
    `observed_ratings`), joined on for display (obs_mean, obs_n) and used by
    the "structural" fallback. Left as None it is read from the store; the
    backtest passes one built from earlier gameweeks only.

    The fitted rating reads the store itself, cut off at the earliest
    gameweek in `schedule`: every rating, minute and fixture with gw below it
    and nothing else. That is what keeps a backtest of gameweek g leak-free
    with no extra argument, and it is fitted once per cutoff and data state
    (`rating_model.fitted` is memoised), so app reruns do not refit.
    """
    ratings = project.team_ratings(players, played, before_gw=int(schedule["gw"].min()))
    if ratings.is_empty():
        return pl.DataFrame()
    fixtures = project.fixture_goals(schedule, ratings)
    if fixtures.is_empty():
        return pl.DataFrame()

    # Recency-weighted minutes, cut off at the same gameweek as the rating fit.
    mins = project.minutes_model(players, played, before_gw=int(schedule["gw"].min()))
    df = mins.join(
        fixtures.drop("xg_pm", "xgc_pm", "attack", "defence"), on="team_id", how="inner"
    )
    # Lineup and injury news FPL's flags miss (team_news.py), per gameweek.
    if TEAM_NEWS and not df.is_empty():
        from . import team_news

        df = team_news.apply(df)
    if df.is_empty():
        return df

    share = (pl.col("xmins") / 90.0).clip(0.0, 1.0)
    keeper = pl.col("position") == "GKP"
    back = pl.col("position").is_in(["GKP", "DEF"])

    # A typical player's Influence per 90 in each position, so the term below
    # measures distance from a peer rather than a raw figure whose scale is
    # meaningless across roles.
    baseline = (
        players.filter(pl.col("minutes") >= INFLUENCE_MIN_MINUTES)
        .with_columns((pl.col("influence") * 90.0 / pl.col("minutes")).alias("_i90"))
        .group_by("position")
        .agg(pl.col("_i90").median().alias("infl_baseline"))
    )
    df = df.join(baseline, on="position", how="left")

    df = df.with_columns(
        (pl.col("xg_per_90").fill_null(0.0) * share * pl.col("attack_multiplier")).alias("xg_next"),
        (pl.col("xa_per_90").fill_null(0.0) * share * pl.col("attack_multiplier")).alias("xa_next"),
        _rate("defensive_contribution").alias("def_per_90"),
        _rate("influence").alias("infl_90"),
        # Sofascore rewards *creating a big chance*. FPL publishes no big-chance
        # count, so creativity — Opta's chance-creation index — stands in,
        # scaled to roughly a chance-per-match magnitude.
        (_rate("creativity") / 30.0).alias("chances_per_90"),
        _rate("saves").alias("saves_own_90"),
        _rate("yellow_cards").alias("yellow_90"),
        _rate("red_cards").alias("red_90"),
        _rate("own_goals").alias("og_90"),
        _rate("penalties_missed").alias("penmiss_90"),
        _rate("penalties_saved").alias("pensave_90"),
        # Big chances missed are an explicit negative. xG minus goals is the
        # only handle the feed offers, and it assumes the shortfall persists at
        # the rate it has run at — a strong claim, and the first thing recorded
        # ratings will challenge.
        (
            pl.when(pl.col("minutes") >= 90)
            .then(
                (pl.col("xg").fill_null(0.0) - pl.col("goals_scored").fill_null(0)).clip(0.0, None)
                * 90.0 / pl.col("minutes")
            )
            .otherwise(0.0).fill_null(0.0)
        ).alias("miss_90"),
        ((-pl.col("xg_against")).exp() * pl.col("p60")).alias("p_clean_sheet"),
        # Sofascore rates from ten minutes, so almost anyone who features gets
        # one. This is the share of a match's worth of actions a player is
        # expected to contribute, used to scale the rate-based terms only.
        (pl.col("xmins") / 90.0).clip(0.0, 1.0).alias("action_share"),
    )

    df = df.with_columns(
        (pl.col("xg_next") * RATING_PER_GOAL).alias("r_goals"),
        (pl.col("xa_next") * RATING_PER_ASSIST).alias("r_assists"),
        (pl.col("chances_per_90") * pl.col("action_share")
         * pl.col("attack_multiplier") * RATING_PER_BIG_CHANCE).alias("r_chances"),
        (pl.col("def_per_90") * pl.col("action_share") * RATING_PER_DEF_ACTION).alias("r_defending"),
        # Guarded on infl_90 being positive: `_rate` returns zero below a full
        # match of evidence, and subtracting the baseline from that would read
        # as a strongly below-par player rather than as an unknown one.
        (
            pl.when(pl.col("infl_90") > 0.0)
            .then(
                (pl.col("infl_90") - pl.col("infl_baseline").fill_null(pl.col("infl_90")))
                * pl.col("action_share")
                * pl.col("position").replace_strict(RATING_PER_INFLUENCE, default=0.0)
            )
            .otherwise(0.0)
            .clip(-RATING_INFLUENCE_CAP, RATING_INFLUENCE_CAP)
        ).alias("r_influence"),
        (
            pl.when(back)
            .then(
                pl.col("p_clean_sheet") * RATING_CLEAN_SHEET
                + pl.col("xg_against") * pl.col("action_share") * RATING_PER_CONCEDED
                # Keepers only: the floor the position is rated from.
                + pl.when(keeper)
                .then(RATING_KEEPER_BASE * pl.col("action_share"))
                .otherwise(0.0)
            ).otherwise(0.0)
        ).alias("r_keeping"),
        (
            pl.when(keeper)
            .then(
                pl.col("saves_own_90") * pl.col("action_share")
                * pl.col("defence_multiplier") * RATING_PER_SAVE
                # A named factor in its own right, and the one of the sixteen
                # that was available in the feed and going unused.
                + pl.col("pensave_90") * pl.col("action_share") * RATING_PER_PEN_SAVE
            )
            .otherwise(0.0)
        ).alias("r_saves"),
        (pl.col("miss_90") * pl.col("action_share") * RATING_PER_XG_MISS).alias("r_misses"),
        (
            (
                pl.col("yellow_90") * RATING_PER_YELLOW
                + pl.col("red_90") * RATING_PER_RED
                + pl.col("og_90") * RATING_PER_OWN_GOAL
                + pl.col("penmiss_90") * RATING_PER_PEN_MISS
            ) * pl.col("action_share")
        ).alias("r_penalties"),
    )

    parts = ["r_goals", "r_assists", "r_chances", "r_defending", "r_influence",
             "r_keeping", "r_saves", "r_misses", "r_penalties"]
    df = df.with_columns(
        # [DOC] Everyone starts at 6.5 and moves from it.
        pl.lit(RATING_START).alias("r_start"),
        pl.sum_horizontal(parts).alias("r_delta"),
    ).with_columns(
        (pl.col("r_start") + pl.col("r_delta"))
        .clip(RATING_FLOOR, RATING_CEILING).alias("structural_mu")
    )

    # Blend in whatever the player's own recorded ratings say. With none, the
    # weight is zero and this is the structural estimate alone.
    if obs is None:
        obs = observed_ratings()
    if obs.is_empty():
        df = df.with_columns(
            pl.lit(None, pl.Float64).alias("obs_mean"),
            pl.lit(0, pl.UInt32).alias("obs_n"),
        )
    else:
        df = df.join(obs.select("fpl_id", "obs_mean", "obs_n"), on="fpl_id", how="left")
        df = df.with_columns(pl.col("obs_n").fill_null(0))

    if RATING_MODEL == "fitted":
        df = _fitted_rating(df, schedule, players)
    else:
        df = _structural_blend(df)
    return finish(df)


def _structural_blend(df: pl.DataFrame) -> pl.DataFrame:
    """The pre-Phase-3 rating: the structural estimate, blended with the
    player's raw mean rating at OBSERVED_PRIOR_MATCHES. Kept as the
    RATING_MODEL = "structural" fallback and for the backtest's comparison."""
    df = df.with_columns(
        (
            pl.col("obs_n").cast(pl.Float64)
            / (pl.col("obs_n").cast(pl.Float64) + OBSERVED_PRIOR_MATCHES)
        ).fill_null(0.0).alias("obs_weight")
    ).with_columns(
        (
            pl.col("obs_weight") * pl.col("obs_mean").fill_null(RATING_START)
            + (1.0 - pl.col("obs_weight")) * pl.col("structural_mu")
        ).clip(RATING_FLOOR, RATING_CEILING).alias("rating_mu"),
        (
            RATING_SIGMA_BASE + RATING_SIGMA_MINUTES * (pl.col("xmins") / 90.0).clip(0.0, 1.0)
        ).alias("rating_sigma"),
    )
    mu = df["rating_mu"].to_numpy()
    sigma = df["rating_sigma"].to_numpy()
    return df.with_columns(
        pl.Series("pts_rating_raw", band_points(mu, sigma)),
        pl.Series("p_excellent", _tail(mu, sigma, EXCELLENT_FROM, above=True)),
        pl.Series("p_negative", _tail(mu, sigma, NEGATIVE_BELOW, above=False)),
    )


def _fitted_rating(df: pl.DataFrame, schedule: pl.DataFrame, players: pl.DataFrame) -> pl.DataFrame:
    """rating_mu/rating_sigma from `rating_model`, fitted on every rating
    recorded before the earliest gameweek in `schedule` — so a backtest of
    gameweek g sees gw < g only, and the app sees everything played."""
    from . import rating_model

    gws = schedule["gw"].drop_nulls() if "gw" in schedule.columns else pl.Series([], dtype=pl.Int32)
    if gws.is_empty():
        return _structural_blend(df)
    fit_ = rating_model.fitted(int(gws.min()), players.select("fpl_id", "position"))
    df = rating_model.predict(fit_, df).with_columns(
        pl.col("rating_mu").clip(RATING_FLOOR, RATING_CEILING)
    )
    mu, sigma = df["rating_mu"].to_numpy(), df["rating_sigma"].to_numpy()
    if RATING_MIXTURE_POINTS:
        # Integrate the start/cameo mixture, each component with the shape
        # of its own residuals, rather than the moment-matched normal: the two
        # components sit ~0.35 apart with very different spreads, and ratings
        # are right-skewed — a normal puts too little above 8 and too much
        # below 6, exactly the two tails the league pays and docks for.
        edges = np.array([edge for edge, _ in RATING_BANDS], dtype=float)
        points = np.array([pts for _, pts in RATING_BANDS] + [TOP_BAND_POINTS], dtype=float)
        cdf = rating_model.distribution(fit_, df, np.concatenate([edges, [EXCELLENT_FROM, NEGATIVE_BELOW]]))
        band_cdf = cdf[:, : len(edges)]
        lower = np.concatenate([np.zeros((df.height, 1)), band_cdf], axis=1)
        upper = np.concatenate([band_cdf, np.ones((df.height, 1))], axis=1)
        probs = np.clip(upper - lower, 0.0, None)
        return df.with_columns(
            pl.Series("pts_rating_raw", (probs * points[None, :]).sum(axis=1)),
            pl.Series("p_excellent", 1.0 - cdf[:, -2]),
            pl.Series("p_negative", cdf[:, -1]),
            # The same distribution band by band, bottom band first, for the
            # drill-down histogram: sum(points x prob) is pts_rating_raw.
            pl.Series("band_probs", probs.tolist(), dtype=pl.List(pl.Float64)),
        )
    return df.with_columns(
        pl.Series("pts_rating_raw", band_points(mu, sigma)),
        pl.Series("p_excellent", _tail(mu, sigma, EXCELLENT_FROM, above=True)),
        pl.Series("p_negative", _tail(mu, sigma, NEGATIVE_BELOW, above=False)),
    )


def finish(df: pl.DataFrame) -> pl.DataFrame:
    """Points from a frame that already carries the rating's pts_rating_raw:
    the availability-weighted rating points, the goal bonus, the red-card cost
    and their total `xp`. Shared with the backtest's reference models so every
    variant is turned into points the same way."""
    # [DOC] Ten minutes are needed for a rating at all, so a player who is not
    # expected to reach them has no rating to convert.
    rated = pl.col("xmins") >= MIN_RATED_MINUTES
    # Fit is not the same as on the pitch: an unused sub scores 0. Weight the
    # rating points by P(rated | p_start) as well as fitness, when the frame
    # carries p_start (the reference models don't).
    p_on = pl.col("p_play")
    knots = getattr(_config, "RATED_GIVEN_START", None)
    if knots is not None and "p_start" in df.columns:
        xs, ys = (np.asarray(k, dtype=float) for k in knots)
        p_on = p_on * pl.col("p_start").fill_null(0.0).map_batches(
            lambda s: pl.Series(np.interp(s.to_numpy(), xs, ys)), return_dtype=pl.Float64
        )
    return df.with_columns(
        pl.when(rated)
        .then(p_on * pl.col("pts_rating_raw"))
        .otherwise(0.0)
        .alias("pts_rating"),
        (
            pl.col("xg_next")
            * pl.col("position").replace_strict(
                GOAL_BONUS_BY_POSITION, default=GOAL_BONUS, return_dtype=pl.Float64
            )
        ).alias("pts_goal_bonus"),
        (pl.col("xa_next") * ASSIST_BONUS).alias("pts_assist_bonus"),
        # The league docks points outright for a red, on top of what the card
        # does to the rating; rare, but a real expected cost for some players.
        (pl.col("red_90") * pl.col("action_share") * pl.col("p_play") * RED_CARD_PENALTY)
        .alias("pts_cards"),
    ).with_columns(
        pl.sum_horizontal("pts_rating", "pts_goal_bonus", "pts_assist_bonus", "pts_cards").alias("xp")
    ).sort("xp", descending=True, nulls_last=True)


# Rating components in the order the UI stacks them, mapped to the factors
# Sofascore names. Everything below the baseline is something it calls a
# positive; the last two are the only negatives the FPL feed can see.
RATING_COMPONENTS: dict[str, str] = {
    "r_start": "Baseline 6.5",
    "r_goals": "Goals",
    "r_assists": "Assists",
    "r_chances": "Chances created",
    "r_defending": "Defending",
    "r_keeping": "Clean sheet",
    "r_saves": "Saves",
    "r_misses": "Chances missed",
    "r_penalties": "Cards & errors",
}
POINT_COMPONENTS: dict[str, str] = {
    "pts_rating": "Rating",
    "pts_goal_bonus": "Goal bonus",
    # The league pays no assist bonus, so `pts_assist_bonus` is always zero
    # and is left off; the red-card deduction is the third thing it pays.
    "pts_cards": "Red cards",
}

# Sofascore's sixteen named key factors against what this feed can supply.
# Status is one of:
#   modelled — a direct counter exists and the model uses it
#   proxy    — no counter; something related stands in, with a guessed weight
#   bundled  — the action is real but arrives summed with lesser ones and
#              cannot be separated, so its extra value is lost
#   missing  — no counter of any kind anywhere in the FPL API
#
# The tally is six modelled, two proxied, three bundled and five missing. Four
# of the five missing are negatives, which is the mechanical reason this model
# runs optimistic: it can see most of what lifts a rating and little of what
# drags one down.
FACTORS: list[tuple[str, str, str, str]] = [
    ("+", "Scoring a goal", "modelled", "xG x fixture multiplier"),
    ("+", "Providing an assist", "modelled", "xA x fixture multiplier"),
    ("+", "Creating a big chance", "proxy", "creativity — no big-chance counter"),
    ("+", "Penalty save", "modelled", "penalties_saved"),
    ("+", "Clearance off the line", "bundled", "inside clearances_blocks_interceptions"),
    ("+", "Successful last-man tackle", "bundled", "inside tackles"),
    ("+", "Penalty awarded", "missing", "no counter in the FPL API"),
    ("+", "Successful diving save", "bundled", "inside saves"),
    ("-", "Receiving a red card", "modelled", "red_cards"),
    ("-", "Scoring an own goal", "modelled", "own_goals"),
    ("-", "Committing a penalty", "missing", "no counter in the FPL API"),
    ("-", "Error leading to a goal", "missing", "no counter in the FPL API"),
    ("-", "Big chance missed", "proxy", "xG minus goals — no big-chance counter"),
    ("-", "Penalty miss", "modelled", "penalties_missed"),
    ("-", "Unsuccessful dribbles", "missing", "no counter in the FPL API"),
    ("-", "Lost challenges", "missing", "no counter in the FPL API"),
]

# The same thing one level up: Sofascore's five scoring categories.
COVERAGE: dict[str, tuple[bool, str]] = {
    "Shooting": (True, "xG, goals and threat"),
    "Defending": (True, "tackles, recoveries, clearances, blocks, interceptions"),
    "Goalkeeping": (True, "saves, penalty saves, goals conceded, clean sheets"),
    "Passing": (False, "no pass count or accuracy anywhere in the FPL API"),
    "Dribbling": (False, "no dribble or duel counter anywhere in the FPL API"),
}


def factor_table() -> pl.DataFrame:
    """The sixteen factors and how each is handled, for the UI."""
    return pl.DataFrame(
        [{"": sign, "Factor": name, "Status": status, "Built from": src}
         for sign, name, status, src in FACTORS]
    )


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

_BAND_TOL = 1e-9


def _band_table() -> list[tuple[float, float, int]]:
    """The band table as continuous (lo, hi, points) rows, bottom to top."""
    out: list[tuple[float, float, int]] = []
    lo = RATING_FLOOR
    for hi, pts in RATING_BANDS:
        out.append((lo, hi, pts))
        lo = hi
    out.append((lo, RATING_CEILING, TOP_BAND_POINTS))
    return out


def goal_bonus(position: str | None) -> float:
    """What the league pays per goal for a player listed at `position`."""
    return GOAL_BONUS_BY_POSITION.get(position or "", GOAL_BONUS)


def rating_interval(
    points: float, goals: float = 0, assists: float = 0, position: str | None = None
) -> tuple[float, float] | None:
    """The rating range [lo, hi) a points return implies, or None.

    Points minus the goal and assist bonuses is what the band table paid, and
    each band pays a distinct amount, so that remainder pins the rating to one
    band. None means it pins it to nothing: the remainder is fractional or
    pays no band. Either is evidence that the league scores differently from
    `config` — a captain multiplier, a clean-sheet bonus, a different assist
    bonus — rather than noise, which is why callers report these rows instead
    of rounding them into a band.
    """
    if points is None:
        return None
    band_pts = (
        float(points)
        - goal_bonus(position) * float(goals or 0)
        - ASSIST_BONUS * float(assists or 0)
    )
    if abs(band_pts - round(band_pts)) > _BAND_TOL:
        return None
    target = int(round(band_pts))
    for lo, hi, pts in _band_table():
        if pts == target:
            return (lo, hi)
    return None


def points_for(rating: float) -> int | None:
    """What the band table pays for a rating (no bonuses)."""
    if rating is None:
        return None
    for lo, hi, pts in _band_table():
        if lo <= rating < hi:
            return pts
    if rating == RATING_CEILING:
        return TOP_BAND_POINTS
    if 0.0 <= rating < RATING_FLOOR:
        return RATING_BANDS[0][1]
    return None


def _lookup(board: pl.DataFrame, column: str) -> dict[str, set[tuple[int, str]]]:
    out: dict[str, set[tuple[int, str]]] = {}
    if column not in board.columns:
        return out
    for fid, key, name in zip(board["fpl_id"].to_list(), board[column].to_list(),
                              board["web_name"].to_list()):
        if key:
            out.setdefault(str(key).casefold().strip(), set()).add((int(fid), name))
    return out


def resolve_names(frame, board: pl.DataFrame, gw: int | None = None) -> tuple[list[dict], list[str]]:
    """Turn typed rows into `league_scores` rows, reporting names that missed.

    Matching is case-folded: an exact web_name first, then an exact full name,
    then a substring of either that finds exactly one player. Free text keeps
    entering a gameweek from being fifteen trips through a six-hundred-name
    dropdown; the cost is saying plainly when a name found nobody — or more
    than one player — rather than dropping or guessing it.

    Each row's own `gw` column wins over the `gw` argument, so one call can
    resolve a whole season's import.
    """
    if board is None or board.is_empty():
        return [], []
    frame = frame if isinstance(frame, pl.DataFrame) else pl.from_pandas(frame)
    by_web = _lookup(board, "web_name")
    by_full = _lookup(board, "full_name")
    rows: list[dict] = []
    unmatched: list[str] = []
    for r in frame.iter_rows(named=True):
        typed = str(r.get("player") or "").strip()
        if not typed or (r.get("points") is None and r.get("rating") is None):
            continue
        row_gw = r.get("gw") if r.get("gw") is not None else gw
        if row_gw is None:
            unmatched.append(f"{typed} (no gameweek)")
            continue
        key = typed.casefold()
        hits = by_web.get(key, set())
        if len(hits) != 1:
            hits = by_full.get(key, hits)
        if len(hits) != 1:
            hits = {v for d in (by_web, by_full) for k, vs in d.items() if key in k for v in vs}
        if len(hits) != 1:
            unmatched.append(typed if not hits else f"{typed} (matches {len(hits)} players)")
            continue
        fid, name = next(iter(hits))
        rows.append({
            "gw": int(row_gw), "fpl_id": fid, "web_name": name,
            "points": float(r["points"]) if r.get("points") is not None else None,
            "rating": float(r["rating"]) if r.get("rating") is not None else None,
            "player": typed,
        })
    return rows, unmatched


def parse_table(text: str) -> pl.DataFrame:
    """A pasted or uploaded CSV/TSV as a frame of strings.

    Tab-separated if the header line has a tab — what copying from a
    spreadsheet or a web table produces — otherwise comma-separated.
    """
    text = text.strip("﻿\n\r ")
    if not text:
        return pl.DataFrame()
    sep = "\t" if "\t" in text.splitlines()[0] else ","
    return pl.read_csv(io.StringIO(text), separator=sep, infer_schema=False,
                       truncate_ragged_lines=True)


def _match_stats(keys: pl.DataFrame) -> pl.DataFrame:
    """Goals and assists per (gw, fpl_id) for the keys asked about.

    The per-match FPL history is the source of record. The live snapshots
    stand in for anything it lacks — they only reach back to when the daemon
    started, but cover the gameweek just played before a history refresh.
    A double gameweek sums both fixtures, as the league's points would.
    """
    schema = {"gw": pl.Int32, "fpl_id": pl.Int32, "goals": pl.Float64, "assists": pl.Float64}
    parts: list[pl.DataFrame] = []
    try:
        from . import history  # Task A's module; may not exist or be empty yet

        hist = history.matches()
        hist = hist.collect() if isinstance(hist, pl.LazyFrame) else hist
        if hist is not None and not hist.is_empty():
            if {"captured_at", "fixture_id"} <= set(hist.columns):
                hist = (hist.sort("captured_at")
                        .group_by(["gw", "fpl_id", "fixture_id"]).agg(pl.all().last()))
            parts.append(
                hist.group_by(["gw", "fpl_id"]).agg(
                    pl.col("goals_scored").fill_null(0).sum().alias("goals"),
                    pl.col("assists").fill_null(0).sum().alias("assists"),
                ).cast(schema)
            )
    except Exception:
        pass
    try:
        snaps = (
            store.scan("player_snapshots").sort("captured_at")
            .group_by(["gw", "fixture_id", "fpl_id"]).agg(pl.all().last())
            .group_by(["gw", "fpl_id"]).agg(
                pl.col("goals_scored").fill_null(0).sum().alias("goals"),
                pl.col("assists").fill_null(0).sum().alias("assists"),
            ).collect().cast(schema)
        )
        if parts:
            snaps = snaps.join(parts[0], on=["gw", "fpl_id"], how="anti")
        parts.append(snaps)
    except Exception:
        pass
    stats = pl.concat(parts) if parts else pl.DataFrame(schema=schema)
    return keys.select(pl.col("gw").cast(pl.Int32), pl.col("fpl_id").cast(pl.Int32)).join(
        stats, on=["gw", "fpl_id"], how="inner"
    )


def _num(value) -> float | None:
    try:
        out = float(str(value).strip()) if value is not None and str(value).strip() else None
    except ValueError:
        return None
    return out if out is None or math.isfinite(out) else None


def import_returns(frame, board: pl.DataFrame | None = None) -> dict:
    """Record a table of league returns: columns gw, player, rating?, points?.

    Headers are case-insensitive. A row with a rating records it exactly
    (lo = hi = rating). A points-only row is converted through
    `rating_interval` using that gameweek's goals and assists; one that maps
    to no band is still stored, with its points and a null interval, and
    listed. Re-importing a gameweek supersedes it — readers keep the latest
    capture per (gw, fpl_id) — so nothing double-counts.

    Returns a summary: counts of imported / exact / converted rows, and lists
    of inconsistent rows, unmatched names, rows with no stats to convert
    with, rows whose rating and points disagree, and skipped blank rows.
    """
    summary: dict = {"imported": 0, "exact": 0, "converted": 0, "inconsistent": [],
                     "unmatched": [], "missing_stats": [], "disagree": [], "skipped": 0}
    frame = frame if isinstance(frame, pl.DataFrame) else pl.from_pandas(frame)
    if frame.is_empty():
        return summary
    frame = frame.rename({c: str(c).strip().lower() for c in frame.columns})
    if "player" not in frame.columns or "gw" not in frame.columns:
        raise ValueError("Need at least the columns gw and player, plus rating or points.")
    for col in ("rating", "points"):
        if col not in frame.columns:
            frame = frame.with_columns(pl.lit(None, pl.Float64).alias(col))
    cleaned = []
    for r in frame.iter_rows(named=True):
        gw, rating, points = _num(r.get("gw")), _num(r.get("rating")), _num(r.get("points"))
        if not str(r.get("player") or "").strip() or gw is None or (rating is None and points is None):
            summary["skipped"] += 1
            continue
        cleaned.append({"gw": int(gw), "player": str(r["player"]), "rating": rating, "points": points})
    if not cleaned:
        return summary

    if board is None:
        from . import queries  # queries imports this module

        board = queries.player_board()
    rows, summary["unmatched"] = resolve_names(pl.DataFrame(cleaned), board)
    if not rows:
        return summary
    # Within one import the last row for a (gw, player) wins, as across imports.
    rows = list({(r["gw"], r["fpl_id"]): r for r in rows}.values())

    stats = _match_stats(pl.DataFrame([{"gw": r["gw"], "fpl_id": r["fpl_id"]} for r in rows]))
    by_key = {(g, f): (gl, a) for g, f, gl, a in stats.select("gw", "fpl_id", "goals", "assists").iter_rows()}

    positions = (
        dict(board.select("fpl_id", "position").iter_rows()) if "position" in board.columns else {}
    )

    out: list[dict] = []
    for r in rows:
        rating, points = r["rating"], r["points"]
        ga = by_key.get((r["gw"], r["fpl_id"]))
        bonus = goal_bonus(positions.get(r["fpl_id"]))
        who = {"gw": r["gw"], "player": r["web_name"], "points": points, "rating": rating}
        lo = hi = None
        if rating is not None and not (0.0 <= rating <= RATING_CEILING):
            summary["inconsistent"].append({**who, "reason": "rating outside 0–10"})
            rating = None
        if rating is not None:
            lo = hi = rating
            summary["exact"] += 1
            if points is not None and ga is not None:
                expect = points_for(rating) + bonus * ga[0] + ASSIST_BONUS * ga[1]
                if abs(expect - points) > _BAND_TOL:
                    summary["disagree"].append({**who, "goals": ga[0], "assists": ga[1],
                                                "expected_points": expect})
        elif ga is None:
            summary["missing_stats"].append(who)
        else:
            band = rating_interval(points, ga[0], ga[1], positions.get(r["fpl_id"]))
            if band is None:
                summary["inconsistent"].append({
                    **who, "goals": ga[0], "assists": ga[1],
                    "band_points": points - bonus * ga[0] - ASSIST_BONUS * ga[1],
                    "reason": "points less bonuses pay no band",
                })
            else:
                lo, hi = band
                summary["converted"] += 1
        # league_scores.points is Int32; a fractional return cannot be stored
        # as-is, so it goes in as null rather than truncated.
        stored_pts = int(round(points)) if points is not None and abs(points - round(points)) <= _BAND_TOL else None
        if points is not None and stored_pts is None:
            summary.setdefault("fractional_points", []).append(who)
        if rating is None and stored_pts is None and lo is None:
            continue
        out.append({"gw": r["gw"], "fpl_id": r["fpl_id"], "web_name": r["web_name"],
                    "rating": rating, "points": stored_pts, "rating_lo": lo, "rating_hi": hi})
    record(out)
    summary["imported"] = len(out)
    return summary


def record(rows: list[dict]) -> None:
    """Append observed returns. Each row needs gw and fpl_id, plus a rating,
    points, or both.

    `rating` is the column that matters: it feeds the blend in
    `expected_points` directly. Points alone feed it only through the rating
    interval they imply (`import_returns` fills that in); a row written here
    with a rating and no interval gets lo = hi = rating.
    """
    if not rows:
        return
    now = store.now()
    filled = []
    for r in rows:
        r = {"captured_at": now, **r}
        if r.get("rating") is not None:
            r.setdefault("rating_lo", r["rating"])
            r.setdefault("rating_hi", r["rating"])
        filled.append(r)
    store.write("league_scores", store.conform("league_scores", filled))


def observed() -> pl.DataFrame:
    """Recorded returns joined to the stat line that produced them."""
    scores = _scores()
    if scores.is_empty():
        return scores
    stats = (
        store.scan("player_snapshots").sort("captured_at")
        .group_by(["gw", "fpl_id"]).agg(pl.all().last()).collect()
    )
    # Left, not inner: an imported season mostly predates the live snapshots,
    # and those rows still belong in the record. The fit drops them itself,
    # since it needs minutes.
    return scores.join(stats.drop("captured_at", "web_name"), on=["gw", "fpl_id"], how="left")


FIT_TERMS: dict[str, str] = {
    "goals_scored": "RATING_PER_GOAL",
    "assists": "RATING_PER_ASSIST",
    "creativity": "RATING_PER_BIG_CHANCE",
    "defensive_contribution": "RATING_PER_DEF_ACTION",
    "saves": "RATING_PER_SAVE",
    "clean_sheets": "RATING_CLEAN_SHEET",
    "goals_conceded": "RATING_PER_CONCEDED",
    "yellow_cards": "RATING_PER_YELLOW",
    "red_cards": "RATING_PER_RED",
}


def fit() -> dict[str, float] | None:
    """Least-squares weights for the rating model, or None if too little data.

    Worth being clear about what this can achieve. Sofascore weights actions by
    context, so a linear fit over FPL aggregates will not recover its function
    however many rows it gets — and two of its five categories are missing from
    the inputs entirely. What the fit does give is the best linear predictor
    available from this feed, and an RMSE that says plainly how far that falls
    short. The per-player blend in `expected_points` is the better instrument;
    this is for inspecting which terms carry weight.
    """
    data = observed()
    if data.is_empty() or data.height < FIT_MIN_ROWS:
        return None
    frame = data.filter(pl.col("rating").is_not_null() & (pl.col("minutes") > 0))
    if frame.height < FIT_MIN_ROWS:
        return None

    cols = [c for c in FIT_TERMS if c in frame.columns]
    X = np.column_stack(
        [np.ones(frame.height)] + [frame[c].fill_null(0).cast(pl.Float64).to_numpy() for c in cols]
    )
    y = frame["rating"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    out: dict[str, float] = {"_intercept": float(beta[0])}
    for name, value in zip(cols, beta[1:]):
        out[FIT_TERMS[name]] = float(value)
    out["_n"] = float(frame.height)
    out["_rmse"] = float(np.sqrt((resid**2).mean()))
    return out


def calibration() -> pl.DataFrame:
    """Recorded returns, for the UI. Empty until any are entered."""
    data = observed()
    if data.is_empty():
        return pl.DataFrame()
    cols = [c for c in ("gw", "web_name", "fpl_id", "rating", "rating_lo", "rating_hi",
                        "points", "minutes")
            if c in data.columns]
    return data.select(cols).sort(["gw", "points"], descending=[False, True])
