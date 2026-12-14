"""Walk-forward backtest of the rating projection against recorded returns.

    uv run flive-backtest                 # every gameweek with ground truth
    uv run flive-backtest --gws 6 7 8     # a subset
    uv run flive-backtest --json out.json # also dump the summary (- = stdout)

For each gameweek g that has rows in `league_scores`, the model is handed the
world as it stood before g kicked off and nothing else:

  * `players`  — season totals and per-90 rates summed from `player_matches`
                 with gw < g, in the columns `queries.player_board` produces;
  * `schedule` — gameweek g's fixtures;
  * `played`   — each club's matches completed before g;
  * `obs`      — each player's recorded ratings from gw < g only.

Its prediction for g is then scored against what was recorded for g. Nothing
from g or later can reach the prediction, which is the whole point: a backtest
that peeks reports the model as better than it is, in exactly the way that
would make you keep a change you should have thrown out.

## Metrics

Every truth row carries a rating interval [lo, hi): an exact rating r is the
rounding interval [r - 0.05, r + 0.05), a points-only row is its band. The
bottom band is open below and the top band open above.

  * ll          mean log P(lo <= R < hi) under R ~ N(rating_mu, rating_sigma).
                Primary. Rewards a sharp mu *and* an honest sigma, and scores
                exact and points-only rows on the same footing. Higher is better.
  * mae, bias   |mu - r| and mean(mu - r), exact ratings only. Positive bias
                means the model is optimistic.
  * band_mae    |E[band points] - band points paid|, where the paid band is
                known (every exact row, every points-only row that converted).
                E[band points] is `pts_rating_raw`: the rating's points given
                the player features, which every truth row did.
  * xp_mae      |xp - points| where the league's points are recorded. xp is
                availability-weighted and so understates a player who did
                play; read it as the number the app shows, not as a fair test.
  * brier_10    Brier score of p_excellent for rating >= 7.95 (the 10+ band).
  * brier_neg   Brier score of p_negative for rating < 5.95.

Each is reported overall, by position and by role, where role is `starter`
(>= 60 actual minutes in g), `cameo` (fewer) or `unknown` (no FPL match row —
a rating FPL says nobody earned). Truth rows the model made no prediction for
— not in its output at all, or predicted under the ten minutes a rating needs —
are counted as `unpredicted` per segment and kept in the per-row frame with
`predicted = False`; they are not scored, and not silently dropped either.

## Swapping the model

`run(model=...)` takes any function with `league.expected_points`'s signature,
`(players, schedule, played, obs=...)`, returning at least fpl_id, gw,
rating_mu, rating_sigma, pts_rating_raw, xp, xmins, p_excellent, p_negative.
`run(config={"RATING_EFFECT_HALF_LIFE": 4.0})` instead re-runs the stock model
with the constants of `league`, `rating_model` and `config` patched for the
duration of the call.

## Reference models

Every CLI run also scores two baselines that any rating model has to beat, on
the rows all models predicted (`compare`, `format_comparison`):

  * `league_mean` — every player at the mean of all ratings before g, sigma
                    their SD;
  * `own_mean_k4` — the player's own earlier mean shrunk toward that league
                    mean by REFERENCE_PRIOR_MATCHES = 4 pseudo-matches, same
                    sigma.

Both are built from `obs_as_of(g)` alone, so they are walk-forward too, and
both go through `league.finish` so their points are scored the same way.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import polars as pl

from . import league, store
from .config import ASSIST_BONUS, GOAL_BONUS, MIN_RATED_MINUTES, RATING_CEILING, RATING_FLOOR

# Half-width of the interval an exact rating stands for: Sofascore publishes
# one decimal place.
ROUNDING = 0.05
# Probabilities are floored before the log so one impossible-looking row costs
# a lot rather than infinity.
P_FLOOR = 1e-12
# Stand-ins for -inf/+inf on the open-ended bands, far enough out that the
# normal CDF there is 0 or 1 to machine precision.
_OPEN = 50.0
STARTER_MINUTES = 60

Model = Callable[..., pl.DataFrame]

# players column <- player_matches column, summed over gw < g.
SUMS: dict[str, str] = {
    "minutes": "minutes",
    "starts": "starts",
    "total_points": "total_points",
    "goals_scored": "goals_scored",
    "assists": "assists",
    "bps": "bps",
    "influence": "influence",
    "creativity": "creativity",
    "threat": "threat",
    "ict_index": "ict_index",
    "xg": "expected_goals",
    "xa": "expected_assists",
    "xgc": "expected_goals_conceded",
    "defensive_contribution": "defensive_contribution",
    "tackles": "tackles",
    "recoveries": "recoveries",
    "cbi": "clearances_blocks_interceptions",
    "saves": "saves",
    "clean_sheets": "clean_sheets",
    "goals_conceded": "goals_conceded",
    "yellow_cards": "yellow_cards",
    "red_cards": "red_cards",
    "own_goals": "own_goals",
    "penalties_missed": "penalties_missed",
    "penalties_saved": "penalties_saved",
}
# FPL's own per-90 columns (total x 90 / minutes for any minutes > 0, as the
# API computes them) and the ones `player_board` derives (null below 90).
FPL_PER_90 = {
    "xg_per_90": "xg", "xa_per_90": "xa", "xgc_per_90": "xgc",
    "saves_per_90": "saves", "goals_conceded_per_90": "goals_conceded",
    "starts_per_90": "starts", "clean_sheets_per_90": "clean_sheets",
    "defensive_contribution_per_90": "defensive_contribution",
}
BOARD_PER_90 = ("ict_index", "creativity", "threat", "influence")
# Identity columns taken from the current board. Status and the injury chance
# are *not*: today's flag says nothing about October, so every player is
# treated as available and the minutes history alone sets his chances.
STATIC = ("web_name", "full_name", "position", "team_name", "now_cost")


@dataclass
class AsOf:
    players: pl.DataFrame
    schedule: pl.DataFrame
    played: pl.DataFrame


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _history() -> pl.DataFrame:
    from . import history

    return history.matches()


def _board() -> pl.DataFrame:
    from . import queries

    return queries.player_board()


def _fixtures() -> pl.DataFrame:
    from . import queries

    try:
        return queries.latest_schedule()
    except Exception:
        return pl.DataFrame()


# ---------------------------------------------------------------------------
# The world as of gameweek g
# ---------------------------------------------------------------------------

def players_as_of(g: int, hist: pl.DataFrame, board: pl.DataFrame) -> pl.DataFrame:
    """One row per board player: season totals from matches with gw < g."""
    before = hist.filter(pl.col("gw") < g)
    totals = before.group_by("fpl_id").agg(
        *[pl.col(src).fill_null(0).sum().cast(pl.Float64).alias(dst) for dst, src in SUMS.items()],
        # The club he last played for before g; a player yet to appear keeps
        # the board's.
        pl.col("team_id").sort_by("kickoff_time").last().alias("_team"),
    )
    static = [c for c in STATIC if c in board.columns]
    base = board.select("fpl_id", "team_id", *static)
    out = (
        base.join(totals, on="fpl_id", how="left")
        .with_columns(
            pl.coalesce("_team", "team_id").cast(pl.Int32).alias("team_id"),
            *[pl.col(c).fill_null(0.0) for c in SUMS],
            pl.lit("a").alias("status"),
            pl.lit(None, pl.Int32).alias("chance_next_round"),
        )
        .drop("_team")
    )
    m = pl.col("minutes")
    return out.with_columns(
        *[pl.when(m > 0).then(pl.col(src) * 90.0 / m).otherwise(0.0).alias(dst)
          for dst, src in FPL_PER_90.items()],
        *[pl.when(m >= 90).then(pl.col(c) * 90.0 / m).otherwise(None).alias(f"{c}_per_90")
          for c in BOARD_PER_90],
        (pl.col("xg") + pl.col("xa")).alias("xgi"),
        *([(pl.col("now_cost") / 10).alias("price")] if "now_cost" in out.columns else []),
    )


def played_as_of(g: int, hist: pl.DataFrame) -> pl.DataFrame:
    """team_id -> matches completed before g, counted as distinct fixtures."""
    return (
        hist.filter(pl.col("gw") < g)
        .select("team_id", "fixture_id").unique()
        .group_by("team_id").agg(pl.len().alias("matches"))
        .cast({"team_id": pl.Int32, "matches": pl.UInt32})
    )


_SCHEDULE_COLS = ["fixture_id", "gw", "kickoff_time", "home_team_id", "away_team_id",
                  "home_name", "away_name", "home_difficulty", "away_difficulty"]


def schedule_as_of(g: int, hist: pl.DataFrame, fixtures: pl.DataFrame | None = None) -> pl.DataFrame:
    """Gameweek g's fixtures. From the fixture list when there is one; else
    rebuilt from g's match rows, which carry who was at home (the fixture list
    is public in advance, so this reveals nothing the model could use)."""
    if fixtures is not None and not fixtures.is_empty():
        fx = fixtures.filter(pl.col("gw") == g)
        if not fx.is_empty():
            return fx.select([c for c in _SCHEDULE_COLS if c in fx.columns])
    rows = hist.filter(pl.col("gw") == g)
    if rows.is_empty():
        return pl.DataFrame()
    home = rows.filter(pl.col("was_home")).group_by("fixture_id").agg(
        pl.col("team_id").first().alias("home_team_id"),
        pl.col("opponent_team").first().alias("_opp_h"),
        pl.col("kickoff_time").first(), pl.col("gw").first(),
    )
    away = rows.filter(~pl.col("was_home")).group_by("fixture_id").agg(
        pl.col("team_id").first().alias("away_team_id"),
        pl.col("opponent_team").first().alias("_opp_a"),
        pl.col("kickoff_time").first().alias("_ko_a"), pl.col("gw").first().alias("_gw_a"),
    )
    fx = home.join(away, on="fixture_id", how="full", coalesce=True).with_columns(
        pl.coalesce("home_team_id", "_opp_a").alias("home_team_id"),
        pl.coalesce("away_team_id", "_opp_h").alias("away_team_id"),
        pl.coalesce("kickoff_time", "_ko_a").alias("kickoff_time"),
        pl.coalesce("gw", "_gw_a").alias("gw"),
        pl.lit(None, pl.Utf8).alias("home_name"),
        pl.lit(None, pl.Utf8).alias("away_name"),
        pl.lit(None, pl.Int32).alias("home_difficulty"),
        pl.lit(None, pl.Int32).alias("away_difficulty"),
    )
    return fx.select(_SCHEDULE_COLS).cast({"home_team_id": pl.Int32, "away_team_id": pl.Int32})


def as_of(g: int, hist: pl.DataFrame | None = None, board: pl.DataFrame | None = None,
          fixtures: pl.DataFrame | None = None) -> AsOf:
    """`players`, `schedule` and `played` exactly as they stood before g."""
    hist = _history() if hist is None else hist
    board = _board() if board is None else board
    fixtures = _fixtures() if fixtures is None else fixtures
    return AsOf(players_as_of(g, hist, board), schedule_as_of(g, hist, fixtures),
                played_as_of(g, hist))


def obs_as_of(g: int, scores: pl.DataFrame | None = None) -> pl.DataFrame:
    """`league.observed_ratings()` restricted to gameweeks before g.

    Mirrors that function's rule — exact rating, else interval midpoint — so
    the backtest measures the blend the app actually runs.
    """
    scores = league._scores() if scores is None else scores
    schema = league._OBS_SCHEMA
    if scores.is_empty():
        return pl.DataFrame(schema=schema)
    frame = scores.filter(pl.col("gw") < g).with_columns(
        pl.coalesce(pl.col("rating"), (pl.col("rating_lo") + pl.col("rating_hi")) / 2.0).alias("_r")
    ).filter(pl.col("_r").is_not_null())
    if frame.is_empty():
        return pl.DataFrame(schema=schema)
    return frame.group_by("fpl_id").agg(
        pl.col("_r").mean().alias("obs_mean"),
        pl.len().alias("obs_n"),
        pl.col("_r").std().alias("obs_sd"),
    ).cast(schema)


# ---------------------------------------------------------------------------
# Metrics (plain numpy, so tests can check them by hand)
# ---------------------------------------------------------------------------

def truth_interval(rating, lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Effective [lo, hi) per row; NaN where the row carries no rating at all."""
    rating = np.asarray(rating, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    exact = ~np.isnan(rating)
    lo_eff = np.where(exact, rating - ROUNDING, np.where(lo <= RATING_FLOOR, -_OPEN, lo))
    hi_eff = np.where(exact, rating + ROUNDING, np.where(hi >= RATING_CEILING, _OPEN, hi))
    return lo_eff, hi_eff


def interval_loglik(mu, sigma, lo, hi) -> np.ndarray:
    """log P(lo <= R < hi) for R ~ N(mu, sigma), floored at log(P_FLOOR)."""
    mu = np.asarray(mu, dtype=float)
    sigma = np.clip(np.asarray(sigma, dtype=float), 1e-6, None)
    p = league._norm_cdf((np.asarray(hi) - mu) / sigma) - league._norm_cdf((np.asarray(lo) - mu) / sigma)
    return np.log(np.clip(p, P_FLOOR, None))


def _event(lo_eff, hi_eff, threshold: float, above: bool) -> np.ndarray:
    """1/0 for whether the rating sits above (or below) `threshold`; NaN if the
    interval straddles it. Band edges sit on the thresholds, so only exact
    ratings within a rounding step of one are ever ambiguous."""
    lo_eff, hi_eff = np.asarray(lo_eff), np.asarray(hi_eff)
    mid = (lo_eff + hi_eff) / 2.0
    exactish = (hi_eff - lo_eff) <= 2 * ROUNDING + 1e-9
    if above:
        val = np.where(lo_eff >= threshold, 1.0, np.where(hi_eff <= threshold, 0.0, np.nan))
        return np.where(exactish, (mid >= threshold).astype(float), val)
    val = np.where(hi_eff <= threshold, 1.0, np.where(lo_eff >= threshold, 0.0, np.nan))
    return np.where(exactish, (mid < threshold).astype(float), val)


def _mean(x) -> float | None:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else None


def metrics(rows: pl.DataFrame) -> dict:
    """Score a per-row frame (as `run` returns) — predicted rows only."""
    n_all = rows.height
    pred = rows.filter(pl.col("predicted"))
    out: dict = {"n": pred.height, "unpredicted": n_all - pred.height}
    if pred.is_empty():
        return out
    col = lambda c: pred[c].cast(pl.Float64).to_numpy()  # noqa: E731
    rating = col("rating")
    mu, sigma = col("rating_mu"), col("rating_sigma")
    lo_eff, hi_eff = col("lo_eff"), col("hi_eff")
    has_iv = ~np.isnan(lo_eff)
    exact = ~np.isnan(rating)
    out["n_exact"] = int(exact.sum())
    out["n_interval"] = int((has_iv & ~exact).sum())

    ll = np.full(pred.height, np.nan)
    ll[has_iv] = interval_loglik(mu[has_iv], sigma[has_iv], lo_eff[has_iv], hi_eff[has_iv])
    out["ll"] = _mean(ll)
    # The two kinds of row live on different scales (a 0.1-wide window vs a
    # 0.2-wide band), so the mix moves `ll`; compare variants on a fixed truth
    # set, and read these to see which kind moved.
    out["ll_exact"] = _mean(ll[exact])
    out["ll_interval"] = _mean(ll[has_iv & ~exact])
    err = np.where(exact, mu - rating, np.nan)
    out["mae"] = _mean(np.abs(err))
    out["bias"] = _mean(err)
    out["rmse"] = (math.sqrt(_mean(err**2)) if out["mae"] is not None else None)
    out["band_mae"] = _mean(np.abs(col("pts_rating_raw") - col("actual_band")))
    points = col("points")
    out["xp_mae"] = _mean(np.abs(col("xp") - points))
    out["xp_bias"] = _mean(col("xp") - points)

    for name, prob, threshold, above in (
        ("10", col("p_excellent"), league.EXCELLENT_FROM, True),
        ("neg", col("p_negative"), league.NEGATIVE_BELOW, False),
    ):
        y = np.where(has_iv, _event(lo_eff, hi_eff, threshold, above), np.nan)
        ok = ~np.isnan(y)
        out[f"brier_{name}"] = float(((prob[ok] - y[ok]) ** 2).mean()) if ok.any() else None
        out[f"rate_{name}"] = float(y[ok].mean()) if ok.any() else None
        out[f"pred_{name}"] = float(prob[ok].mean()) if ok.any() else None
    return out


def summarize(rows: pl.DataFrame) -> dict:
    """Metrics overall, by position, by role, and per gameweek."""
    out = {"overall": metrics(rows), "by_position": {}, "by_role": {}, "by_gw": {}}
    for key, col in (("by_position", "position"), ("by_role", "role"), ("by_gw", "gw")):
        if rows.is_empty():
            continue
        for value in sorted(v for v in rows[col].unique().to_list() if v is not None):
            out[key][str(value)] = metrics(rows.filter(pl.col(col) == value))
    return out


# ---------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def overrides(values: dict | None) -> Iterator[None]:
    """Temporarily patch the model's module-level constants.

    `league` and `rating_model` import their constants by name, so patching
    `config` alone would change nothing; every module holding the name is set
    and restored.
    """
    from . import config, rating_model

    saved: list[tuple[object, str, object]] = []
    try:
        for name, value in (values or {}).items():
            hit = False
            for mod in (league, config, rating_model):
                if hasattr(mod, name):
                    saved.append((mod, name, getattr(mod, name)))
                    setattr(mod, name, value)
                    hit = True
            if not hit:
                raise KeyError(f"no such constant: {name}")
        yield
    finally:
        for mod, name, value in reversed(saved):
            setattr(mod, name, value)


_PRED_COLS = ["position", "team_id", "xmins", "p_play", "rating_mu", "rating_sigma",
              "structural_mu", "obs_n", "pts_rating_raw", "xp", "p_excellent", "p_negative"]


def predict(g: int, model: Model | None = None, hist=None, board=None, fixtures=None,
            scores=None) -> pl.DataFrame:
    """The model's gw-g output, one row per (gw, fpl_id), built leak-free."""
    model = model or league.expected_points
    world = as_of(g, hist, board, fixtures)
    if world.schedule.is_empty():
        return pl.DataFrame()
    out = model(world.players, world.schedule, world.played, obs=obs_as_of(g, scores))
    if out is None or out.is_empty():
        return pl.DataFrame()
    out = out.filter(pl.col("gw") == g)
    cols = [c for c in _PRED_COLS if c in out.columns]
    # A double gameweek: points add, the rating is per match, so mu and sigma
    # are averaged and the row flagged. (GW1-11 of 2025/26 has none.)
    return out.group_by(["gw", "fpl_id"]).agg(
        pl.len().alias("n_fixtures"),
        *[pl.col(c).first() for c in ("position", "team_id") if c in cols],
        *[pl.col(c).sum() for c in ("xmins", "pts_rating_raw", "xp") if c in cols],
        *[pl.col(c).mean() for c in cols
          if c not in ("position", "team_id", "xmins", "pts_rating_raw", "xp")],
    ).cast({"gw": pl.Int32, "fpl_id": pl.Int32})


def _truth(scores: pl.DataFrame, gws: list[int] | None) -> pl.DataFrame:
    if scores.is_empty():
        return scores
    t = scores.filter(pl.col("rating").is_not_null() | pl.col("rating_lo").is_not_null()
                      | pl.col("points").is_not_null())
    if gws:
        t = t.filter(pl.col("gw").is_in(gws))
    return t.select("gw", "fpl_id", "web_name", "rating", "rating_lo", "rating_hi", "points")


def run(gws: list[int] | None = None, model: Model | None = None,
        config: dict | None = None) -> tuple[pl.DataFrame, dict]:
    """Walk forward over every gameweek with truth. Returns (per_row, summary).

    `model` replaces `league.expected_points`; `config` patches its constants
    (see `overrides`). Both exist so a Phase 3 variant is one call away.
    """
    scores = league._scores()
    truth = _truth(scores, gws)
    if truth.is_empty():
        return pl.DataFrame(), summarize(pl.DataFrame())
    hist, board, fixtures = _history(), _board(), _fixtures()

    # Past gameweeks have no recorded team news; scoring with today's entries
    # would mix information the other rows never had.
    with overrides({"TEAM_NEWS": False, **(config or {})}):
        preds = [predict(g, model, hist, board, fixtures, scores)
                 for g in sorted(truth["gw"].unique().to_list())]
    preds = [p for p in preds if not p.is_empty()]
    pred = pl.concat(preds, how="diagonal_relaxed") if preds else pl.DataFrame(
        schema={"gw": pl.Int32, "fpl_id": pl.Int32})

    actual = hist.group_by(["gw", "fpl_id"]).agg(
        pl.col("minutes").fill_null(0).sum().alias("actual_minutes"),
        pl.col("goals_scored").fill_null(0).sum().alias("goals"),
        pl.col("assists").fill_null(0).sum().alias("assists"),
    ).cast({"gw": pl.Int32, "fpl_id": pl.Int32})
    pos = board.select("fpl_id", pl.col("position").alias("_pos"))

    rows = (
        truth.cast({"gw": pl.Int32, "fpl_id": pl.Int32})
        .join(pred, on=["gw", "fpl_id"], how="left")
        .join(actual, on=["gw", "fpl_id"], how="left")
        .join(pos, on="fpl_id", how="left")
        .with_columns(
            pl.coalesce("position", "_pos").alias("position") if "position" in pred.columns
            else pl.col("_pos").alias("position"),
        )
        .drop("_pos")
    )
    for c in _PRED_COLS:
        if c not in rows.columns:
            rows = rows.with_columns(pl.lit(None, pl.Float64).alias(c))
    rows = rows.with_columns(
        (pl.col("rating_mu").is_not_null() & (pl.col("xmins") >= MIN_RATED_MINUTES))
        .fill_null(False).alias("predicted"),
        pl.when(pl.col("actual_minutes").is_null()).then(pl.lit("unknown"))
        .when(pl.col("actual_minutes") >= STARTER_MINUTES).then(pl.lit("starter"))
        .otherwise(pl.lit("cameo")).alias("role"),
    )
    lo_eff, hi_eff = truth_interval(rows["rating"].to_numpy(), rows["rating_lo"].to_numpy(),
                                    rows["rating_hi"].to_numpy())
    rows = rows.with_columns(pl.Series("lo_eff", lo_eff), pl.Series("hi_eff", hi_eff))

    # The band the table actually paid: exact ratings through the table, else
    # the band of the interval's lower edge.
    band = [
        (league.points_for(r) if r is not None and not math.isnan(r)
         else league.points_for(lo) if lo is not None and not math.isnan(lo) else None)
        for r, lo in zip(rows["rating"].to_list(), rows["rating_lo"].to_list())
    ]
    rows = rows.with_columns(pl.Series("actual_band", band, dtype=pl.Float64))

    mu = rows["rating_mu"].cast(pl.Float64).to_numpy()
    sigma = rows["rating_sigma"].cast(pl.Float64).to_numpy()
    ok = ~np.isnan(mu) & ~np.isnan(lo_eff)
    ll = np.full(rows.height, np.nan)
    ll[ok] = interval_loglik(mu[ok], sigma[ok], lo_eff[ok], hi_eff[ok])
    rows = rows.with_columns(
        pl.Series("loglik", ll),
        (pl.col("rating_mu") - pl.col("rating")).alias("err"),
    ).with_columns(pl.col("loglik").fill_nan(None))

    return rows.sort(["gw", "fpl_id"]), summarize(rows)


# ---------------------------------------------------------------------------
# Reference models: what any rating model has to beat
# ---------------------------------------------------------------------------

# Pseudo-matches the "own mean" reference shrinks a player's earlier mean
# toward the league mean with.
REFERENCE_PRIOR_MATCHES = 4.0


def _pooled(obs: pl.DataFrame) -> tuple[float, float] | None:
    """League mean and SD of every earlier rating, rebuilt from the per-player
    mean / count / SD that `obs_as_of` carries (so it sees gw < g only)."""
    if obs is None or obs.is_empty():
        return None
    n = obs["obs_n"].cast(pl.Float64).to_numpy()
    m = obs["obs_mean"].to_numpy()
    sd = obs["obs_sd"].fill_null(0.0).to_numpy()
    total = n.sum()
    if total < 2:
        return None
    lm = float((n * m).sum() / total)
    var = float((((n - 1) * sd**2).sum() + (n * (m - lm) ** 2).sum()) / (total - 1))
    return lm, math.sqrt(var)


def _with_rating(out: pl.DataFrame, mu: pl.Expr, sigma: float) -> pl.DataFrame:
    """Replace a model frame's rating with (mu, sigma) and redo its points."""
    out = out.with_columns(mu.alias("rating_mu"), pl.lit(sigma).alias("rating_sigma"))
    m, s = out["rating_mu"].to_numpy(), out["rating_sigma"].to_numpy()
    out = out.with_columns(
        pl.Series("pts_rating_raw", league.band_points(m, s)),
        pl.Series("p_excellent", league._tail(m, s, league.EXCELLENT_FROM, above=True)),
        pl.Series("p_negative", league._tail(m, s, league.NEGATIVE_BELOW, above=False)),
    )
    return league.finish(out)


def league_mean_model(players, schedule, played, obs=None) -> pl.DataFrame:
    """Every player at the mean of all earlier ratings, sigma their SD."""
    out = league.expected_points(players, schedule, played, obs=obs)
    pooled = _pooled(obs)
    if out.is_empty() or pooled is None:
        return pl.DataFrame()
    lm, sd = pooled
    return _with_rating(out, pl.lit(lm), sd)


def own_mean_model(players, schedule, played, obs=None) -> pl.DataFrame:
    """The player's own earlier mean, shrunk toward the league mean by
    REFERENCE_PRIOR_MATCHES; sigma the league SD."""
    out = league.expected_points(players, schedule, played, obs=obs)
    pooled = _pooled(obs)
    if out.is_empty() or pooled is None:
        return pl.DataFrame()
    lm, sd = pooled
    n = pl.col("obs_n").cast(pl.Float64).fill_null(0.0)
    mu = (n * pl.col("obs_mean").fill_null(lm) + REFERENCE_PRIOR_MATCHES * lm) / (n + REFERENCE_PRIOR_MATCHES)
    return _with_rating(out, mu, sd)


REFERENCES: dict[str, Model] = {"league_mean": league_mean_model, "own_mean_k4": own_mean_model}


def compare(gws: list[int] | None = None, models: dict[str, Model | None] | None = None,
            config: dict | None = None) -> dict[str, dict]:
    """Summaries for several models scored on the *same* rows: those every one
    of them predicted. `None` as a model is the stock `league.expected_points`."""
    models = models if models is not None else {"model": None, **REFERENCES}
    runs = {name: run(gws, model=m, config=config)[0] for name, m in models.items()}
    keys = None
    for rows in runs.values():
        k = rows.filter(pl.col("predicted")).select("gw", "fpl_id")
        keys = k if keys is None else keys.join(k, on=["gw", "fpl_id"], how="inner")
    out = {}
    for name, rows in runs.items():
        common = rows.join(keys.with_columns(pl.lit(True).alias("_c")), on=["gw", "fpl_id"], how="left")
        common = common.with_columns((pl.col("predicted") & pl.col("_c").fill_null(False)).alias("predicted"))
        out[name] = summarize(common.drop("_c"))
    return out


_CMP = [("ll", "{:.3f}"), ("mae", "{:.3f}"), ("rmse", "{:.3f}"), ("bias", "{:+.3f}"),
        ("band_mae", "{:.2f}"), ("brier_10", "{:.4f}"), ("brier_neg", "{:.4f}")]


def format_comparison(summaries: dict[str, dict]) -> str:
    """One block per segment (overall, positions, roles), one line per model."""
    names = list(summaries)
    first = summaries[names[0]]
    segments = [("overall", first.get("overall", {}))]
    for key in ("by_position", "by_role"):
        segments += [(label, None) for label in first.get(key, {})]
    width = max(len(n) for n in names) + 2
    head = f"{'segment':<10}{'model':<{width}}{'n':>6}" + "".join(f"{k:>10}" for k, _ in _CMP)
    lines = [head, "-" * len(head)]
    for label, _ in segments:
        for name in names:
            s = summaries[name]
            m = s["overall"] if label == "overall" else (
                s["by_position"].get(label) or s["by_role"].get(label) or {})
            cells = "".join(
                f"{(fmt.format(m[k]) if m.get(k) is not None else '—'):>10}" for k, fmt in _CMP)
            lines.append(f"{label:<10}{name:<{width}}{m.get('n', 0):>6}{cells}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_TABLE = [("n", "n", "{:d}"), ("unpred", "unpredicted", "{:d}"), ("ll", "ll", "{:.3f}"),
          ("mae", "mae", "{:.3f}"), ("bias", "bias", "{:+.3f}"), ("bandMAE", "band_mae", "{:.2f}"),
          ("xpMAE", "xp_mae", "{:.2f}"), ("brier10", "brier_10", "{:.3f}"),
          ("brierNeg", "brier_neg", "{:.3f}")]


def format_table(summary: dict) -> str:
    lines = []
    head = f"{'segment':<14}" + "".join(f"{h:>10}" for h, _, _ in _TABLE)
    lines.append(head)
    lines.append("-" * len(head))

    def row(label: str, m: dict) -> str:
        cells = []
        for _, key, fmt in _TABLE:
            v = m.get(key)
            cells.append(f"{(fmt.format(v) if v is not None else '—'):>10}")
        return f"{label:<14}" + "".join(cells)

    lines.append(row("overall", summary.get("overall", {})))
    for key, prefix in (("by_position", ""), ("by_role", ""), ("by_gw", "gw")):
        if summary.get(key):
            lines.append("")
            for label, m in summary[key].items():
                lines.append(row(f"{prefix}{label}", m))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Walk-forward backtest of the rating projection.")
    ap.add_argument("--gws", type=int, nargs="+", help="only these gameweeks")
    ap.add_argument("--json", metavar="PATH", help="also write the summary as JSON (- for stdout)")
    ap.add_argument("--rows", metavar="PATH", help="write the per-row frame (csv or parquet)")
    ap.add_argument("--set", metavar="NAME=VALUE", nargs="+", default=[],
                    help="override a model constant, e.g. RATING_EFFECT_HALF_LIFE=4")
    ap.add_argument("--no-compare", action="store_true",
                    help="skip scoring the reference models alongside")
    args = ap.parse_args(argv)

    config = {}
    for item in args.set:
        name, _, value = item.partition("=")
        config[name] = json.loads(value)

    rows, summary = run(args.gws, config=config or None)
    if rows.is_empty():
        print("No ground truth in league_scores for those gameweeks.", file=sys.stderr)
        sys.exit(1)
    print(f"data dir: {store.DATA_DIR}  rows: {rows.height}  "
          f"gameweeks: {sorted(rows['gw'].unique().to_list())}")
    print(f"(bonuses: goal {GOAL_BONUS}, assist {ASSIST_BONUS}; ll is mean log-likelihood, "
          f"bias = mean(mu - rating), + = optimistic)\n")
    print(format_table(summary))
    if not args.no_compare:
        print("\nAgainst the reference models, on the rows all of them predicted:\n")
        print(format_comparison(compare(args.gws, config=config or None)))
    if args.rows:
        (rows.write_parquet if args.rows.endswith(".parquet") else rows.write_csv)(args.rows)
    if args.json:
        text = json.dumps(summary, indent=2)
        if args.json == "-":
            print(text)
        else:
            with open(args.json, "w") as fh:
                fh.write(text)


if __name__ == "__main__":
    main()
