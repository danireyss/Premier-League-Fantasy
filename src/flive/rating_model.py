"""The rating projection, fitted to the league's recorded Sofascore ratings.

`league.expected_points` used to *construct* a rating from FPL counters with
hand-set weights and then blend in the player's raw mean rating. Scored
walk-forward on 2,705 player-matches that lost to both trivial baselines — the
league mean of earlier ratings, and the player's own earlier mean shrunk to it.
This module replaces how `rating_mu` and `rating_sigma` are produced. It is
fitted afresh for every cutoff gameweek g from rows with gw < g and nothing
else, so the backtest's walk-forward stays leak-free and the app, whose cutoff
is the next gameweek, sees everything played.

## The model

A player who features either starts (60+ minutes, the backtest's `starter`)
or comes on (`cameo`). The two are different distributions — a cameo
clusters near 6.6 with two-thirds of a starter's spread — so the rating is a
two-component mixture:

    R | start ~ D(base[pos, start] + ctx + u,  s[pos, start])
    R | cameo ~ D(base[pos, cameo] + ctx + u,  s[pos, cameo])
    P(start | rated) = p_start

  * `base`  — the mean earlier rating per position and role, shrunk toward the
              role's league-wide mean by RATING_BASE_PRIOR_ROWS pseudo-rows.
  * `ctx`   — fixture context: a per-position ridge of the residual on the
              fixture's expected goals for and against and the venue, each
              earlier match priced with team ratings as they stood before it.
  * `u`     — the player's effect: his recency-weighted residuals, shrunk to
              zero by an empirical-Bayes k = s2_within / tau2 per position,
              tau2 by marginal likelihood. obs_weight = n_eff / (n_eff + k).
  * `t`     — touch volume (RATING_TOUCH): beta[pos] x his earlier touches
              per minute against his position's (log ratio, shrunk). It is
              the centre `u` shrinks to, so `effect` = t + shrunk residual.
  * `p_start` — his recency-weighted share of 60-minute rated matches, shrunk
              toward the minutes model's P(60 | plays).
  * `s`, `D` — the spread and shape of *forward* residuals (each earlier
              rating against the effect estimated from still-earlier ones), so
              they carry the effect's estimation error; `D` is the empirical
              quantile shape, because ratings are right-skewed and a normal
              misstates exactly the 10+ and negative tails the league pays on.

`rating_mu`/`rating_sigma` are the mixture's mean and standard deviation, so a
consumer that reads one normal gets the first two moments right; `distribution`
gives the mixture's CDF for the band points and tail probabilities.

Everything tunable is a config constant re-exported here, so
`backtest.run(config=...)` can patch it; config.py's `[DATA]` notes carry the
backtest numbers each value was chosen on, and what was tried and dropped.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from . import store
from .config import (
    AWAY_ATTACK,
    HOME_ATTACK,
    PRIOR_MATCHES,
    RATING_BASE_PRIOR_ROWS,
    RATING_CONTEXT,
    RATING_CONTEXT_GRID,
    RATING_CONTEXT_MIN_ROWS,
    RATING_CONTEXT_RIDGE,
    RATING_EFFECT_HALF_LIFE,
    RATING_EMPIRICAL_SHAPE,
    RATING_K_BOUNDS,
    RATING_SHAPE_KERNEL,
    RATING_SHAPE_MIN_ROWS,
    RATING_SHAPE_QUANTILES,
    RATING_SIGMA_SCALE,
    RATING_START_HALF_LIFE,
    RATING_START_PRIOR_MATCHES,
    RATING_STARTER_MINUTES,
    RATING_TOUCH,
    RATING_TOUCH_PRIOR_MINUTES,
)

POSITIONS = ("GKP", "DEF", "MID", "FWD")
ROLES = (("start", True), ("cameo", False))
CONTEXT_FEATURES = ("xg_for", "xg_against", "home")
# Only when there are no earlier ratings at all (a season's first round): the
# league-wide figures from 2025/26 GW1–12, rounded, by role.
COLD_BASE = {"start": 6.95, "cameo": 6.63}
COLD_SIGMA = {"start": 0.70, "cameo": 0.42}

# The names `_consts` folds into the cache key.
_TUNABLES = (
    "RATING_BASE_PRIOR_ROWS", "RATING_CONTEXT", "RATING_CONTEXT_GRID", "RATING_CONTEXT_MIN_ROWS",
    "RATING_CONTEXT_RIDGE", "RATING_EFFECT_HALF_LIFE", "RATING_EMPIRICAL_SHAPE", "RATING_K_BOUNDS",
    "RATING_SHAPE_KERNEL", "RATING_SHAPE_MIN_ROWS", "RATING_SHAPE_QUANTILES", "RATING_SIGMA_SCALE",
    "RATING_START_HALF_LIFE", "RATING_START_PRIOR_MATCHES", "RATING_STARTER_MINUTES",
    "RATING_TOUCH", "RATING_TOUCH_PRIOR_MINUTES",
)


@dataclass
class RatingFit:
    before_gw: int
    n_rows: int
    base: dict[str, dict[str, float]]
    sigma: dict[str, dict[str, float]]
    k: dict[str, float]
    players: pl.DataFrame = field(repr=False)
    # position -> (feature means, coefficients) over CONTEXT_FEATURES.
    context: dict[str, tuple[list[float], list[float]]] = field(default_factory=dict)
    # position -> role -> standardised forward-residual quantiles.
    shape: dict[str, dict[str, np.ndarray]] = field(default_factory=dict, repr=False)
    # position -> touch-volume slope (rating points per unit of touch_z).
    touch: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "before_gw": self.before_gw, "n_rows": self.n_rows, "base": self.base,
            "sigma": self.sigma, "k": self.k,
            "context": {p: dict(zip(CONTEXT_FEATURES, b)) for p, (_, b) in self.context.items()},
            "touch": self.touch,
        }


_PLAYER_SCHEMA = {"fpl_id": pl.Int32, "resid_mean": pl.Float64, "n_eff": pl.Float64,
                  "obs_weight": pl.Float64, "start_w": pl.Float64, "rated_w": pl.Float64,
                  "touch_z": pl.Float64}


# ---------------------------------------------------------------------------
# Data: one row per earlier rated player-match
# ---------------------------------------------------------------------------

def _scores_before(before_gw: int) -> pl.DataFrame:
    """Every recorded rating with gw < before_gw: exact, else the interval's
    midpoint (the rule `league.observed_ratings` uses)."""
    from . import league

    scores = league._scores()
    if scores.is_empty():
        return pl.DataFrame(schema={"gw": pl.Int32, "fpl_id": pl.Int32, "rating": pl.Float64})
    return (
        scores.filter(pl.col("gw") < before_gw)
        .select(
            pl.col("gw").cast(pl.Int32), pl.col("fpl_id").cast(pl.Int32),
            pl.coalesce(pl.col("rating"), (pl.col("rating_lo") + pl.col("rating_hi")) / 2.0)
            .cast(pl.Float64).alias("rating"),
        )
        .filter(pl.col("rating").is_not_null())
    )


def _history_before(before_gw: int) -> pl.DataFrame:
    try:
        from . import history

        h = history.matches()
    except Exception:
        return pl.DataFrame()
    return h.filter(pl.col("gw") < before_gw) if not h.is_empty() else h


def _minutes_before(before_gw: int, hist: pl.DataFrame) -> pl.DataFrame:
    """(gw, fpl_id) -> minutes: Sofascore's own count where Mister has it,
    else FPL's."""
    frames = []
    try:
        mm = store.scan("mister_matches").collect()
        if not mm.is_empty():
            frames.append(
                mm.filter(pl.col("gw") < before_gw)
                .sort("captured_at").unique(["gw", "fpl_id"], keep="last")
                .select(pl.col("gw").cast(pl.Int32), pl.col("fpl_id").cast(pl.Int32),
                        pl.col("ss_minutesPlayed").cast(pl.Float64).alias("minutes"),
                        pl.lit(0).alias("_src"))
                .filter(pl.col("minutes").is_not_null())
            )
    except Exception:
        pass
    if not hist.is_empty():
        frames.append(
            hist.group_by(["gw", "fpl_id"]).agg(pl.col("minutes").fill_null(0).sum().cast(pl.Float64))
            .select(pl.col("gw").cast(pl.Int32), pl.col("fpl_id").cast(pl.Int32), "minutes",
                    pl.lit(1).alias("_src"))
        )
    if not frames:
        return pl.DataFrame(schema={"gw": pl.Int32, "fpl_id": pl.Int32, "minutes": pl.Float64})
    return (
        pl.concat(frames, how="diagonal_relaxed").sort("_src")
        .unique(["gw", "fpl_id"], keep="first").drop("_src")
    )


def _context_before(hist: pl.DataFrame) -> pl.DataFrame:
    """(gw, fpl_id) -> that match's pre-match context.

    Expected goals for and against and a home flag, priced the way
    `project.fixture_goals` prices an upcoming fixture but with team ratings
    *as they stood before that gameweek*, so the term is fitted on the same
    kind of number it is applied to. Pricing every earlier match with the
    cutoff's ratings instead was tried: level on the backtest (LL -3.2798 vs
    -3.2810), and it uses hindsight the prediction rows never get.
    """
    schema = {"gw": pl.Int32, "fpl_id": pl.Int32, "xg_for": pl.Float64,
              "xg_against": pl.Float64, "home": pl.Float64}
    if hist.is_empty():
        return pl.DataFrame(schema=schema)
    team = hist.group_by(["gw", "fixture_id", "team_id"]).agg(
        pl.col("expected_goals").fill_null(0.0).sum().alias("xg"),
        # Each player's xGC is his side's while he was on: eleven per chance.
        (pl.col("expected_goals_conceded").fill_null(0.0).sum() / 11.0).alias("xgc"),
        pl.col("opponent_team").first(), pl.col("was_home").first(),
    )
    venue = pl.when(pl.col("was_home")).then(HOME_ATTACK).otherwise(AWAY_ATTACK)
    priced = []
    for t in sorted(team["gw"].unique().to_list()):
        past = team.filter(pl.col("gw") < t)
        if past.is_empty():
            continue
        tot = past.group_by("team_id").agg(
            (pl.col("xg").sum() / pl.len()).alias("xg_pm"),
            (pl.col("xgc").sum() / pl.len()).alias("xgc_pm"),
            pl.len().alias("m"),
        )
        lxg, lxgc = float(tot["xg_pm"].mean()), float(tot["xgc_pm"].mean())
        if not lxg or not lxgc:
            continue
        w = pl.col("m") / (pl.col("m") + PRIOR_MATCHES)
        r = tot.select(
            "team_id",
            (1.0 + w * (pl.col("xg_pm") / lxg - 1.0)).alias("att"),
            (1.0 + w * (pl.col("xgc_pm") / lxgc - 1.0)).alias("dfn"),
        )
        priced.append(
            team.filter(pl.col("gw") == t)
            .join(r, on="team_id", how="left")
            .join(r.rename({"team_id": "opponent_team", "att": "o_att", "dfn": "o_dfn"}),
                  on="opponent_team", how="left")
            .select(
                "gw", "fixture_id", "team_id",
                (lxg * pl.col("att").fill_null(1.0) * pl.col("o_dfn").fill_null(1.0) * venue)
                .alias("xg_for"),
                (lxg * pl.col("o_att").fill_null(1.0) * pl.col("dfn").fill_null(1.0)
                 * (HOME_ATTACK + AWAY_ATTACK - venue)).alias("xg_against"),
                pl.col("was_home").cast(pl.Float64).alias("home"),
            )
        )
    if not priced:
        return pl.DataFrame(schema=schema)
    return (
        hist.select("gw", "fixture_id", "team_id", "fpl_id", "kickoff_time")
        .join(pl.concat(priced), on=["gw", "fixture_id", "team_id"], how="inner")
        .sort("kickoff_time").group_by(["gw", "fpl_id"])
        .agg(pl.col("xg_for", "xg_against", "home").first())
        .cast(schema)
    )


def _touches_before(before_gw: int, positions: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Touch volume as of each gameweek, and as of `before_gw`.

    Returns (per_row, final): per_row is (gw, fpl_id) -> touch_z from the
    player's matches with a *smaller* gw only; final is fpl_id -> touch_z from
    every match before `before_gw`. touch_z = ln(shrunk rate / position rate),
    the rate touches per minute and the shrinkage RATING_TOUCH_PRIOR_MINUTES
    of the position's own rate, so a player with little history sits near 0.
    """
    empty = (pl.DataFrame(schema={"gw": pl.Int32, "fpl_id": pl.Int32, "touch_z": pl.Float64}),
             pl.DataFrame(schema={"fpl_id": pl.Int32, "touch_z": pl.Float64}))
    try:
        mm = store.scan("mister_matches").collect()
    except Exception:
        return empty
    if mm.is_empty() or "ss_touches" not in mm.columns:
        return empty
    pos = positions.select(pl.col("fpl_id").cast(pl.Int32), "position").unique("fpl_id")
    m = (
        mm.filter(pl.col("gw") < before_gw)
        .sort("captured_at").unique(["gw", "fpl_id"], keep="last")
        .select(pl.col("gw").cast(pl.Int32), pl.col("fpl_id").cast(pl.Int32),
                pl.col("ss_touches").cast(pl.Float64).fill_null(0.0).alias("t"),
                pl.col("ss_minutesPlayed").cast(pl.Float64).alias("m"))
        .filter(pl.col("m") > 0)
        .join(pos, on="fpl_id", how="inner")
    )
    if m.is_empty():
        return empty
    P = RATING_TOUCH_PRIOR_MINUTES
    # Position rate from gw < t: cumulative per position, excluding gw t.
    pg = (m.group_by(["position", "gw"]).agg(pl.col("t").sum(), pl.col("m").sum())
          .sort("position", "gw")
          .with_columns((pl.col("t").cum_sum().over("position") - pl.col("t")).alias("pt"),
                        (pl.col("m").cum_sum().over("position") - pl.col("m")).alias("pm"))
          .select("position", "gw", "pt", "pm"))
    z = lambda T, M, rate: (pl.when((M > 0) & (rate > 0))
                            .then(((T + P * rate) / (M + P) / rate).log()).otherwise(0.0))
    per_row = (
        m.sort("fpl_id", "gw")
        .with_columns((pl.col("t").cum_sum().over("fpl_id") - pl.col("t")).alias("T"),
                      (pl.col("m").cum_sum().over("fpl_id") - pl.col("m")).alias("M"))
        .join(pg, on=["position", "gw"], how="left")
        .with_columns(pl.when(pl.col("pm") > 0).then(pl.col("pt") / pl.col("pm")).otherwise(0.0).alias("rate"))
        .select("gw", "fpl_id", z(pl.col("T"), pl.col("M"), pl.col("rate")).alias("touch_z"))
    )
    rates = m.group_by("position").agg((pl.col("t").sum() / pl.col("m").sum()).alias("rate"))
    final = (
        m.group_by(["fpl_id", "position"]).agg(pl.col("t").sum().alias("T"), pl.col("m").sum().alias("M"))
        .join(rates, on="position", how="left")
        .select("fpl_id", z(pl.col("T"), pl.col("M"), pl.col("rate")).alias("touch_z"))
    )
    return per_row, final


def training_rows(before_gw: int, positions: pl.DataFrame) -> pl.DataFrame:
    """Earlier ratings with role, position and fixture context. `positions` is
    fpl_id -> position (the board's); a player not on it is dropped."""
    scores = _scores_before(before_gw)
    if scores.is_empty():
        return scores.with_columns(pl.lit(None, pl.Utf8).alias("position"),
                                   pl.lit(None, pl.Boolean).alias("start"))
    hist = _history_before(before_gw)
    pos = positions.select(pl.col("fpl_id").cast(pl.Int32), "position").unique("fpl_id")
    return (
        scores.join(_minutes_before(before_gw, hist), on=["gw", "fpl_id"], how="left")
        .join(pos, on="fpl_id", how="inner")
        .join(_context_before(hist), on=["gw", "fpl_id"], how="left")
        .join(_touches_before(before_gw, positions)[0], on=["gw", "fpl_id"], how="left")
        # A rating with no minutes recorded anywhere: most rated players start.
        .with_columns((pl.col("minutes").fill_null(90.0) >= RATING_STARTER_MINUTES).alias("start"))
    )


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _eb_k(res: np.ndarray, ids: np.ndarray, w: np.ndarray) -> float:
    """Empirical-Bayes shrinkage strength k = s2_within / tau2.

    Each player's weighted mean residual m_i is modelled as
    N(0, tau2 + s2_within / n_i), n_i his effective sample size under the
    recency weights, and tau2 is the value maximising that marginal
    likelihood over a grid. (Method of moments was tried first: dominated by
    the many one- and two-match players, it put tau2 at or below zero for
    every position.) Searched within RATING_K_BOUNDS.
    """
    lo, hi = RATING_K_BOUNDS
    df = pl.DataFrame({"id": ids, "r": res, "w": w})
    g = df.group_by("id").agg(
        ((pl.col("w") * pl.col("r")).sum() / pl.col("w").sum()).alias("m"),
        (pl.col("w").sum() ** 2 / (pl.col("w") ** 2).sum()).alias("n"),
        pl.col("r").mean().alias("u"),
    )
    dof = df.height - g.height
    if dof < 5 or g.height < 5:
        return hi
    # Within-player variance, unweighted: the recency weights say how much a
    # match tells us about the player now, not how noisy it was.
    d = df.join(g, on="id")
    s2w = float(((d["r"] - d["u"]) ** 2).sum() / dof)
    m, n = g["m"].to_numpy(), g["n"].to_numpy()
    tau2 = s2w / np.geomspace(lo, hi, 200)
    v = tau2[:, None] + s2w / n[None, :]
    ll = -0.5 * (np.log(v) + m[None, :] ** 2 / v).sum(axis=1)
    return float(s2w / tau2[int(np.argmax(ll))])


def _fit_context(rows: pl.DataFrame) -> dict[str, tuple[list[float], list[float]]]:
    """Per-position ridge of the residual on CONTEXT_FEATURES (standardised).

    The penalty is picked per position by closed-form leave-one-out error
    (e_i / (1 - h_ii)) from RATING_CONTEXT_GRID x rows, floored at
    RATING_CONTEXT_RIDGE pseudo-rows: LOO alone chose penalties the
    out-of-time backtest found too light. Positions with fewer than
    RATING_CONTEXT_MIN_ROWS rows get no term (keepers, all season so far).
    """
    out = {}
    if not all(c in rows.columns for c in CONTEXT_FEATURES):
        return out
    for p in POSITIONS:
        sub = rows.filter((pl.col("position") == p) & pl.col("xg_for").is_not_null()
                          & pl.col("xg_against").is_not_null() & pl.col("home").is_not_null())
        if sub.height < RATING_CONTEXT_MIN_ROWS:
            continue
        X = sub.select(CONTEXT_FEATURES).to_numpy().astype(float)
        y = sub["res"].to_numpy()
        y = y - y.mean()
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - mu) / sd
        best = None
        for frac in RATING_CONTEXT_GRID:
            A = np.linalg.inv(Z.T @ Z + max(frac * len(y), RATING_CONTEXT_RIDGE) * np.eye(Z.shape[1]))
            beta = A @ Z.T @ y
            h = np.einsum("ij,jk,ik->i", Z, A, Z)
            loo = float(np.mean(((y - Z @ beta) / (1.0 - h)) ** 2))
            if best is None or loo < best[0]:
                best = (loo, beta)
        out[p] = (mu.tolist(), (best[1] / sd).tolist())
    return out


def _context_term(ctx: dict[str, tuple[list[float], list[float]]]) -> pl.Expr:
    """Sum of beta * (x - mean) for the row's position; 0 where unknown."""
    if not ctx:
        return pl.lit(0.0)
    terms = []
    for i, c in enumerate(CONTEXT_FEATURES):
        mean = pl.col("position").replace_strict({p: v[0][i] for p, v in ctx.items()},
                                                 default=None, return_dtype=pl.Float64)
        beta = pl.col("position").replace_strict({p: v[1][i] for p, v in ctx.items()},
                                                 default=0.0, return_dtype=pl.Float64)
        terms.append((beta * (pl.col(c).cast(pl.Float64) - mean)).fill_null(0.0))
    return pl.sum_horizontal(terms)


def _fit_touch(rows: pl.DataFrame) -> dict[str, float]:
    """Per-position ridge slope of the residual on touch_z (no intercept: the
    residual is already centred by the base level and context), penalty
    RATING_CONTEXT_RIDGE pseudo-rows; positions under RATING_CONTEXT_MIN_ROWS
    rows with a known touch_z get none."""
    out = {}
    if "touch_z" not in rows.columns:
        return out
    for p in POSITIONS:
        sub = rows.filter((pl.col("position") == p) & pl.col("touch_z").is_not_null())
        if sub.height < RATING_CONTEXT_MIN_ROWS:
            continue
        z, y = sub["touch_z"].to_numpy(), sub["res"].to_numpy()
        # Same scale as the context ridge: the penalty is in pseudo-rows of
        # a unit-variance feature.
        out[p] = float((z @ y) / (z @ z + RATING_CONTEXT_RIDGE * max(float(z.var()), 1e-9)))
    return out


def _touch_term(touch: dict[str, float]) -> pl.Expr:
    beta = pl.col("position").replace_strict(touch, default=0.0, return_dtype=pl.Float64)
    return (beta * pl.col("touch_z")).fill_null(0.0)


def _quantile_shape(e: np.ndarray) -> np.ndarray:
    """RATING_SHAPE_QUANTILES evenly spaced quantiles of the residuals,
    centred and scaled to unit RMS, so a row's own mu and sigma place them."""
    q = np.quantile(e, (np.arange(RATING_SHAPE_QUANTILES) + 0.5) / RATING_SHAPE_QUANTILES)
    q = q - q.mean()
    return q / max(float(np.sqrt((q ** 2).mean())), 1e-6)


def fit(rows: pl.DataFrame, before_gw: int) -> RatingFit:
    """Fit base levels, fixture context, player effects, spreads and shapes
    on `training_rows` output."""
    hi = RATING_K_BOUNDS[1]
    if rows.is_empty():
        return RatingFit(before_gw, 0, {p: dict(COLD_BASE) for p in POSITIONS},
                         {p: dict(COLD_SIGMA) for p in POSITIONS}, {p: hi for p in POSITIONS},
                         pl.DataFrame(schema=_PLAYER_SCHEMA))

    role_mean = {}
    for role, flag in ROLES:
        sub = rows.filter(pl.col("start") == flag)["rating"]
        role_mean[role] = float(sub.mean()) if sub.len() else COLD_BASE[role]
    base: dict[str, dict[str, float]] = {}
    for p in POSITIONS:
        base[p] = {}
        for role, flag in ROLES:
            sub = rows.filter((pl.col("position") == p) & (pl.col("start") == flag))["rating"]
            base[p][role] = ((float(sub.sum()) if sub.len() else 0.0)
                             + RATING_BASE_PRIOR_ROWS * role_mean[role]) / (sub.len() + RATING_BASE_PRIOR_ROWS)

    base_frame = pl.DataFrame([{"position": p, "start": role == "start", "_b": v}
                               for p, d in base.items() for role, v in d.items()])
    last = before_gw - 1
    rows = rows.join(base_frame, on=["position", "start"], how="left").with_columns(
        (pl.col("rating") - pl.col("_b")).alias("res"),
        (0.5 ** ((last - pl.col("gw")) / RATING_EFFECT_HALF_LIFE)).alias("w"),
        (0.5 ** ((last - pl.col("gw")) / RATING_START_HALF_LIFE)).alias("ws"),
    )
    context = _fit_context(rows) if RATING_CONTEXT else {}
    if context:
        rows = rows.with_columns((pl.col("res") - _context_term(context)).alias("res"))
    touch = _fit_touch(rows) if RATING_TOUCH else {}
    if touch:
        rows = rows.with_columns((pl.col("res") - _touch_term(touch)).alias("res"))

    k = {}
    for p in POSITIONS:
        sub = rows.filter(pl.col("position") == p)
        k[p] = _eb_k(sub["res"].to_numpy(), sub["fpl_id"].to_numpy(), sub["w"].to_numpy()) if sub.height else hi

    # Spread and shape, measured the way they will be used: each earlier
    # rating against the effect estimated from the player's still-earlier
    # matches. That carries the effect's own estimation error and any drift,
    # which a within-player spread around his full-window mean understates.
    rows = rows.sort(["fpl_id", "gw"]).with_columns(
        _k=pl.col("position").replace_strict(k, default=hi, return_dtype=pl.Float64),
        _cs=(pl.col("res") * pl.col("w")).cum_sum().over("fpl_id") - pl.col("res") * pl.col("w"),
        _cw=pl.col("w").cum_sum().over("fpl_id") - pl.col("w"),
    ).with_columns(
        (pl.col("res") - pl.when(pl.col("_cw") > 0)
         .then(pl.col("_cs") / (pl.col("_cw") + pl.col("_k"))).otherwise(0.0)).alias("_e_fw"),
    )
    sigma: dict[str, dict[str, float]] = {}
    shape: dict[str, dict[str, np.ndarray]] = {}
    for p in POSITIONS:
        sigma[p], shape[p] = {}, {}
        for role, flag in ROLES:
            e = rows.filter((pl.col("position") == p) & (pl.col("start") == flag)
                            & (pl.col("_cw") > 0))["_e_fw"].to_numpy()
            sigma[p][role] = math.sqrt(max(float((e ** 2).mean()), 0.01)) if e.size >= 10 else COLD_SIGMA[role]
            if e.size >= RATING_SHAPE_MIN_ROWS:
                shape[p][role] = _quantile_shape(e)
    # A position-role with too few residuals borrows its role's pooled shape.
    for role, flag in ROLES:
        e = rows.filter((pl.col("start") == flag) & (pl.col("_cw") > 0))["_e_fw"].to_numpy()
        if e.size >= RATING_SHAPE_MIN_ROWS:
            pooled = _quantile_shape(e)
            for p in POSITIONS:
                shape[p].setdefault(role, pooled)

    players = rows.group_by("fpl_id").agg(
        pl.col("_k").first(),
        ((pl.col("w") * pl.col("res")).sum() / pl.col("w").sum()).alias("resid_mean"),
        (pl.col("w").sum() ** 2 / (pl.col("w") ** 2).sum()).alias("n_eff"),
        (pl.col("ws") * pl.col("start").cast(pl.Float64)).sum().alias("start_w"),
        pl.col("ws").sum().alias("rated_w"),
    ).with_columns(
        (pl.col("n_eff") / (pl.col("n_eff") + pl.col("_k"))).alias("obs_weight"),
    )
    if touch:
        final = _touches_before(before_gw, rows.select("fpl_id", "position").unique("fpl_id"))[1]
        players = players.join(final, on="fpl_id", how="left")
    else:
        players = players.with_columns(pl.lit(None, pl.Float64).alias("touch_z"))
    players = players.select(list(_PLAYER_SCHEMA)).cast(_PLAYER_SCHEMA)
    return RatingFit(before_gw, rows.height, base, sigma, k, players, context, shape, touch)


# ---------------------------------------------------------------------------
# Caching: the app fits once per cutoff and data state, not once per rerun
# ---------------------------------------------------------------------------

def _fingerprint() -> tuple:
    """What the fit reads, as file counts and newest mtimes per table."""
    out = []
    for table in ("league_scores", "mister_matches", "player_matches"):
        try:
            files = list(store.DATA_DIR.joinpath(table).rglob("*.parquet"))
            out.append((table, len(files), max((f.stat().st_mtime_ns for f in files), default=0)))
        except Exception:
            out.append((table, 0, 0))
    return (str(store.DATA_DIR), *out)


def _consts() -> tuple:
    # Part of the cache key, so a constant patched by `backtest.overrides`
    # forces a refit instead of returning a fit made under the old value.
    return tuple(globals()[n] for n in _TUNABLES)


@functools.lru_cache(maxsize=64)
def _fit_cached(before_gw: int, positions_key: tuple, fingerprint: tuple, consts: tuple) -> RatingFit:
    positions = pl.DataFrame(list(positions_key), schema={"fpl_id": pl.Int32, "position": pl.Utf8},
                             orient="row")
    return fit(training_rows(before_gw, positions), before_gw)


def fitted(before_gw: int, positions: pl.DataFrame) -> RatingFit:
    """`fit(training_rows(before_gw, positions))`, memoised on everything it
    reads: the cutoff, the positions, the stored tables and the constants."""
    key = tuple(sorted(
        (int(a), str(b)) for a, b in positions.select("fpl_id", "position").unique("fpl_id").iter_rows()
        if a is not None and b is not None
    ))
    return _fit_cached(int(before_gw), key, _fingerprint(), _consts())


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict(fit_: RatingFit, df: pl.DataFrame) -> pl.DataFrame:
    """Add rating_mu, rating_sigma, obs_weight and the mixture's parts
    (p_start, mu_start/cameo, sigma_start/cameo, rating_base, effect,
    r_context; rating_base + r_context + effect = rating_mu).

    `df` needs fpl_id, position, the minutes model's p60 and p_play, and for
    the context term xg_for, xg_against and venue (as `fixture_goals` gives).
    """
    pos = pl.col("position")

    def lookup(table: dict, role: str | None, default: float) -> pl.Expr:
        mapping = {p: (v[role] if role else v) for p, v in table.items()}
        return pos.replace_strict(mapping, default=default, return_dtype=pl.Float64)

    # P(60 | features at all) from the minutes model: p60 over p_play, both
    # availability-weighted, so the ratio is availability-free.
    prior = (pl.when(pl.col("p_play") > 0).then(pl.col("p60") / pl.col("p_play")).otherwise(0.5)
             .clip(0.02, 0.98).fill_null(0.5))
    a = RATING_START_PRIOR_MATCHES
    if "home" not in df.columns and "venue" in df.columns:
        df = df.with_columns((pl.col("venue") == "H").cast(pl.Float64).alias("home"))
    have_ctx = all(c in df.columns for c in CONTEXT_FEATURES)
    s_start = lookup(fit_.sigma, "start", COLD_SIGMA["start"])
    s_cameo = lookup(fit_.sigma, "cameo", COLD_SIGMA["cameo"])
    df = df.join(fit_.players, on="fpl_id", how="left").with_columns(
        pl.col("n_eff").fill_null(0.0),
        pl.col("obs_weight").fill_null(0.0),
        # Team news (team_news.apply) replaces the history-based estimate.
        pl.coalesce(
            pl.col("p_start_override") if "p_start_override" in df.columns else pl.lit(None, pl.Float64),
            (pl.col("start_w").fill_null(0.0) + a * prior) / (pl.col("rated_w").fill_null(0.0) + a),
        ).clip(0.0, 1.0).alias("p_start"),
        (_context_term(fit_.context) if have_ctx else pl.lit(0.0)).alias("r_context"),
    ).with_columns(
        (pl.col("obs_weight") * pl.col("resid_mean").fill_null(0.0)
         + _touch_term(fit_.touch)).alias("effect"),
        # The spreads already carry a known player's effect error; one with no
        # earlier rating adds the whole between-player variance, s2 / k.
        pl.when(pl.col("n_eff") > 0).then(0.0)
        .otherwise(s_start ** 2 / lookup(fit_.k, None, RATING_K_BOUNDS[1])).alias("_veff"),
    ).with_columns(
        (lookup(fit_.base, "start", COLD_BASE["start"]) + pl.col("r_context") + pl.col("effect"))
        .alias("mu_start"),
        (lookup(fit_.base, "cameo", COLD_BASE["cameo"]) + pl.col("r_context") + pl.col("effect"))
        .alias("mu_cameo"),
        (RATING_SIGMA_SCALE * (s_start ** 2 + pl.col("_veff")).sqrt()).alias("sigma_start"),
        (RATING_SIGMA_SCALE * (s_cameo ** 2 + pl.col("_veff")).sqrt()).alias("sigma_cameo"),
    )
    p = pl.col("p_start")
    second = (p * (pl.col("sigma_start") ** 2 + pl.col("mu_start") ** 2)
              + (1 - p) * (pl.col("sigma_cameo") ** 2 + pl.col("mu_cameo") ** 2))
    return df.with_columns(
        (p * pl.col("mu_start") + (1 - p) * pl.col("mu_cameo")).alias("rating_mu"),
        # The position-role level alone, blended by p_start: with r_context
        # and effect it sums to rating_mu (the breakdown the drill-down shows).
        (p * lookup(fit_.base, "start", COLD_BASE["start"])
         + (1 - p) * lookup(fit_.base, "cameo", COLD_BASE["cameo"])).alias("rating_base"),
    ).with_columns(
        (second - pl.col("rating_mu") ** 2).clip(1e-4, None).sqrt().alias("rating_sigma"),
    ).drop("resid_mean", "start_w", "rated_w", "_veff", "touch_z")


def _component_cdf(mu: np.ndarray, sigma: np.ndarray, shape: np.ndarray | None,
                   edges: np.ndarray) -> np.ndarray:
    """P(R < edge) per row and edge for R = mu + sigma * Z, Z drawn from
    `shape` (a standard normal when there is none). Each quantile is smoothed
    by a normal kernel RATING_SHAPE_KERNEL sigmas wide so the steps of a finite
    sample do not land on band edges; the kernel's variance is taken out of
    the quantiles so the total spread stays sigma."""
    from .league import _norm_cdf

    sigma = np.clip(sigma, 1e-6, None)
    if shape is None:
        return _norm_cdf((edges[None, :] - mu[:, None]) / sigma[:, None])
    # The standardised CDF F(t) = mean_j Phi((t - z_j) / h) is tabulated once
    # on a fine grid and interpolated, so the cost is rows x edges rather than
    # rows x quantiles x edges (2.2s -> milliseconds on the app's 18k rows).
    h = RATING_SHAPE_KERNEL
    z = shape * math.sqrt(max(1.0 - h ** 2, 0.0))
    grid = np.linspace(-10.0, 10.0, 4001)
    table = _norm_cdf((grid[:, None] - z[None, :]) / h).mean(axis=1)
    t = (edges[None, :] - mu[:, None]) / sigma[:, None]
    return np.interp(t, grid, table)


def distribution(fit_: RatingFit, df: pl.DataFrame, edges: np.ndarray) -> np.ndarray:
    """P(R < edge) for each row of a `predict` frame, under the start/cameo
    mixture with each component's empirical shape (rows x edges)."""
    out = np.zeros((df.height, len(edges)))
    positions = np.array(df["position"].to_list(), dtype=object)
    p = df["p_start"].to_numpy()
    comps = (("start", df["mu_start"].to_numpy(), df["sigma_start"].to_numpy(), p),
             ("cameo", df["mu_cameo"].to_numpy(), df["sigma_cameo"].to_numpy(), 1.0 - p))
    for position in set(positions.tolist()):
        idx = np.flatnonzero(positions == position)
        for role, mu, sigma, weight in comps:
            shape = fit_.shape.get(position, {}).get(role) if RATING_EMPIRICAL_SHAPE else None
            out[idx] += weight[idx, None] * _component_cdf(mu[idx], sigma[idx], shape, edges)
    return out
