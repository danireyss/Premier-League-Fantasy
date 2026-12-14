"""Read-side helpers for the drill-down views: a player's band histogram and
the fixture ticker.

Nothing here models anything new. `band_distribution` breaks down the same
integral `league.band_points` collapses into one number, and the ticker
repackages the club ratings `project.fixture_goals` already builds into one row
per club per gameweek.

## Where the distribution comes from

Under the fitted model (`config.RATING_MODEL = "fitted"`) a projection row
carries `band_probs`: the probability of each band under the start/cameo
mixture with its empirical tails, the very distribution `pts_rating_raw`,
`p_excellent` and `p_negative` are integrated from. The histogram reads it, so
the chart and the numbers beside it cannot disagree. A row without it (the
"structural" fallback, or a hand-built frame) is drawn from N(rating_mu,
rating_sigma), which is what that path integrates.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import project, queries, store
from .config import (
    RATING_BANDS,
    RATING_CEILING,
    RATING_FLOOR,
    TOP_BAND_POINTS,
)
from .league import _norm_cdf


# ---------------------------------------------------------------------------
# Band histogram
# ---------------------------------------------------------------------------

def _bands() -> list[tuple[float, float, int]]:
    """(lo, hi, points) for every band, the top one included.

    Bounds are on the continuous scale, as RATING_BANDS writes them. The bottom
    band is drawn from RATING_FLOOR and the top band to RATING_CEILING, because
    those are the scale's own limits.
    """
    out: list[tuple[float, float, int]] = []
    lo = RATING_FLOOR
    for edge, pts in RATING_BANDS:
        out.append((lo, edge, pts))
        lo = edge
    out.append((lo, RATING_CEILING, TOP_BAND_POINTS))
    return out


def _label(lo: float, hi: float, first: bool, last: bool) -> str:
    """The band as the league quotes it, to one decimal: [6.95, 7.15) reads
    "7.0–7.1". The outer bands end at the scale limits rather than 0.05 inside
    them."""
    a = lo if first else lo + 0.05
    b = hi if last else hi - 0.05
    return f"{a:.1f}–{b:.1f}"


def band_distribution(mu: float, sigma: float, probs=None) -> pl.DataFrame:
    """Probability of landing in each band for one player-fixture.

    `probs`, when given (a projection row's `band_probs`, bottom band first),
    is used as is. Otherwise the rating is taken as N(mu, sigma):

    Tails are handled the way `league.band_points` handles them. The bottom
    band takes every rating from minus infinity up to its edge, and the top band
    every rating from its edge to plus infinity. Clipping to RATING_FLOOR and
    RATING_CEILING is therefore a matter of labelling only: any mass beyond the
    scale goes to the outermost band, the probabilities sum to exactly one, and
    sum(points x prob) equals `band_points` for the same mu and sigma.
    """
    bands = _bands()
    if probs is not None and len(probs) == len(bands):
        prob = np.clip(np.asarray(probs, dtype=float), 0.0, None)
    else:
        edges = np.array([edge for edge, _ in RATING_BANDS], dtype=float)
        s = max(float(sigma), 1e-6)  # same guard as band_points
        cdf = _norm_cdf((edges - float(mu)) / s)
        lower = np.concatenate([[0.0], cdf])
        upper = np.concatenate([cdf, [1.0]])
        prob = np.clip(upper - lower, 0.0, None)

    n = len(bands)
    return pl.DataFrame(
        {
            "band_label": [_label(lo, hi, i == 0, i == n - 1) for i, (lo, hi, _) in enumerate(bands)],
            "lo": [lo for lo, _, _ in bands],
            "hi": [hi for _, hi, _ in bands],
            "points": [pts for _, _, pts in bands],
            "prob": prob,
        },
        schema={
            "band_label": pl.Utf8,
            "lo": pl.Float64,
            "hi": pl.Float64,
            "points": pl.Int32,
            "prob": pl.Float64,
        },
    )


def player_band_distribution(proj: pl.DataFrame, fpl_id: int) -> pl.DataFrame:
    """`band_distribution` for every upcoming fixture of one player.

    `proj` is the output of `queries.league_projections`. One block of bands
    per fixture, keyed by fixture_id, gw and opponent where `proj` has them,
    so a double gameweek shows as two histograms.
    """
    if proj.is_empty() or "rating_mu" not in proj.columns:
        return pl.DataFrame()
    rows = proj.filter(pl.col("fpl_id") == fpl_id)
    keys = [c for c in ("fixture_id", "gw", "opponent", "venue") if c in rows.columns]
    parts = []
    for row in rows.iter_rows(named=True):
        parts.append(
            band_distribution(row["rating_mu"], row["rating_sigma"], row.get("band_probs"))
            .with_columns(
                *[pl.lit(row[k]).alias(k) for k in keys]
            )
        )
    if not parts:
        return pl.DataFrame()
    return pl.concat(parts).select(*keys, "band_label", "lo", "hi", "points", "prob")


# ---------------------------------------------------------------------------
# Fixture ticker
# ---------------------------------------------------------------------------
# Difficulty is expected goal difference against, xg_against - xg_for, taken
# from `project.fixture_goals` over the `queries.team_strength` ratings. That is
# the same scoreline the projection itself prices, so the ticker and the xP
# columns cannot disagree about a fixture. Positive is hard and negative is
# easy, in goals. It counts venue once, through HOME_ATTACK and AWAY_ATTACK.
#
# FPL's 1-5 rating comes along as `fdr` for reference. It becomes the
# difficulty itself only when no club ratings exist at all, as before a ball
# is kicked. That choice applies to the whole frame and the `measure` column
# records it, so the two scales never sit in one heatmap.

MEASURE_XGD = "xgd"
MEASURE_FDR = "fdr"


def _team_codes() -> dict[int, str]:
    """team_id -> FPL's three-letter code, from the latest fpl_teams capture."""
    try:
        lf = store.scan("fpl_teams")
        latest = lf.select(pl.col("captured_at").max()).collect().item()
        if latest is None:
            return {}
        teams = lf.filter(pl.col("captured_at") == latest).select("team_id", "short_name").collect()
    except Exception:
        return {}
    return {
        int(t): str(s)
        for t, s in teams.iter_rows()
        if t is not None and s is not None
    }


def _sides(upcoming: pl.DataFrame) -> pl.DataFrame:
    """Two rows per fixture, one from each club's side, without club ratings."""
    parts = []
    for venue, own, opp, own_name, opp_name, diff in (
        ("H", "home_team_id", "away_team_id", "home_name", "away_name", "home_difficulty"),
        ("A", "away_team_id", "home_team_id", "away_name", "home_name", "away_difficulty"),
    ):
        parts.append(
            upcoming.select(
                "fixture_id",
                "gw",
                "kickoff_time",
                pl.col(own).alias("team_id"),
                pl.col(own_name).alias("club"),
                pl.col(opp).alias("opponent_id"),
                pl.col(opp_name).alias("opponent"),
                pl.lit(venue).alias("venue"),
                pl.col(diff).cast(pl.Float64).alias("fdr"),
            )
        )
    return pl.concat(parts)


_LONG_SCHEMA = {
    "team_id": pl.Int32,
    "club": pl.Utf8,
    "gw": pl.Int32,
    "label": pl.Utf8,
    "difficulty": pl.Float64,
    "fdr": pl.Float64,
    "n_fixtures": pl.UInt32,
    "measure": pl.Utf8,
}


def fixture_ticker_long(n_gws: int = 6) -> pl.DataFrame:
    """One row per club per upcoming gameweek, for an Altair heatmap.

    Columns: team_id, club, gw, label (e.g. "ARS (H)"), difficulty, fdr,
    n_fixtures, measure.

    * Blank: the row is still there, with a null label and difficulty and an
      n_fixtures of 0, so the heatmap shows a gap rather than a missing club.
    * Double: both opponents in one label ("ARS (H), CHE (A)", in kickoff
      order), with difficulty and fdr averaged over the two.

    Starts at `queries.next_deadline_gw()`, the first gameweek nobody has
    kicked off in: a gameweek already under way is no longer one to plan for,
    and showing it put played matches on the ticker. Falls back to the
    upcoming list when no deadline is known.
    """
    gws = queries.upcoming_gameweeks(n_gws + 1)
    deadline = queries.next_deadline_gw()
    if deadline is not None:
        gws = [g for g in gws if g >= deadline]
    gws = gws[:n_gws]
    sched = queries.latest_schedule()
    if not gws or sched.is_empty():
        return pl.DataFrame(schema=_LONG_SCHEMA)

    upcoming = sched.filter(~pl.col("finished") & pl.col("gw").is_in(gws))
    sides = _sides(upcoming)

    measure = MEASURE_FDR
    ratings = queries.team_strength()
    if not ratings.is_empty():
        goals = project.fixture_goals(upcoming, ratings)
        if not goals.is_empty():
            sides = sides.join(
                goals.select(
                    "fixture_id", "team_id",
                    (pl.col("xg_against") - pl.col("xg_for")).alias("xgd"),
                ),
                on=["fixture_id", "team_id"],
                how="left",
            )
            measure = MEASURE_XGD
    sides = sides.with_columns(
        (pl.col("xgd") if measure == MEASURE_XGD else pl.col("fdr")).alias("difficulty")
    )

    codes = _team_codes()
    sides = sides.with_columns(
        pl.col("opponent_id")
        .replace_strict(codes, default=None, return_dtype=pl.Utf8)
        .fill_null(pl.col("opponent").str.slice(0, 3).str.to_uppercase())
        .alias("code")
    ).with_columns(
        pl.format("{} ({})", pl.col("code"), pl.col("venue")).alias("cell")
    )

    cells = (
        sides.sort("kickoff_time", nulls_last=True)
        .group_by(["team_id", "gw"], maintain_order=True)
        .agg(
            pl.col("cell").str.join(", ").alias("label"),
            pl.col("difficulty").mean(),
            pl.col("fdr").mean(),
            pl.len().alias("n_fixtures"),
        )
    )

    # Every club in the schedule, finished fixtures included, so a club with no
    # fixture left in the window still gets its row of blanks.
    clubs = pl.concat(
        [
            sched.select(pl.col("home_team_id").alias("team_id"), pl.col("home_name").alias("club")),
            sched.select(pl.col("away_team_id").alias("team_id"), pl.col("away_name").alias("club")),
        ]
    ).unique(subset=["team_id"])
    grid = clubs.join(pl.DataFrame({"gw": gws}, schema={"gw": pl.Int32}), how="cross")

    return (
        grid.join(cells, on=["team_id", "gw"], how="left")
        .with_columns(
            pl.col("n_fixtures").fill_null(0),
            pl.lit(measure).alias("measure"),
        )
        .select([pl.col(c).cast(dt) for c, dt in _LONG_SCHEMA.items()])
        .sort(["club", "gw"])
    )


def fixture_ticker(n_gws: int = 6) -> pl.DataFrame:
    """One row per club and two columns per upcoming gameweek: "GW{n}" holds
    the opponent label and "GW{n} diff" the difficulty. Both are null in a
    blank.

    `avg_diff` is the mean difficulty over the gameweeks a club plays in. A
    double counts once, at its averaged value, so a club does not look harder
    for playing more. Rows are sorted easiest first, and the frame carries the
    same `measure` column as `fixture_ticker_long`.
    """
    long = fixture_ticker_long(n_gws)
    if long.is_empty():
        return pl.DataFrame()
    measure = long["measure"][0]
    gws = sorted(long["gw"].unique().to_list())

    labels = long.pivot(on="gw", index=["team_id", "club"], values="label")
    diffs = long.pivot(on="gw", index=["team_id"], values="difficulty")
    labels = labels.rename({str(g): f"GW{g}" for g in gws})
    diffs = diffs.rename({str(g): f"GW{g} diff" for g in gws})
    avg = long.group_by("team_id").agg(pl.col("difficulty").mean().alias("avg_diff"))

    ordered = [c for g in gws for c in (f"GW{g}", f"GW{g} diff")]
    return (
        labels.join(diffs, on="team_id", how="left")
        .join(avg, on="team_id", how="left")
        .with_columns(pl.lit(measure).alias("measure"))
        .select("team_id", "club", *ordered, "avg_diff", "measure")
        .sort("avg_diff", nulls_last=True)
    )
