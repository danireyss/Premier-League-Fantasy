"""Walk-forward backtest: no leakage, as-of totals, hand-checked metrics.

Runs entirely against a temporary data dir with a synthetic four-club league;
the real store is never read or written.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
from datetime import UTC, datetime, timedelta

os.environ.setdefault("FLIVE_DATA_DIR", tempfile.mkdtemp(prefix="flive-test-"))

import numpy as np
import polars as pl
import pytest

from flive import backtest, league, store

TEAMS = [1, 2, 3, 4]
ROSTER = ["GKP", "DEF", "DEF", "MID", "MID", "FWD", "MID"]  # last one is a sub
# Round robin: gw -> [(home, away)]
PAIRS = {1: [(1, 2), (3, 4)], 2: [(1, 3), (2, 4)], 3: [(1, 4), (2, 3)],
         4: [(2, 1), (4, 3)], 5: [(3, 1), (4, 2)]}
T0 = datetime(2025, 8, 15, tzinfo=UTC)


def _pid(team: int, slot: int) -> int:
    return team * 100 + slot


def _board() -> list[dict]:
    rows = []
    for t in TEAMS:
        for s, pos in enumerate(ROSTER):
            rows.append({"captured_at": T0, "fpl_id": _pid(t, s), "web_name": f"P{t}{s}",
                         "full_name": f"Player {t} {s}", "team_id": t, "team_name": f"T{t}",
                         "position": pos, "now_cost": 50, "status": "a", "minutes": 0})
    return rows


def _fixtures() -> list[dict]:
    out = []
    for gw, pairs in PAIRS.items():
        for i, (h, a) in enumerate(pairs):
            out.append({"captured_at": T0, "fixture_id": gw * 10 + i, "gw": gw,
                        "kickoff_time": T0 + timedelta(days=7 * gw, hours=i),
                        "home_team_id": h, "away_team_id": a, "home_name": f"T{h}",
                        "away_name": f"T{a}", "home_difficulty": 3, "away_difficulty": 3,
                        "started": True, "finished": True})
    return out


def _matches(rng: random.Random, gws=PAIRS) -> list[dict]:
    rows = []
    for gw in gws:
        for i, (h, a) in enumerate(PAIRS[gw]):
            for team, opp, home in ((h, a, True), (a, h, False)):
                for s, pos in enumerate(ROSTER):
                    sub = s == len(ROSTER) - 1
                    mins = rng.randint(10, 30) if sub else 90
                    rows.append({
                        "captured_at": T0, "gw": gw, "fixture_id": gw * 10 + i,
                        "fpl_id": _pid(team, s), "team_id": team, "opponent_team": opp,
                        "was_home": home, "kickoff_time": T0 + timedelta(days=7 * gw, hours=i),
                        "team_score": 1, "opp_score": 1, "minutes": mins, "starts": 0 if sub else 1,
                        "goals_scored": int(rng.random() < 0.15), "assists": int(rng.random() < 0.1),
                        "bps": rng.randint(5, 30), "influence": rng.uniform(5, 40),
                        "creativity": rng.uniform(0, 30), "threat": rng.uniform(0, 40),
                        "ict_index": rng.uniform(1, 10), "expected_goals": rng.uniform(0, 0.5),
                        "expected_assists": rng.uniform(0, 0.3),
                        "expected_goals_conceded": rng.uniform(0.5, 2.0) * mins / 90,
                        "defensive_contribution": rng.randint(0, 12), "tackles": rng.randint(0, 4),
                        "recoveries": rng.randint(0, 8), "clearances_blocks_interceptions": rng.randint(0, 6),
                        "saves": rng.randint(0, 5) if pos == "GKP" else 0,
                        "clean_sheets": 0, "goals_conceded": 1, "yellow_cards": int(rng.random() < 0.1),
                        "red_cards": 0, "own_goals": 0, "penalties_missed": 0, "penalties_saved": 0,
                        "total_points": rng.randint(1, 8),
                    })
    return rows


def _truth(rng: random.Random, gws=PAIRS, at=None) -> list[dict]:
    at = at or T0
    rows = []
    for gw in gws:
        for t in TEAMS:
            for s in range(len(ROSTER)):
                r = round(rng.gauss(6.9, 0.6), 1)
                rows.append({"captured_at": at, "gw": gw, "fpl_id": _pid(t, s), "web_name": f"P{t}{s}",
                             "rating": r, "rating_lo": r, "rating_hi": r,
                             "points": league.points_for(r)})
    return rows


@pytest.fixture(autouse=True)
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    rng = random.Random(7)
    store.write("fpl_players", store.conform("fpl_players", _board()))
    store.write("fixtures", store.conform("fixtures", _fixtures()))
    store.write("player_matches", store.conform("player_matches", _matches(rng)))
    store.write("league_scores", store.conform("league_scores", _truth(rng)))
    return tmp_path


def _key(df: pl.DataFrame) -> pl.DataFrame:
    return df.select("fpl_id", "rating_mu", "rating_sigma", "pts_rating_raw", "xp", "xmins").sort("fpl_id")


# ---------------------------------------------------------------------------
# Leakage
# ---------------------------------------------------------------------------

def test_future_rows_do_not_change_prediction():
    g = 3
    before = _key(backtest.predict(g))
    assert before.height == len(TEAMS) * len(ROSTER)

    # Plant absurd gw-g and later stats and ratings.
    rng = random.Random(99)
    later = [r for r in _matches(rng, gws=[3, 4, 5])]
    for r in later:
        r.update(captured_at=T0 + timedelta(days=365), expected_goals=9.0, influence=500.0,
                 minutes=90, saves=30, goals_scored=5)
    store.write("player_matches", store.conform("player_matches", later))
    planted = _truth(rng, gws=[3, 4, 5], at=T0 + timedelta(days=365))
    for r in planted:
        r.update(rating=10.0, rating_lo=10.0, rating_hi=10.0)
    store.write("league_scores", store.conform("league_scores", planted))

    after = _key(backtest.predict(g))
    # Equal to float noise, not bit-for-bit: the per-player sum over fixtures
    # runs through a group_by whose summation order is not fixed, so xp can
    # move by an ulp between two identical runs. Any leak is far above 1e-12.
    from polars.testing import assert_frame_equal
    assert_frame_equal(before, after, check_exact=False, rel_tol=1e-12, abs_tol=1e-12)


def test_past_ratings_do_reach_prediction():
    """Sanity for the test above: the observed blend is actually wired in."""
    g = 3
    before = _key(backtest.predict(g))
    planted = _truth(random.Random(1), gws=[1], at=T0 + timedelta(days=365))
    for r in planted:
        r.update(rating=9.9, rating_lo=9.9, rating_hi=9.9)
    store.write("league_scores", store.conform("league_scores", planted))
    after = _key(backtest.predict(g))
    assert (after["rating_mu"] > before["rating_mu"]).all()


def test_obs_as_of_only_uses_earlier_gameweeks():
    obs = backtest.obs_as_of(3)
    scores = league._scores().filter(pl.col("gw") < 3)
    assert obs["obs_n"].max() == 2
    pid = _pid(1, 0)
    want = scores.filter(pl.col("fpl_id") == pid)["rating"].mean()
    assert obs.filter(pl.col("fpl_id") == pid)["obs_mean"].item() == pytest.approx(want)
    assert set(obs.columns) == set(league.observed_ratings().columns)
    assert backtest.obs_as_of(1).is_empty()


# ---------------------------------------------------------------------------
# as_of totals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("g", [1, 2, 4])
def test_as_of_totals_match_history(g):
    from flive import history

    hist = history.matches()
    world = backtest.as_of(g)
    want = (hist.filter(pl.col("gw") < g).group_by("fpl_id")
            .agg(*[pl.col(src).sum().cast(pl.Float64).alias(dst) for dst, src in backtest.SUMS.items()]))
    got = world.players.select("fpl_id", *backtest.SUMS).join(want, on="fpl_id", how="left", suffix="_w")
    for c in backtest.SUMS:
        np.testing.assert_allclose(got[c].to_numpy(), got[f"{c}_w"].fill_null(0.0).to_numpy(), err_msg=c)
    played = world.played
    if g == 1:
        assert played.is_empty()
    else:
        assert (played["matches"] == g - 1).all() and played.height == len(TEAMS)
    assert set(world.schedule["gw"].to_list()) == {g}
    # Columns the model reads exist.
    for c in ("xg_per_90", "xa_per_90", "status", "chance_next_round", "position", "team_id", "xgc"):
        assert c in world.players.columns


def test_schedule_rebuilt_from_history_without_fixture_list():
    from flive import history

    hist = history.matches()
    rebuilt = backtest.schedule_as_of(2, hist, pl.DataFrame()).sort("fixture_id")
    listed = backtest.schedule_as_of(2, hist, backtest._fixtures()).sort("fixture_id")
    for c in ("fixture_id", "home_team_id", "away_team_id"):
        assert rebuilt[c].to_list() == listed[c].to_list()


# ---------------------------------------------------------------------------
# Metrics on hand-computed toys
# ---------------------------------------------------------------------------

def _toy(mu, sigma, rating, lo=None, hi=None, **extra) -> pl.DataFrame:
    n = len(mu)
    rating = [np.nan if r is None else r for r in rating]
    lo = lo or [np.nan] * n
    hi = hi or [np.nan] * n
    lo_eff, hi_eff = backtest.truth_interval(rating, lo, hi)
    band = [league.points_for(r) if not math.isnan(r) else league.points_for(l)
            for r, l in zip(rating, lo)]
    base = {
        "predicted": [True] * n, "rating_mu": mu, "rating_sigma": sigma, "rating": rating,
        "lo_eff": lo_eff, "hi_eff": hi_eff, "actual_band": [float(b) for b in band],
        "pts_rating_raw": [float(b) for b in band], "xp": [0.0] * n, "points": [0.0] * n,
        "p_excellent": [0.0] * n, "p_negative": [0.0] * n,
    }
    base.update(extra)
    return pl.DataFrame(base)


def test_perfect_model_has_zero_error():
    m = backtest.metrics(_toy([6.5, 7.2, 8.1], [0.3] * 3, [6.5, 7.2, 8.1],
                              p_excellent=[0.0, 0.0, 1.0]))
    assert m["mae"] == 0 and m["bias"] == 0 and m["band_mae"] == 0
    assert m["brier_10"] == 0 and m["brier_neg"] == 0
    # mu dead centre of a ±0.05 window with sigma 0.3.
    want = math.log(2 * league._norm_cdf(np.array([0.05 / 0.3]))[0] - 1)
    assert m["ll"] == pytest.approx(want, abs=1e-6)


def test_known_ll_bias_and_brier():
    # Exact 7.0 predicted at 7.5 (sd 0.5): window [6.95, 7.05) -> z in [-1.1, -0.9).
    # Interval row [6.95, 7.15) predicted at 7.05 (sd 0.1): z in [-1, 1).
    m = backtest.metrics(_toy(
        [7.5, 7.05], [0.5, 0.1], [7.0, None], lo=[np.nan, 6.95], hi=[np.nan, 7.15],
        p_excellent=[0.2, 0.0], p_negative=[0.1, 0.0],
    ))
    cdf = lambda z: float(league._norm_cdf(np.array([z]))[0])  # noqa: E731
    ll1 = math.log(cdf(-0.9) - cdf(-1.1))
    ll2 = math.log(cdf(1.0) - cdf(-1.0))
    assert m["ll"] == pytest.approx((ll1 + ll2) / 2, abs=1e-6)
    assert m["n_exact"] == 1 and m["n_interval"] == 1
    assert m["mae"] == pytest.approx(0.5) and m["bias"] == pytest.approx(0.5)
    assert m["brier_10"] == pytest.approx((0.2**2 + 0.0) / 2)
    assert m["brier_neg"] == pytest.approx((0.1**2 + 0.0) / 2)


def test_open_ended_bands_and_floor():
    lo, hi = backtest.truth_interval([np.nan, np.nan], [league.RATING_FLOOR, 9.25],
                                     [4.95, league.RATING_CEILING])
    assert lo[0] < -10 and hi[1] > 20
    # A hopeless prediction is floored, not -inf.
    ll = backtest.interval_loglik([3.0], [0.01], [9.0], [9.1])
    assert ll[0] == pytest.approx(math.log(backtest.P_FLOOR))


def test_unpredicted_are_counted_not_scored():
    df = _toy([7.0, 7.0], [0.3, 0.3], [7.0, 3.0]).with_columns(
        pl.Series("predicted", [True, False]))
    m = backtest.metrics(df)
    assert m["n"] == 1 and m["unpredicted"] == 1 and m["mae"] == 0


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def test_run_end_to_end_and_overrides():
    rows, summary = backtest.run()
    # gw1 has no history before it, so nobody has minutes: all unpredicted.
    assert summary["by_gw"]["1"]["n"] == 0
    assert summary["by_gw"]["1"]["unpredicted"] == len(TEAMS) * len(ROSTER)
    assert summary["by_gw"]["3"]["n"] == len(TEAMS) * len(ROSTER)
    assert set(summary["by_role"]) == {"starter", "cameo"}
    assert summary["overall"]["n"] + summary["overall"]["unpredicted"] == rows.height
    assert summary["overall"]["ll"] < 0
    # A config override reaches the model and is undone afterwards.
    from flive import rating_model

    prior = rating_model.RATING_BASE_PRIOR_ROWS
    rows2, _ = backtest.run(config={"RATING_BASE_PRIOR_ROWS": 1e6, "RATING_CONTEXT": False})
    assert rating_model.RATING_BASE_PRIOR_ROWS == prior
    assert rating_model.RATING_CONTEXT is True
    a = rows.filter(pl.col("gw") == 4)["rating_mu"].to_numpy()
    b = rows2.filter(pl.col("gw") == 4)["rating_mu"].to_numpy()
    assert not np.allclose(a, b)
    assert "overall" in backtest.format_table(summary)


def test_pluggable_model():
    def constant(players, schedule, played, obs=None):
        out = league.expected_points(players, schedule, played, obs=obs)
        return out.with_columns(pl.lit(7.0).alias("rating_mu"))

    rows, _ = backtest.run(gws=[3], model=constant)
    assert (rows["rating_mu"] == 7.0).all()


def test_structural_switch_still_runs():
    _, summary = backtest.run(gws=[3], config={"RATING_MODEL": "structural"})
    assert summary["overall"]["n"] == len(TEAMS) * len(ROSTER)
    assert league.RATING_MODEL == "fitted"


# ---------------------------------------------------------------------------
# Reference models and the side-by-side comparison
# ---------------------------------------------------------------------------

def test_league_mean_reference_is_mean_of_earlier_ratings():
    g = 3
    out = backtest.predict(g, model=backtest.league_mean_model)
    earlier = league._scores().filter(pl.col("gw") < g)["rating"]
    assert np.allclose(out["rating_mu"].to_numpy(), earlier.mean())
    assert np.allclose(out["rating_sigma"].to_numpy(), earlier.std())


def test_own_mean_reference_shrinks_to_league_mean():
    g = 4
    out = backtest.predict(g, model=backtest.own_mean_model)
    earlier = league._scores().filter(pl.col("gw") < g)
    lm = earlier["rating"].mean()
    pid = _pid(2, 3)
    own = earlier.filter(pl.col("fpl_id") == pid)["rating"]
    k = backtest.REFERENCE_PRIOR_MATCHES
    want = (own.sum() + k * lm) / (own.len() + k)
    assert out.filter(pl.col("fpl_id") == pid)["rating_mu"].item() == pytest.approx(want)


def test_compare_scores_every_model_on_the_same_rows():
    out = backtest.compare(gws=[3, 4])
    assert set(out) == {"model", "league_mean", "own_mean_k4"}
    ns = {name: s["overall"]["n"] for name, s in out.items()}
    assert len(set(ns.values())) == 1 and ns["model"] > 0
    text = backtest.format_comparison(out)
    assert "own_mean_k4" in text and "overall" in text


def test_rating_fit_is_cached_and_refits_on_new_data():
    from flive import rating_model

    board = store.scan("fpl_players").collect().select("fpl_id", "position")
    a = rating_model.fitted(4, board)
    assert rating_model.fitted(4, board) is a
    planted = _truth(random.Random(5), gws=[2], at=T0 + timedelta(days=1))
    store.write("league_scores", store.conform("league_scores", planted))
    assert rating_model.fitted(4, board) is not a


def test_histogram_matches_the_numbers_it_explains():
    """The drill-down histogram is the fitted distribution itself: its
    expectation is pts_rating_raw and its tails are p_excellent/p_negative."""
    from flive import insight

    g = 4
    world = backtest.as_of(g)
    out = league.expected_points(world.players, world.schedule, world.played,
                                 obs=backtest.obs_as_of(g))
    assert "band_probs" in out.columns
    for row in out.head(6).iter_rows(named=True):
        bands = insight.player_band_distribution(
            out.filter(pl.col("fixture_id") == row["fixture_id"]), row["fpl_id"])
        assert bands["prob"].sum() == pytest.approx(1.0)
        assert (bands["prob"] * bands["points"]).sum() == pytest.approx(row["pts_rating_raw"])
        top = bands.filter(pl.col("lo") >= league.EXCELLENT_FROM - 1e-9)["prob"].sum()
        low = bands.filter(pl.col("hi") <= league.NEGATIVE_BELOW + 1e-9)["prob"].sum()
        assert top == pytest.approx(row["p_excellent"], abs=1e-6)
        assert low == pytest.approx(row["p_negative"], abs=1e-6)


def test_rating_breakdown_sums_to_rating_mu():
    g = 4
    world = backtest.as_of(g)
    out = league.expected_points(world.players, world.schedule, world.played,
                                 obs=backtest.obs_as_of(g))
    total = out["rating_base"] + out["r_context"] + out["effect"]
    assert np.allclose(total.to_numpy(), out["rating_mu"].to_numpy())
