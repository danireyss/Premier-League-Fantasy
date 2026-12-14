"""Tests for flive.insight, on synthetic inputs only, with no store or network."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from flive import insight, league
from flive.config import RATING_BANDS, RATING_CEILING, RATING_FLOOR, TOP_BAND_POINTS


# --- band_distribution ------------------------------------------------------

@pytest.mark.parametrize(
    "mu,sigma",
    [(6.5, 0.57), (7.2, 0.3), (3.1, 0.6), (9.8, 0.6), (5.0, 2.0), (7.0, 0.0)],
)
def test_band_probabilities_sum_to_one(mu, sigma):
    df = insight.band_distribution(mu, sigma)
    assert df["prob"].sum() == pytest.approx(1.0, abs=1e-9)
    assert (df["prob"] >= 0).all()


@pytest.mark.parametrize("mu,sigma", [(6.5, 0.57), (7.4, 0.35), (4.0, 0.8), (9.5, 0.5)])
def test_expectation_matches_league_band_points(mu, sigma):
    df = insight.band_distribution(mu, sigma)
    expected = float((df["points"].cast(pl.Float64) * df["prob"]).sum())
    ref = league.band_points(np.array([mu]), np.array([sigma]))[0]
    assert expected == pytest.approx(ref, abs=1e-9)


def test_mass_concentrates_near_mu():
    mu, sigma = 7.05, 0.2
    df = insight.band_distribution(mu, sigma)
    modal = df.row(int(df["prob"].arg_max()), named=True)
    assert modal["lo"] <= mu < modal["hi"]
    assert modal["band_label"] == "7.0–7.1"
    # Within ±2 sigma holds at least 95% of the mass.
    near = df.filter((pl.col("hi") > mu - 2 * sigma) & (pl.col("lo") < mu + 2 * sigma))
    assert near["prob"].sum() > 0.95


def test_points_and_bounds_match_band_table():
    df = insight.band_distribution(6.5, 0.5)
    assert df.height == len(RATING_BANDS) + 1
    assert df["points"].to_list() == [p for _, p in RATING_BANDS] + [TOP_BAND_POINTS]
    assert df["hi"].to_list()[:-1] == [e for e, _ in RATING_BANDS]
    assert df["lo"][0] == RATING_FLOOR
    assert df["hi"][-1] == RATING_CEILING
    assert df["band_label"][0] == "3.0–4.9"
    assert df["band_label"][-1] == "9.3–10.0"
    assert "6.4–6.5" in df["band_label"].to_list()


def test_tails_go_to_outer_bands():
    assert insight.band_distribution(1.0, 0.3)["prob"][0] == pytest.approx(1.0)
    assert insight.band_distribution(12.0, 0.3)["prob"][-1] == pytest.approx(1.0)


def test_band_probs_are_used_when_present():
    n = len(insight._bands())
    probs = [0.0] * (n - 3) + [0.5, 0.3, 0.2]
    df = insight.band_distribution(6.0, 0.4, probs)
    assert df["prob"].to_list() == pytest.approx(probs)
    # A wrong-length or missing list falls back to the normal.
    assert insight.band_distribution(6.0, 0.4, [1.0])["prob"].sum() == pytest.approx(1.0)
    assert insight.band_distribution(6.0, 0.4, None)["prob"].to_list() == pytest.approx(
        insight.band_distribution(6.0, 0.4)["prob"].to_list())


def test_player_band_distribution_per_fixture():
    proj = pl.DataFrame(
        {
            "fpl_id": [7, 7, 8],
            "fixture_id": [100, 101, 102],
            "gw": [11, 11, 11],
            "rating_mu": [6.8, 7.3, 6.0],
            "rating_sigma": [0.5, 0.5, 0.4],
        }
    )
    out = insight.player_band_distribution(proj, 7)
    assert out["fixture_id"].unique().sort().to_list() == [100, 101]
    sums = out.group_by("fixture_id").agg(pl.col("prob").sum())
    assert sums["prob"].to_list() == pytest.approx([1.0, 1.0])


# --- fixture ticker ----------------------------------------------------------

NAMES = {1: "Arsenal", 2: "Chelsea", 3: "Liverpool", 4: "Man City"}
CODES = {1: "ARS", 2: "CHE", 3: "LIV", 4: "MCI"}


def _schedule() -> pl.DataFrame:
    # GW10: ARS v CHE, LIV v MCI.
    # GW11: ARS v LIV, MCI v ARS -> Arsenal double, Chelsea blank.
    # One finished GW9 fixture, which must be ignored.
    rows = [
        (90, 9, 1, 3, 2, 4, True, datetime(2026, 11, 1, 15, tzinfo=UTC)),
        (100, 10, 1, 2, 2, 3, False, datetime(2026, 11, 8, 15, tzinfo=UTC)),
        (101, 10, 3, 4, 4, 4, False, datetime(2026, 11, 8, 17, tzinfo=UTC)),
        (110, 11, 1, 3, 4, 3, False, datetime(2026, 11, 15, 12, tzinfo=UTC)),
        (111, 11, 4, 1, 2, 5, False, datetime(2026, 11, 18, 20, tzinfo=UTC)),
    ]
    return pl.DataFrame(
        [
            {
                "fixture_id": f, "gw": gw, "home_team_id": h, "away_team_id": a,
                "home_name": NAMES[h], "away_name": NAMES[a],
                "home_difficulty": hd, "away_difficulty": ad,
                "finished": fin, "started": fin, "kickoff_time": ko,
            }
            for f, gw, h, a, hd, ad, fin, ko in rows
        ],
        schema_overrides={"fixture_id": pl.Int32, "gw": pl.Int32, "home_team_id": pl.Int32,
                          "away_team_id": pl.Int32, "home_difficulty": pl.Int32,
                          "away_difficulty": pl.Int32},
    )


def _ratings() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "team_id": pl.Series([1, 2, 3, 4], dtype=pl.Int32),
            "attack": [1.3, 0.9, 1.1, 1.2],
            "defence": [0.8, 1.1, 1.0, 0.9],
            "xg_pm": [1.9, 1.3, 1.6, 1.8],
            "xgc_pm": [1.1, 1.5, 1.4, 1.2],
            "league_xg": [1.4] * 4,
            "league_xgc": [1.4] * 4,
        }
    )


@pytest.fixture
def patched(monkeypatch):
    def install(ratings: pl.DataFrame):
        sched = _schedule()
        monkeypatch.setattr(insight.queries, "latest_schedule", lambda: sched)
        monkeypatch.setattr(insight.queries, "upcoming_gameweeks", lambda limit=8: [10, 11][:limit])
        monkeypatch.setattr(insight.queries, "team_strength", lambda: ratings)
        monkeypatch.setattr(insight, "_team_codes", lambda: CODES)
    return install


def _cell(long: pl.DataFrame, team: int, gw: int) -> dict:
    return long.filter((pl.col("team_id") == team) & (pl.col("gw") == gw)).row(0, named=True)


def test_ticker_long_blank_and_double(patched):
    patched(_ratings())
    long = insight.fixture_ticker_long(6)
    assert long.height == 4 * 2  # every club in every gameweek
    assert set(long["measure"]) == {"xgd"}

    blank = _cell(long, 2, 11)
    assert blank["label"] is None and blank["difficulty"] is None
    assert blank["n_fixtures"] == 0

    double = _cell(long, 1, 11)
    assert double["label"] == "LIV (H), MCI (A)"
    assert double["n_fixtures"] == 2

    single = _cell(long, 1, 10)
    assert single["label"] == "CHE (H)"
    assert _cell(long, 2, 10)["label"] == "ARS (A)"


def test_double_difficulty_is_the_mean(patched):
    from flive import project

    patched(_ratings())
    long = insight.fixture_ticker_long(6)
    goals = project.fixture_goals(_schedule().filter(pl.col("gw") == 11), _ratings())
    ars = goals.filter(pl.col("team_id") == 1)
    expected = float((ars["xg_against"] - ars["xg_for"]).mean())
    assert _cell(long, 1, 11)["difficulty"] == pytest.approx(expected)
    assert _cell(long, 1, 11)["fdr"] == pytest.approx((4 + 5) / 2)


def test_ticker_falls_back_to_fdr_without_ratings(patched):
    patched(pl.DataFrame())
    long = insight.fixture_ticker_long(6)
    assert set(long["measure"]) == {"fdr"}
    assert _cell(long, 1, 10)["difficulty"] == 2.0
    assert _cell(long, 1, 11)["difficulty"] == pytest.approx(4.5)
    assert _cell(long, 2, 11)["difficulty"] is None


def test_ticker_wide(patched):
    patched(_ratings())
    wide = insight.fixture_ticker(6)
    assert wide.height == 4
    assert wide.columns == ["team_id", "club", "GW10", "GW10 diff", "GW11", "GW11 diff",
                            "avg_diff", "measure"]
    chelsea = wide.filter(pl.col("team_id") == 2).row(0, named=True)
    assert chelsea["GW11"] is None and chelsea["GW11 diff"] is None
    assert chelsea["GW10"] == "ARS (A)"
    assert wide["avg_diff"].is_sorted(nulls_last=True)


def test_ticker_empty_schedule(monkeypatch):
    monkeypatch.setattr(insight.queries, "latest_schedule", lambda: pl.DataFrame())
    monkeypatch.setattr(insight.queries, "upcoming_gameweeks", lambda limit=8: [])
    assert insight.fixture_ticker_long().is_empty()
    assert insight.fixture_ticker().is_empty()
