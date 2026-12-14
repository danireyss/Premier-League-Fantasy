"""project.minutes_model's recency weighting, on synthetic frames."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from flive import config, project

T0 = datetime(2026, 8, 15)


def hist_rows(spec):
    """spec: list of (gw, fpl_id, team_id, minutes). Fixture id = team*100+gw."""
    return pl.DataFrame(
        [{"gw": g, "fpl_id": f, "team_id": t, "fixture_id": t * 100 + g,
          "kickoff_time": T0 + timedelta(days=7 * g), "minutes": m, "starts": int(m >= 60)}
         for g, f, t, m in spec]
    )


def players_frame(rows):
    return pl.DataFrame(
        [{"fpl_id": f, "team_id": t, "minutes": float(m), "starts": float(s),
          "status": "a", "chance_next_round": None} for f, t, m, s in rows],
        schema_overrides={"chance_next_round": pl.Int32},
    )


def club_regular(team, gws, fpl_id=1000):
    # A teammate who plays every match, so every club match is on record.
    return [(g, fpl_id + team, team, 90) for g in gws]


def test_role_changer_gets_recent_minutes():
    gws = range(1, 12)
    hist = hist_rows(club_regular(1, gws) + [(10, 7, 1, 90), (11, 7, 1, 90)])
    players = players_frame([(7, 1, 180, 2), (1001, 1, 990, 11)])
    played = pl.DataFrame({"team_id": [1], "matches": [11]})
    season = project.minutes_model(players, played)
    recent = project.minutes_model(players, played, hist=hist)
    s = season.filter(pl.col("fpl_id") == 7).row(0, named=True)
    r = recent.filter(pl.col("fpl_id") == 7).row(0, named=True)
    assert s["xmins"] == pytest.approx(180 / 11)
    # Half-life 2: the last two matches carry 1 + 0.71 of a total ~3.4 weight.
    assert r["xmins"] > 40 and r["p60"] > s["p60"]
    assert r["mins_season"] == pytest.approx(180 / 11)
    # The ever-present regular is unchanged.
    reg = recent.filter(pl.col("fpl_id") == 1001).row(0, named=True)
    assert reg["xmins"] == pytest.approx(90.0)


def test_dropped_player_falls_and_weight_zero_is_season(monkeypatch):
    gws = range(1, 12)
    hist = hist_rows(club_regular(1, gws) + [(g, 8, 1, 90) for g in range(1, 10)])
    players = players_frame([(8, 1, 810, 9)])
    played = pl.DataFrame({"team_id": [1], "matches": [11]})
    r = project.minutes_model(players, played, hist=hist).row(0, named=True)
    assert r["xmins"] < 810 / 11
    monkeypatch.setattr(config, "MINUTES_RECENCY_WEIGHT", 0.0)
    r0 = project.minutes_model(players, played, hist=hist).row(0, named=True)
    assert r0["xmins"] == pytest.approx(810 / 11)


def test_transfer_counts_new_club_from_arrival():
    gws = range(1, 12)
    # Played every match for club 2 up to gw6, then every match for club 1.
    spec = club_regular(1, gws) + club_regular(2, gws)
    spec += [(g, 9, 2, 90) for g in range(1, 7)] + [(g, 9, 1, 90) for g in range(7, 12)]
    players = players_frame([(9, 1, 990, 11)])
    played = pl.DataFrame({"team_id": [1], "matches": [11]})
    rec = project.recent_minutes(players, hist_rows(spec))
    row = rec.row(0, named=True)
    assert row["rec_n"] == 5          # only club 1's matches since he arrived
    assert row["rec_mins"] == pytest.approx(90.0)


def test_no_history_keeps_season():
    players = players_frame([(5, 3, 450, 5)])
    played = pl.DataFrame({"team_id": [3], "matches": [10]})
    r = project.minutes_model(players, played, hist=pl.DataFrame()).row(0, named=True)
    assert r["xmins"] == pytest.approx(45.0)
