"""history.py on synthetic payloads. No network, no real data."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from flive import history, store


def h(fixture, rnd, *, home=True, hs=2, as_=1, minutes=90, element=7, **kw):
    row = {
        "element": element, "fixture": fixture, "round": rnd,
        "opponent_team": 9, "was_home": home,
        "kickoff_time": f"2026-08-{10 + rnd:02d}T15:00:00Z",
        "team_h_score": hs, "team_a_score": as_, "minutes": minutes,
        "starts": 1, "total_points": 6, "goals_scored": 1, "assists": 0,
        "bps": 30, "influence": "40.2", "creativity": "12.0", "threat": "33.0",
        "ict_index": "8.5", "expected_goals": "0.61", "expected_assists": "0.05",
        "expected_goals_conceded": "1.10", "defensive_contribution": 4,
        "tackles": 2, "recoveries": 5, "clearances_blocks_interceptions": 1,
        "saves": 0, "clean_sheets": 0, "goals_conceded": 1, "yellow_cards": 1,
        "red_cards": 0, "own_goals": 0, "penalties_missed": 0,
        "penalties_saved": 0, "value": 75, "selected": 1000,
    }
    row.update(kw)
    return row


def test_field_mapping():
    [r] = history.parse_history({"history": [h(101, 3)]}, team_id=4)
    assert r["gw"] == 3 and r["fixture_id"] == 101 and r["fpl_id"] == 7
    assert r["team_id"] == 4 and r["opponent_team"] == 9 and r["was_home"] is True
    assert r["kickoff_time"] == datetime(2026, 8, 13, 15, tzinfo=UTC)
    assert r["expected_goals"] == pytest.approx(0.61)
    assert r["influence"] == pytest.approx(40.2)
    assert r["defensive_contribution"] == 4 and r["yellow_cards"] == 1
    # Everything else the schema declares round-trips through conform.
    df = store.conform("player_matches", [r])
    assert df.columns == list(store.SCHEMAS["player_matches"])
    assert df.null_count().row(0) == (0,) * len(df.columns)


def test_home_away_score_flip():
    home, away = history.parse_history(
        {"history": [h(1, 1, home=True, hs=3, as_=1), h(2, 2, home=False, hs=3, as_=1)]},
        team_id=4,
    )
    assert (home["team_score"], home["opp_score"]) == (3, 1)
    assert (away["team_score"], away["opp_score"]) == (1, 3)


def test_club_from_fixture_beats_current_club():
    # Moved clubs mid-season: the fixture says who they played for.
    sides = {1: (11, 9), 2: (9, 12)}
    a, b = history.parse_history(
        {"history": [h(1, 1, home=True), h(2, 2, home=False)]}, team_id=4, sides=sides
    )
    assert a["team_id"] == 11 and b["team_id"] == 12


def test_unplayed_rows_dropped_and_empty_payload():
    rows = history.parse_history({"history": [h(1, 1, minutes=0), h(2, 2)]}, team_id=4)
    assert [r["fixture_id"] for r in rows] == [2]
    assert history.parse_history({}, team_id=4) == []


def test_matches_dedupes_keeping_latest(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    t0 = datetime(2026, 9, 1, tzinfo=UTC)
    old = history.parse_history({"history": [h(1, 1, bps=10), h(2, 2)]}, 4, captured_at=t0)
    new = history.parse_history(
        {"history": [h(1, 1, bps=25)]}, 4, captured_at=t0 + timedelta(days=1)
    )
    store.write("player_matches", store.conform("player_matches", new))
    store.write("player_matches", store.conform("player_matches", old))
    df = history.matches()
    assert df.height == 2
    assert df.filter(pl.col("fixture_id") == 1)["bps"].item() == 25


def test_finished_gw():
    events = [
        {"id": 1, "finished": True, "data_checked": True},
        {"id": 2, "finished": True, "data_checked": False},
        {"id": 3, "finished": False, "data_checked": False},
    ]
    assert history.finished_gw({"events": events}) == 1
    assert history.settled_gws({"events": events}) == {1}
    assert history.finished_gw({"events": []}) is None
