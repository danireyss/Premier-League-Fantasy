"""Points -> rating intervals and the league-history importer.

Everything runs against a temporary data dir; the real store is never read or
written. `flive.history` is replaced with a stub so these tests do not depend
on whether the per-match backfill exists yet.
"""

from __future__ import annotations

import os
import sys
import tempfile
import types

os.environ.setdefault("FLIVE_DATA_DIR", tempfile.mkdtemp(prefix="flive-test-"))

import polars as pl
import pytest

from flive import league, store
from flive.config import ASSIST_BONUS, GOAL_BONUS, GOAL_BONUS_BY_POSITION, RATING_CEILING, RATING_FLOOR


@pytest.fixture(autouse=True)
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def history(monkeypatch):
    """A stub `flive.history` whose matches() returns whatever is set."""
    mod = types.ModuleType("flive.history")
    mod.rows = []
    mod.matches = lambda: pl.DataFrame(
        mod.rows,
        schema={"gw": pl.Int32, "fixture_id": pl.Int32, "fpl_id": pl.Int32,
                "goals_scored": pl.Int32, "assists": pl.Int32, "minutes": pl.Int32},
    )
    monkeypatch.setitem(sys.modules, "flive.history", mod)
    import flive
    monkeypatch.setattr(flive, "history", mod, raising=False)
    return mod


BOARD = pl.DataFrame({
    "fpl_id": [1, 2, 3, 4],
    "web_name": ["Saka", "Haaland", "Gabriel", "Gabriel"],
    "full_name": ["Bukayo Saka", "Erling Haaland", "Gabriel dos Santos Magalhães",
                  "Gabriel Fernando de Jesus"],
    "position": ["MID", "FWD", "DEF", "FWD"],
})


# --- rating_interval ------------------------------------------------------

def test_every_band_round_trips():
    table = league._band_table()
    assert table[0][0] == RATING_FLOOR and table[-1][1] == RATING_CEILING
    for lo, hi, pts in table:
        assert league.rating_interval(pts, 0, 0) == (lo, hi)
        mid = (lo + hi) / 2
        assert league.points_for(mid) == pts
        assert league.points_for(lo) == pts  # lo is inclusive
    # Bands tile the scale with no gaps.
    for (_, hi, _), (lo, _, _) in zip(table, table[1:]):
        assert hi == lo


def test_documented_example():
    assert league.rating_interval(5) == (6.95, 7.15)


def test_bonus_subtraction():
    # 5 band points + one goal + two assists.
    pts = 5 + GOAL_BONUS + 2 * ASSIST_BONUS
    assert league.rating_interval(pts, 1, 2) == (6.95, 7.15)
    # Same total read without the bonuses lands elsewhere or nowhere.
    assert league.rating_interval(pts, 0, 0) != (6.95, 7.15)


def test_fractional_and_out_of_range_are_none():
    # The league pays nothing for an assist, so one changes nothing.
    assert league.rating_interval(7, 0, 1) == league.rating_interval(7)
    # The goal bonus depends on position: a forward's goal is worth 3, a
    # defender's 5, so the same total implies different bands.
    assert league.rating_interval(13, 1, position="FWD") == league.rating_interval(10)
    assert league.rating_interval(13, 1, position="DEF") == league.rating_interval(8)
    assert league.rating_interval(5.5) is None
    assert league.rating_interval(13) is None
    assert league.rating_interval(-5) is None
    assert league.rating_interval(None) is None


# --- resolve_names --------------------------------------------------------

def test_name_matching():
    frame = pl.DataFrame({
        "gw": [1, 1, 1, 1, 1, 1],
        "player": ["saka", "Erling Haaland", "haal", "Gabriel", "Gabriel de Jesus", "Nobody"],
        "rating": [7.0, 8.0, 8.0, 6.5, 6.5, 6.0],
        "points": [None] * 6,
    })
    rows, unmatched = league.resolve_names(frame, BOARD)
    assert [r["fpl_id"] for r in rows] == [1, 2, 2]
    assert rows[0]["web_name"] == "Saka"
    # "Gabriel" is two players; "Gabriel de Jesus" is not a substring of the
    # full name; "Nobody" is nobody.
    assert unmatched == ["Gabriel (matches 2 players)", "Gabriel de Jesus", "Nobody"]


def test_resolve_uses_default_gw_and_row_gw():
    frame = pl.DataFrame({"player": ["Saka"], "rating": [7.0], "points": [None]})
    rows, _ = league.resolve_names(frame, BOARD, gw=9)
    assert rows[0]["gw"] == 9
    rows, unmatched = league.resolve_names(frame, BOARD)
    assert rows == [] and unmatched == ["Saka (no gameweek)"]


# --- import_returns -------------------------------------------------------

def test_header_case_and_exact_rating(history):
    table = league.parse_table("GW,Player,Rating\n3,Saka,7.4\n")
    summary = league.import_returns(table, board=BOARD)
    assert summary["imported"] == 1 and summary["exact"] == 1
    scores = league._scores()
    assert scores["rating_lo"].to_list() == [7.4] == scores["rating_hi"].to_list()


def test_tsv_paste(history):
    table = league.parse_table(" Gw\tPLAYER\tPoints \n3\tSaka\t5\n")
    history.rows = [{"gw": 3, "fixture_id": 30, "fpl_id": 1, "goals_scored": 0,
                     "assists": 0, "minutes": 90}]
    summary = league.import_returns(table, board=BOARD)
    assert summary["converted"] == 1


def test_points_only_converts_with_history(history):
    history.rows = [{"gw": 2, "fixture_id": 20, "fpl_id": 2, "goals_scored": 2,
                     "assists": 0, "minutes": 90}]
    # Haaland is a forward: 2 goals x 3 on top of a 10-point band.
    table = pl.DataFrame({"gw": ["2"], "player": ["Haaland"], "points": ["16"]})
    summary = league.import_returns(table, board=BOARD)
    assert summary["converted"] == 1 and not summary["inconsistent"]
    row = league._scores().row(0, named=True)
    assert (row["rating_lo"], row["rating_hi"]) == league.rating_interval(10)
    assert row["points"] == 16 and row["rating"] is None
    obs = league.observed_ratings()
    assert obs["obs_mean"].item() == pytest.approx(sum(league.rating_interval(10)) / 2)


def test_double_gameweek_sums_fixtures(history):
    history.rows = [
        {"gw": 4, "fixture_id": 40, "fpl_id": 2, "goals_scored": 1, "assists": 0, "minutes": 90},
        {"gw": 4, "fixture_id": 41, "fpl_id": 2, "goals_scored": 1, "assists": 0, "minutes": 90},
    ]
    summary = league.import_returns(
        pl.DataFrame({"gw": [4], "player": ["Haaland"], "points": [5 + 2 * GOAL_BONUS]}), board=BOARD)
    assert summary["converted"] == 1


def test_snapshot_fallback(history):
    # No history rows; the live snapshots carry the stat line instead.
    snap = store.conform("player_snapshots", [
        {"captured_at": store.now(), "gw": 5, "fpl_id": 1, "fixture_id": 50,
         "web_name": "Saka", "goals_scored": 1, "assists": 0},
    ])
    store.write("player_snapshots", snap)
    summary = league.import_returns(
        pl.DataFrame({"gw": [5], "player": ["Saka"], "points": [4 + GOAL_BONUS]}), board=BOARD)
    assert summary["converted"] == 1


def test_inconsistent_and_missing_stats_are_stored_and_listed(history):
    history.rows = [{"gw": 6, "fixture_id": 60, "fpl_id": 1, "goals_scored": 0,
                     "assists": 1, "minutes": 90}]
    # 13 with no goal is more than any band pays: inconsistent.
    table = pl.DataFrame({"gw": [6, 6], "player": ["Saka", "Haaland"], "points": [13, 6]})
    summary = league.import_returns(table, board=BOARD)
    assert summary["imported"] == 2 and summary["converted"] == 0
    assert [r["player"] for r in summary["inconsistent"]] == ["Saka"]
    assert summary["inconsistent"][0]["band_points"] == pytest.approx(13 - ASSIST_BONUS)
    assert [r["player"] for r in summary["missing_stats"]] == ["Haaland"]
    scores = league._scores()
    assert scores["points"].sort().to_list() == [6, 13]
    assert scores["rating_lo"].null_count() == 2
    assert league.observed_ratings().is_empty()


def test_reimport_does_not_double_count(history):
    table = pl.DataFrame({"gw": [7], "player": ["Saka"], "rating": [6.0]})
    league.import_returns(table, board=BOARD)
    league.import_returns(table.with_columns(pl.lit(8.0).alias("rating")), board=BOARD)
    assert store.scan("league_scores").collect().height == 2  # append-only
    obs = league.observed_ratings()
    assert obs["obs_n"].item() == 1 and obs["obs_mean"].item() == 8.0
    assert league.calibration().height == 1


def test_duplicate_within_one_import_keeps_last(history):
    table = pl.DataFrame({"gw": [8, 8], "player": ["Saka", "saka"], "rating": [6.0, 7.0]})
    summary = league.import_returns(table, board=BOARD)
    assert summary["imported"] == 1
    assert league._scores()["rating"].to_list() == [7.0]


def test_rating_and_points_disagree(history):
    history.rows = [{"gw": 9, "fixture_id": 90, "fpl_id": 1, "goals_scored": 0,
                     "assists": 0, "minutes": 90}]
    table = pl.DataFrame({"gw": [9], "player": ["Saka"], "rating": [7.0], "points": [9]})
    summary = league.import_returns(table, board=BOARD)
    assert summary["exact"] == 1
    assert summary["disagree"][0]["expected_points"] == 5


def test_blank_rows_skipped_and_missing_columns_raise(history):
    table = pl.DataFrame({"gw": ["1", ""], "player": ["", "Saka"], "rating": ["7", "7"]})
    summary = league.import_returns(table, board=BOARD)
    assert summary["skipped"] == 2 and summary["imported"] == 0
    with pytest.raises(ValueError):
        league.import_returns(pl.DataFrame({"name": ["Saka"]}), board=BOARD)


def test_no_history_module_degrades(monkeypatch):
    monkeypatch.setitem(sys.modules, "flive.history", None)  # import raises
    summary = league.import_returns(
        pl.DataFrame({"gw": [1], "player": ["Saka"], "points": [5]}), board=BOARD)
    assert summary["imported"] == 1
    assert [r["player"] for r in summary["missing_stats"]] == ["Saka"]
