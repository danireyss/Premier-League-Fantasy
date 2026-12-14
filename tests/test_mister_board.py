"""The Players page's Mister board: totals, rates, percentiles and side scores.

Nothing here touches the store: `player_board` is patched and the match lines
are handed in directly.
"""

from __future__ import annotations

import os
import tempfile

os.environ.setdefault("FLIVE_DATA_DIR", tempfile.mkdtemp(prefix="flive-test-"))

import polars as pl
import pytest

from flive import queries

SS = sorted({c for c, _, _ in queries.MISTER_STATS.values() if c.startswith("ss_")}
            | {"ss_minutesPlayed", "ss_totalPass", "ss_totalContest", "ss_duelLost",
               "ss_aerialLost", "ss_totalLongBalls", "ss_totalCross",
               "ss_errorLeadToAShot", "ss_errorLeadToAGoal"})


def _ident(n: int, position: str = "MID") -> pl.DataFrame:
    return pl.DataFrame({
        "fpl_id": pl.Series(range(1, n + 1), dtype=pl.Int32),
        "web_name": [f"P{i}" for i in range(1, n + 1)],
        "full_name": [f"Player {i}" for i in range(1, n + 1)],
        "team_id": [1] * n,
        "team_name": ["Club"] * n,
        "position": [position] * n,
        "status": ["a"] * n,
        "price": [5.0] * n,
        "owner": [None] * n,
        # FPL stats that must never leak into the Mister board.
        "total_points": [99] * n,
        "ict_index": [50.0] * n,
    })


def _line(fpl_id: int, gw: int, position: str = "MID", **stats) -> dict:
    row = {"gw": gw, "fpl_id": fpl_id, "position": position,
           "rating": stats.pop("rating", 7.0), "points": stats.pop("points", 6)}
    row.update({c: 0.0 for c in SS})
    row["ss_minutesPlayed"] = 90.0
    row.update({f"ss_{k}": float(v) for k, v in stats.items()})
    return row


@pytest.fixture
def board(monkeypatch):
    def build(ident: pl.DataFrame, lines: list[dict]) -> pl.DataFrame:
        monkeypatch.setattr(queries, "player_board", lambda: ident)
        return queries.mister_board(pl.DataFrame(lines))
    return build


def test_totals_rates_and_no_fpl_columns(board):
    b = board(_ident(2), [
        _line(1, 1, rating=7.0, points=8, goals=1, accuratePass=40, totalPass=50,
              duelWon=3, duelLost=1, wonContest=0, totalContest=0),
        _line(1, 2, rating=6.0, points=2, accuratePass=20, totalPass=30),
        _line(1, 3, rating=None, points=0, minutesPlayed=0),  # unused sub
    ])
    p1 = b.filter(pl.col("fpl_id") == 1).row(0, named=True)
    assert p1["matches"] == 2
    assert p1["minutes"] == 180
    assert p1["rating"] == pytest.approx(6.5)
    assert p1["points"] == 10
    assert p1["ppg"] == pytest.approx(5.0)
    assert p1["pass_pct"] == pytest.approx(75.0)
    assert p1["duel_pct"] == pytest.approx(75.0)
    assert p1["dribble_pct"] is None  # 0/0 is undefined, not 0%
    assert "total_points" not in b.columns and "ict_index" not in b.columns


def test_unplayed_player_is_listed_but_never_ranked(board):
    b = board(_ident(3), [_line(1, 1), _line(2, 1)])
    p3 = b.filter(pl.col("fpl_id") == 3).row(0, named=True)
    assert p3["matches"] == 0 and p3["minutes"] == 0
    assert p3["rating"] is None
    ranked = queries.mister_compare_board(1, False, b)
    assert ranked.filter(pl.col("fpl_id") == 3)["p_rating"].item() is None


def test_mister_position_wins_over_fpl(board):
    b = board(_ident(1, position="FWD"), [_line(1, 1, position="MID")])
    assert b["position"].item() == "MID"


def test_lower_is_better_stats_are_inverted(board):
    b = board(_ident(2), [
        _line(1, 1, possessionLostCtrl=2, errorLeadToAShot=0),
        _line(2, 1, possessionLostCtrl=20, errorLeadToAShot=2),
    ])
    r = queries.mister_compare_board(90, False, b).sort("fpl_id")
    assert r["p_ss_possessionLostCtrl"].to_list() == [100.0, 50.0]
    assert r["p_errors"].to_list() == [100.0, 50.0]


def test_per_90_scales_counts_not_rates(board):
    b = board(_ident(1), [
        _line(1, 1, keyPass=2, accuratePass=9, totalPass=10, minutesPlayed=45),
        _line(1, 2, keyPass=1, minutesPlayed=45),
    ])
    r = queries.mister_compare_board(1, True, b).row(0, named=True)
    assert r["v_ss_keyPass"] == pytest.approx(3.0)
    assert r["v_pass_pct"] == pytest.approx(90.0)
    assert r["v_rating"] == pytest.approx(7.0)


def test_side_scores_cover_three_sides(board):
    lines = [_line(i, 1, rating=6 + i / 10, keyPass=i, totalTackle=5 - i,
                   totalContest=2, wonContest=1, totalPass=10, accuratePass=8,
                   duelWon=1, duelLost=1)
             for i in range(1, 5)]
    b = board(_ident(4), lines)
    for pos in ("MID", "DEF"):
        assert len(queries.mister_profile_sides(pos)) == 3
    s = queries.mister_position_scores("MID", 90, False, b)
    assert s.height == 4
    assert set(queries.mister_profile_sides("MID")) <= set(s.columns)
    assert s["score"].is_not_null().all()


def test_profiles_only_use_registered_stats():
    for profile in queries.MISTER_PROFILES.values():
        assert set(profile) <= set(queries.MISTER_STATS)
    assert queries.mister_profile_sides("MID") == ["Impact", "Creativity", "Ball-winning"]
    assert queries.mister_profile_sides("DEF") == ["Defending", "Creativity", "Impact"]
