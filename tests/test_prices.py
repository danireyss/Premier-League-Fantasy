"""Mister market values as the app's price: the board join, null handling and
the squad budget in €M. Synthetic frames and a tmp store only."""

from __future__ import annotations

from datetime import datetime, timezone

import polars as pl
import pytest

from flive import queries, squad, store

WHEN = datetime(2026, 11, 28, 20, 0, tzinfo=timezone.utc)

BOARD = pl.DataFrame({
    "fpl_id": [411, 400, 999],
    "web_name": ["Haaland", "Rúben", "Nobody"],
    "now_cost": [157, 55, 40],
}).with_columns(pl.col("fpl_id").cast(pl.Int32), pl.col("now_cost").cast(pl.Int32))

VALUES = pl.DataFrame({
    "fpl_id": [411, 400],
    "value": [25_981_000, 10_522_000],
    "trend": [1, -1],
    "owner": ["Manager B", queries.MY_MANAGER],
    "clause": [225_000_000, 40_000_000],
    "captured_at": [WHEN, WHEN],
    "value_change": [981_000, None],
}).with_columns(pl.col("fpl_id").cast(pl.Int32), pl.col("trend").cast(pl.Int8))


def test_price_is_mister_value_in_millions_and_fpl_price_kept():
    out = queries.with_mister_values(BOARD, VALUES).sort("fpl_id")
    h = out.filter(pl.col("fpl_id") == 411).row(0, named=True)
    assert h["price"] == pytest.approx(25.981)
    assert h["fpl_price"] == pytest.approx(15.7)
    assert h["clause_m"] == pytest.approx(225.0)
    assert h["value_change_m"] == pytest.approx(0.981)
    assert h["value_trend"] == 1
    assert h["owner"] == "Manager B"
    assert h["values_captured_at"] == WHEN
    assert out.height == BOARD.height


def test_unlisted_player_has_null_price_not_zero():
    out = queries.with_mister_values(BOARD, VALUES)
    nobody = out.filter(pl.col("fpl_id") == 999).row(0, named=True)
    assert nobody["price"] is None and nobody["owner"] is None
    # Filters and sorts over a null price do not raise, and never treat it as 0.
    assert 999 not in out.filter(pl.col("price") <= 30)["fpl_id"].to_list()
    assert out.sort("price", nulls_last=True)["fpl_id"][-1] == 999


def test_no_captures_leaves_every_price_null():
    out = queries.with_mister_values(BOARD, pl.DataFrame())
    assert out["price"].null_count() == BOARD.height
    assert out["fpl_price"].to_list() == pytest.approx([15.7, 5.5, 4.0])
    assert {"owner", "clause_m", "value_change_m", "value_trend"} <= set(out.columns)


def test_board_reads_values_from_the_store(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    store.write("mister_values", store.conform("mister_values", [
        {"captured_at": WHEN, "fpl_id": 411, "mister_id": 1, "slug": "erling-haaland",
         "position": "FWD", "value": 25_000_000, "trend": 0, "owner": None, "clause": None},
    ]))
    out = queries.with_mister_values(BOARD)
    assert out.filter(pl.col("fpl_id") == 411)["price"].item() == pytest.approx(25.0)
    assert queries.mister_captures() == 1


def test_owner_labels():
    out = queries.with_mister_values(BOARD, VALUES).sort("fpl_id").select(queries.owner_expr())
    assert out["Owner"].to_list() == ["You", "Manager B", "—"]
    assert queries.owner_label(None, 1.0) == "Free"
    assert queries.owner_label(None, None) == "—"


def _p(fpl_id, pos, xp, price, team=None, owner=None, clause=None):
    return {"fpl_id": fpl_id, "web_name": f"p{fpl_id}", "team_id": team or fpl_id,
            "team_name": f"c{team or fpl_id}", "position": pos, "price": price,
            "owner": owner, "clause_m": clause, "xp": xp}


def test_budget_in_mister_millions():
    sq = pl.DataFrame([_p(1, "MID", 2.0, 10.522, owner=queries.MY_MANAGER)])
    pool = pl.DataFrame([
        _p(50, "MID", 5.0, 15.522),                  # 10.522 + 5.0 money: exactly affordable
        _p(51, "MID", 6.0, 15.523),                  # €1,000 too dear
        _p(52, "MID", 9.0, None),                    # not on Mister: never suggested
        _p(53, "MID", 4.0, 3.0, owner="Manager C", clause=12.0),   # owned: costs his clause
        _p(54, "MID", 4.0, 3.0, owner="Manager C", clause=20.0),   # clause too dear
        _p(55, "MID", 4.0, 3.0, owner="Manager C"),                # owned, no clause: skipped
    ])
    out = squad.suggest(sq, pool, budget_in_bank=5.0)
    assert set(out["in_id"].to_list()) == {50, 53}
    row = out.filter(pl.col("in_id") == 50).row(0, named=True)
    assert row["bank_after"] == pytest.approx(0.0) and row["in_cost"] == pytest.approx(15.522)
    owned = out.filter(pl.col("in_id") == 53).row(0, named=True)
    assert owned["in_owner"] == "Manager C"
    assert owned["in_cost"] == pytest.approx(12.0)
    assert owned["bank_after"] == pytest.approx(5.0 + 10.522 - 12.0)


def test_unpriced_squad_player_is_not_sold():
    sq = pl.DataFrame([_p(1, "MID", 1.0, None)])
    pool = pl.DataFrame([_p(50, "MID", 5.0, 0.2)])
    out = squad.suggest(sq, pool, budget_in_bank=100.0)
    assert out.is_empty()
    assert "in_owner" in out.columns
