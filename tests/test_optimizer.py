"""optimizer.py on synthetic frames. No network, never ./data."""

from __future__ import annotations

import random

import polars as pl
import pytest

from flive import optimizer, squad, store


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    # squad_projection falls back to the board for blanks, and aggregate reads
    # Mister positions; point both at an empty store and keep FPL positions.
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    monkeypatch.setattr(squad, "_mister_positions", lambda f: f)


def row(fid, pos, xp, price=12.0, owner=None, clause=None, xmins=80.0, team=None):
    return {"fpl_id": fid, "web_name": f"p{fid}", "team_id": team or fid, "team_name": f"c{team or fid}",
            "position": pos, "price": price, "owner": owner, "clause_m": clause,
            "xmins": xmins, "p_start": 0.9, "rating_mu": 6.8, "p_excellent": 0.1,
            "p_negative": 0.05, "xp": xp}


ME = "me"


def mine():
    # A legal squad: 2 GK, 5 DEF, 5 MID, 2 FWD, all modest; €12M so captain ×1.5.
    rows = [row(1, "GKP", 4.0, owner=ME), row(2, "GKP", 1.0, owner=ME)]
    fid = 10
    for pos, n in (("DEF", 5), ("MID", 5), ("FWD", 2)):
        for k in range(n):
            rows.append(row(fid, pos, 3.0 + 0.1 * k, owner=ME))
            fid += 1
    return rows


def proj(rows):
    return pl.DataFrame(rows)


def ids_of(rows):
    return [r["fpl_id"] for r in rows if r["owner"] == ME]


def test_fast_value_matches_best_xi():
    rnd = random.Random(0)
    pos = ["GKP", "DEF", "MID", "FWD"]
    for _ in range(60):
        rows = [row(i, rnd.choice(pos) if i > 2 else "GKP", rnd.uniform(-2, 10),
                    price=rnd.choice([3.0, 7.0, 12.0, None])) for i in range(1, rnd.randint(11, 18))]
        f = pl.DataFrame(rows)
        try:
            want = squad.best_xi(f)["xp"]
        except ValueError:
            want = float("-inf")
        got = optimizer._xi_value(list(optimizer._tuples(f).values()))
        assert got == pytest.approx(want, abs=1e-9)


def test_budget_respected_with_reserve_and_own_excluded():
    rows = mine() + [
        row(100, "FWD", 9.0, owner="rival", clause=30.0),
        row(101, "MID", 8.0, owner="rival", clause=25.0),
        row(102, "DEF", 7.0, owner="rival", clause=20.0),
    ]
    out = optimizer.optimize(ids_of(rows), [1], 50.0, proj=proj(rows), reserve_m=10.0, min_xmins=0)
    assert out["plan"]["cost"].sum() <= 40.0 + 1e-9
    assert not set(out["singles"]["fpl_id"].to_list()) & set(ids_of(rows))
    assert set(out["plan_ids"]) <= {100, 101, 102}
    # 30 + 25 > 40, so at most one of the two dearest
    assert not {100, 101} <= set(out["plan_ids"])
    for c in out["alternatives"]["cost"].to_list():
        assert c <= 40.0 + 1e-9


def test_plan_gain_equals_best_xi_difference():
    rows = mine() + [
        row(100, "FWD", 9.0, owner="rival", clause=10.0),
        row(101, "MID", 8.0, owner="rival", clause=10.0),
        row(102, "DEF", 7.0, owner="rival", clause=10.0, price=3.0),
    ]
    p = proj(rows)
    out = optimizer.optimize(ids_of(rows), [1], 100.0, proj=p, min_xmins=0)
    base = squad.best_xi(p.filter(pl.col("owner") == ME))["xp"]
    final = squad.best_xi(p.filter((pl.col("owner") == ME) | pl.col("fpl_id").is_in(out["plan_ids"])))["xp"]
    assert out["base_xp"] == pytest.approx(base)
    assert out["final_xp"] == pytest.approx(final)
    assert out["plan"]["cum_gain"][-1] == pytest.approx(final - base)
    assert out["plan"]["gain"].sum() == pytest.approx(final - base)


def test_combos_scored_jointly_not_summed():
    # Two goalkeepers far better than ours: each alone is +5, but only one keeper
    # starts, so the pair is still +5, not +10.
    rows = mine() + [
        row(100, "GKP", 9.0, owner="rival", clause=5.0),
        row(101, "GKP", 9.0, owner="rival", clause=5.0),
    ]
    out = optimizer.optimize(ids_of(rows), [1], 100.0, proj=proj(rows), min_xmins=0, min_gain=0.0)
    alts = out["alternatives"]
    single = alts.filter(pl.col("n_buys") == 1)["gain"].max()
    pair = alts.filter(pl.col("combo").str.contains(r"\+"))
    singles = out["singles"].filter(pl.col("fpl_id").is_in([100, 101]))["gain"].to_list()
    assert singles[0] > 0 and singles[1] > 0
    if pair.height:
        assert pair["gain"][0] == pytest.approx(single)
    # the greedy plan buys only one keeper: the second adds nothing
    assert len([i for i in out["plan_ids"] if i in (100, 101)]) == 1


def test_min_gain_stops_greedy():
    rows = mine() + [
        row(100, "FWD", 9.0, owner="rival", clause=5.0),     # big gain
        row(101, "MID", 3.25, owner="rival", clause=5.0),    # +0.15 over the weakest starter (3.1)
    ]
    out = optimizer.optimize(ids_of(rows), [1], 100.0, proj=proj(rows), min_xmins=0, min_gain=0.5)
    assert out["plan_ids"] == [100]
    out = optimizer.optimize(ids_of(rows), [1], 100.0, proj=proj(rows), min_xmins=0, min_gain=0.0)
    assert out["plan_ids"] == [100, 101]


def test_free_players_only_via_extra_and_priced_at_value():
    rows = mine() + [
        row(200, "FWD", 9.0, price=6.5, owner=None, clause=None),
        row(201, "FWD", 9.5, price=7.0, owner=None, clause=None),
    ]
    out = optimizer.optimize(ids_of(rows), [1], 100.0, proj=proj(rows), min_xmins=0)
    assert out["singles"].is_empty()
    out = optimizer.optimize(ids_of(rows), [1], 100.0, proj=proj(rows), min_xmins=0,
                             extra_candidates=[200])
    s = out["singles"]
    assert s["fpl_id"].to_list() == [200]
    assert s["cost"][0] == pytest.approx(6.5) and s["how"][0] == "market"


def test_min_xmins_and_missing_clause_excluded():
    rows = mine() + [
        row(100, "FWD", 9.0, owner="rival", clause=5.0, xmins=20.0),
        row(101, "FWD", 9.0, owner="rival", clause=None),
    ]
    out = optimizer.optimize(ids_of(rows), [1], 100.0, proj=proj(rows))
    assert out["singles"].is_empty() and out["plan"].is_empty()


def test_bench_after_lists_displaced_squad_players():
    rows = mine() + [row(100, "GKP", 9.0, owner="rival", clause=5.0)]
    out = optimizer.optimize(ids_of(rows), [1], 100.0, proj=proj(rows), min_xmins=0)
    assert 1 in out["bench_after"]["fpl_id"].to_list()   # our starting keeper drops out
