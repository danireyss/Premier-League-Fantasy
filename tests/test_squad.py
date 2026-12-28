"""squad.py on synthetic frames. No network, no real data."""

from __future__ import annotations

import polars as pl
import pytest

from flive import squad, store


def player(fpl_id, position, xp, price=5.0, team_id=None, name=None):
    team_id = fpl_id if team_id is None else team_id
    return {
        "fpl_id": fpl_id,
        "web_name": name or f"p{fpl_id}",
        "team_id": team_id,
        "team_name": f"club{team_id}",
        "position": position,
        "price": price,
        "fixtures": 1,
        "xmins": 80.0,
        "rating_mu": 6.8,
        "p_excellent": 0.1,
        "p_negative": 0.05,
        "xp": xp,
    }


def frame(rows):
    return pl.DataFrame(rows)


def standard_squad(def_xp=(5, 5, 5, 5, 5), mid_xp=(4, 4, 4, 4, 4), fwd_xp=(3, 3, 3)):
    rows = [player(1, "GKP", 4.0), player(2, "GKP", 2.0)]
    i = 10
    for pos, xps in (("DEF", def_xp), ("MID", mid_xp), ("FWD", fwd_xp)):
        for x in xps:
            rows.append(player(i, pos, float(x)))
            i += 1
    return frame(rows)


def counts(df):
    return dict(df.group_by("position").len().iter_rows())


# --- best_xi -------------------------------------------------------------------

def assert_legal(xi):
    c = counts(xi["starters"])
    assert xi["starters"].height == 11
    assert c.get("GKP", 0) == 1
    assert 3 <= c.get("DEF", 0) <= 5
    assert 2 <= c.get("MID", 0) <= 5
    assert 1 <= c.get("FWD", 0) <= 3
    assert xi["formation"] == f"{c.get('DEF', 0)}-{c.get('MID', 0)}-{c.get('FWD', 0)}"
    assert xi["bench"].height == 4


@pytest.mark.parametrize(
    "def_xp,mid_xp,fwd_xp,formation",
    [
        ((9, 9, 9, 9, 9), (1, 1, 1, 1, 1), (1, 1, 1), "5-2-3"),   # defenders max out
        ((1, 1, 1, 1, 1), (9, 9, 9, 9, 9), (1, 1, 1), "3-5-2"),   # mids max out
        ((1, 1, 1, 1, 1), (1, 1, 1, 1, 1), (9, 9, 9), "3-4-3"),   # forwards max out
        ((6, 6, 6, 6, 0), (5, 5, 5, 5, 0), (7, 7, 0), "4-4-2"),
    ],
)
def test_best_xi_formation(def_xp, mid_xp, fwd_xp, formation):
    xi = squad.best_xi(standard_squad(def_xp, mid_xp, fwd_xp))
    assert_legal(xi)
    assert xi["formation"] == formation


def test_best_xi_beats_greedy_top_eleven():
    # The eleven highest xp would be 5 FWD-less mids + 5 defs + GK; a forward
    # is required, so the weakest outfielder must make way for one.
    xi = squad.best_xi(standard_squad((8, 8, 8, 8, 8), (7, 7, 7, 7, 7), (0.5, 0.2, 0.1)))
    assert_legal(xi)
    assert counts(xi["starters"])["FWD"] == 1
    assert 0.5 in xi["starters"]["xp"].to_list()


def test_best_xi_is_optimal_by_brute_force():
    from itertools import combinations

    proj = standard_squad((6.1, 3.2, 5.5, 2.0, 4.4), (7.0, 1.1, 4.9, 3.3, 2.2), (5.0, 4.0, 0.3))
    xi = squad.best_xi(proj)
    rows = proj.to_dicts()
    best = 0.0
    for combo in combinations(rows, 11):
        c = {p: sum(r["position"] == p for r in combo) for p in squad.POSITIONS}
        if c["GKP"] == 1 and 3 <= c["DEF"] <= 5 and 2 <= c["MID"] <= 5 and 1 <= c["FWD"] <= 3:
            # Captain bonus included: every helper player is priced €5M, so x2.
            best = max(best, sum(r["xp"] for r in combo) + max(r["xp"] for r in combo))
    assert xi["xp"] == pytest.approx(best)


def test_bench_keeper_first_then_by_xp():
    xi = squad.best_xi(standard_squad((9, 9, 9, 9, 1), (8, 8, 8, 8, 2), (7, 7, 3)))
    bench = xi["bench"]
    assert bench["position"][0] == "GKP"
    outfield = bench["xp"].to_list()[1:]
    assert outfield == sorted(outfield, reverse=True)


def test_captain_and_vice_are_top_starters():
    proj = standard_squad((5, 5, 5, 5, 5), (4, 12, 4, 4, 4), (10, 3, 3))
    xi = squad.best_xi(proj)
    top = proj.sort("xp", descending=True)["fpl_id"].to_list()
    assert xi["captain"] == top[0]
    assert xi["vice_captain"] == top[1]


def test_captain_ignores_high_xp_bench_keeper():
    # The backup keeper outscores everyone but cannot start alongside the
    # first-choice keeper... unless he is the better keeper, in which case he
    # starts. Either way the captain must be a starter.
    proj = standard_squad().with_columns(
        pl.when(pl.col("fpl_id") == 2).then(20.0).otherwise(pl.col("xp")).alias("xp")
    )
    xi = squad.best_xi(proj)
    assert xi["captain"] in xi["starters"]["fpl_id"].to_list()
    assert xi["captain"] == 2
    assert 1 in xi["bench"]["fpl_id"].to_list()


def test_explicit_captain_multiplier_applies_to_everyone():
    proj = standard_squad()
    flat = squad.best_xi(proj, captain_multiplier=1.0)
    assert flat["xp"] == pytest.approx(flat["starters"]["xp"].sum())
    doubled = squad.best_xi(proj, captain_multiplier=2.0)
    cap_xp = proj.filter(pl.col("fpl_id") == doubled["captain"])["xp"].item()
    assert doubled["xp"] == pytest.approx(flat["xp"] + cap_xp)
    assert doubled["formation"] == flat["formation"]
    assert doubled["captain_multiplier"] == 2.0
    tripled = squad.best_xi(proj.with_columns(pl.lit(50.0).alias("price")), captain_multiplier=3.0)
    assert tripled["captain_bonus"] == pytest.approx(2 * cap_xp)


# --- captain rule (Mister: value < €5M x3, < €10M x2, else x1.5) ----------------

@pytest.mark.parametrize(
    "value,mult",
    [(0.4, 3.0), (4.99, 3.0), (5.0, 2.0), (7.5, 2.0), (9.99, 2.0), (10.0, 1.5),
     (25.0, 1.5), (None, 1.5), (float("nan"), 1.5)],
)
def test_captain_multiplier_tiers(value, mult):
    assert squad.captain_multiplier(value) == mult


def test_captain_multiplier_expr_matches_scalar():
    values = [0.4, 4.99, 5.0, 9.99, 10.0, 30.0, None]
    df = pl.DataFrame({"price": values}, schema={"price": pl.Float64})
    got = df.select(squad.captain_multiplier_expr("price").alias("m"))["m"].to_list()
    assert got == [squad.captain_multiplier(v) for v in values]


def test_captain_notes():
    assert squad.captain_notes(4.9, 1)          # rising toward €5M: x3 -> x2
    assert squad.captain_notes(10.1, -1)        # falling toward €10M: x1.5 -> x2
    assert not squad.captain_notes(4.9, -1)     # moving away
    assert not squad.captain_notes(4.5, 1)      # too far
    assert not squad.captain_notes(10.1, 0)
    assert "assumed" in squad.captain_notes(None)[0]


def priced_squad(cheap_xp=5.0, star_xp=5.6):
    """Standard squad, everyone €12M (x1.5), with a €12M star midfielder and
    a €4M (x3) defender."""
    rows = standard_squad().with_columns(pl.lit(12.0).alias("price")).to_dicts()
    for r in rows:
        if r["fpl_id"] == 10:
            r["xp"], r["price"] = cheap_xp, 4.0
        if r["fpl_id"] == 15:
            r["xp"], r["price"] = star_xp, 12.0
    return frame(rows)


def test_best_xi_captains_cheap_x3_over_higher_xp_x15():
    xi = squad.best_xi(priced_squad())
    # Cheap: (3 - 1) * 5.0 = 10 extra; star: (1.5 - 1) * 5.6 = 2.8.
    assert xi["captain"] == 10
    assert xi["captain_multiplier"] == 3.0
    assert xi["captain_bonus"] == pytest.approx(10.0)
    assert xi["vice_captain"] == 15
    assert xi["xp"] == pytest.approx(xi["starters"]["xp"].sum() + 10.0)
    st = xi["starters"]
    assert {"multiplier", "captain_extra"} <= set(st.columns)
    assert st.filter(pl.col("fpl_id") == 15)["captain_extra"].item() == pytest.approx(2.8)


def test_best_xi_captaincy_can_earn_a_start():
    # A €3M forward on 2 xp would sit behind three 3-xp forwards, but as the
    # x3 captain he is worth 6 — more than any other captaincy adds.
    rows = standard_squad().with_columns(pl.lit(12.0).alias("price")).to_dicts()
    rows.append(player(99, "FWD", 2.0, price=3.0))
    rows = [r for r in rows if r["fpl_id"] != 14]   # keep 15 players
    xi = squad.best_xi(frame(rows))
    assert xi["captain"] == 99
    assert 99 in xi["starters"]["fpl_id"].to_list()
    assert xi["xp"] == pytest.approx(xi["starters"]["xp"].sum() + 4.0)


def test_best_xi_null_value_assumed_lowest_and_flagged():
    proj = standard_squad().with_columns(pl.lit(None, pl.Float64).alias("price"))
    xi = squad.best_xi(proj)
    assert xi["captain_multiplier"] == 1.5
    assert xi["captain_notes"] and "assumed" in xi["captain_notes"][0]


def test_best_xi_near_threshold_flag():
    proj = priced_squad().with_columns(
        pl.when(pl.col("fpl_id") == 10).then(4.9).otherwise(pl.col("price")).alias("price"),
        pl.when(pl.col("fpl_id") == 10).then(1).otherwise(0).cast(pl.Int8).alias("value_trend"),
    )
    xi = squad.best_xi(proj)
    assert xi["captain"] == 10
    assert any("may drop" in n for n in xi["captain_notes"])


def test_best_xi_rejects_impossible_squad():
    rows = [player(i, "DEF", 5.0) for i in range(15)]
    with pytest.raises(ValueError):
        squad.best_xi(frame(rows))


# --- transfers -----------------------------------------------------------------

def small_squad():
    # Two clubs already at the limit of 3 (club 100 and club 200).
    return frame([
        player(1, "MID", 2.0, price=6.0, team_id=100),
        player(2, "MID", 3.0, price=5.0, team_id=100),
        player(3, "DEF", 3.0, price=4.5, team_id=100),
        player(4, "FWD", 1.0, price=7.0, team_id=200),
        player(5, "FWD", 4.0, price=8.0, team_id=200),
        player(6, "DEF", 2.5, price=4.0, team_id=200),
    ])


def test_transfers_respect_budget():
    sq = small_squad()
    pool = frame([
        player(50, "MID", 9.0, price=7.5, team_id=300),  # affordable for p1 with 1.5 bank
        player(51, "MID", 9.5, price=7.6, team_id=300),  # 0.1 too dear for p1
    ])
    out = squad.suggest(sq, pool, budget_in_bank=1.5)
    pairs = set(zip(out["out_id"].to_list(), out["in_id"].to_list()))
    assert (1, 50) in pairs
    assert (1, 51) not in pairs
    # Exactly the money available is affordable, despite float prices.
    exact = out.filter((pl.col("out_id") == 1) & (pl.col("in_id") == 50))
    assert exact["bank_after"].item() == pytest.approx(0.0)
    assert (out["bank_after"] >= -1e-6).all()
    # Same position only.
    assert set(out["position"].to_list()) == {"MID"}


def test_transfers_respect_club_limit():
    sq = small_squad()
    pool = frame([
        player(60, "MID", 9.0, price=4.0, team_id=200),  # club 200 already has 3
        player(61, "DEF", 9.0, price=4.0, team_id=200),
    ])
    out = squad.suggest(sq, pool, budget_in_bank=10.0)
    pairs = set(zip(out["out_id"].to_list(), out["in_id"].to_list()))
    # Only swapping out a club-200 player at the same position frees the slot.
    assert pairs == {(6, 61)}
    # A looser limit opens the others.
    loose = squad.suggest(sq, pool, budget_in_bank=10.0, max_per_club=4)
    assert {(1, 60), (2, 60), (3, 61), (6, 61)} <= set(
        zip(loose["out_id"].to_list(), loose["in_id"].to_list())
    )


def test_transfers_ranked_by_gain_positive_only_and_capped():
    sq = small_squad()
    pool = frame([player(70 + i, "MID", 2.0 + i, price=5.0, team_id=400 + i) for i in range(6)])
    out = squad.suggest(sq, pool, budget_in_bank=5.0, n=4)
    assert out.height == 4
    gains = out["xp_gain"].to_list()
    assert gains == sorted(gains, reverse=True)
    assert all(g > 0 for g in gains)
    full = squad.suggest(sq, pool, budget_in_bank=5.0, n=100)
    assert (full["xp_gain"] > 0).all()


def test_transfers_exclude_players_already_owned():
    sq = small_squad()
    out = squad.suggest(sq, sq, budget_in_bank=50.0, max_per_club=10)
    assert out.is_empty()


# --- aggregate -----------------------------------------------------------------

def test_aggregate_sums_xp_and_combines_probabilities():
    rows = [
        {**player(1, "MID", 3.0), "p_excellent": 0.2, "p_negative": 0.1, "rating_mu": 7.0},
        {**player(1, "MID", 4.0), "p_excellent": 0.5, "p_negative": 0.1, "rating_mu": 6.0},
    ]
    agg = squad.aggregate(frame(rows).drop("fixtures"))
    r = agg.row(0, named=True)
    assert r["xp"] == pytest.approx(7.0)
    assert r["fixtures"] == 2
    assert r["rating_mu"] == pytest.approx(6.5)
    assert r["p_excellent"] == pytest.approx(1 - 0.8 * 0.5)
    assert r["p_negative"] == pytest.approx(1 - 0.9 * 0.9)


# --- persistence ---------------------------------------------------------------

def test_save_and_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    assert squad.load_squad() == []
    squad.save_squad([5, 3, 9, 3])
    assert squad.load_squad() == [5, 3, 9]
    squad.save_squad([1, 2])
    assert squad.load_squad() == [1, 2]
    assert squad.squad_path().is_relative_to(tmp_path)


def test_save_rejects_oversized_squad(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError):
        squad.save_squad(list(range(16)))


# --- no per-position quota ------------------------------------------------------

def test_lopsided_squad_is_valid_and_fields_an_eleven():
    """Any mix of positions is allowed: 1 keeper, 3 defenders, 8 midfielders
    and 3 forwards is a valid fifteen, and the eleven still obeys formation."""
    rows = [player(1, "GKP", 4.0)]
    rows += [player(10 + i, "DEF", 3.0) for i in range(3)]
    rows += [player(20 + i, "MID", 6.0 + i) for i in range(8)]
    rows += [player(40 + i, "FWD", 2.0) for i in range(3)]
    proj = frame(rows)
    assert squad.squad_problems(proj) == []
    xi = squad.best_xi(proj)
    c = counts(xi["starters"])
    assert c["GKP"] == 1 and c["DEF"] == 3 and c["MID"] == 5 and c["FWD"] == 2
    assert xi["formation"] == "3-5-2"


# --- user's own lineup -----------------------------------------------------------

def test_fixed_xi_matches_best_xi_when_given_its_eleven():
    sq = standard_squad(def_xp=(6, 5, 4, 3, 2), mid_xp=(5, 4, 3, 2, 1), fwd_xp=(4, 3, 2))
    best = squad.best_xi(sq)
    mine = squad.fixed_xi(sq, best["starters"]["fpl_id"].to_list(), best["captain"])
    assert mine["xp"] == pytest.approx(best["xp"])
    assert mine["formation"] == best["formation"]
    assert mine["captain"] == best["captain"]


def test_fixed_xi_scores_own_eleven_and_captain():
    sq = standard_squad()  # GK 1,2; DEF 10-14 (5); MID 15-19 (4); FWD 20-22 (3); all price 5 -> x2
    starters = [2, 10, 11, 12, 13, 15, 16, 17, 20, 21, 22]  # backup keeper, 4-3-3
    xi = squad.fixed_xi(sq, starters, captain=20)
    assert xi["formation"] == "4-3-3"
    assert xi["captain"] == 20 and xi["captain_multiplier"] == 2.0
    assert xi["xp"] == pytest.approx(2 + 4 * 5 + 3 * 4 + 3 * 3 + 3)
    assert xi["bench"]["fpl_id"][0] == 1          # unused keeper first
    auto = squad.fixed_xi(sq, starters)           # no captain: most extra points
    assert auto["captain"] in (10, 11, 12, 13)


def test_lineup_problems():
    sq = standard_squad()
    assert squad.lineup_problems(sq, [1, 10, 11, 12, 13, 15, 16, 17, 20, 21, 22], "4-3-3") == []
    probs = squad.lineup_problems(sq, [1, 2, 10, 11, 15, 16, 17, 18, 20, 21, 22], "4-3-3")
    assert any(p.startswith("GKP") for p in probs) and any(p.startswith("DEF") for p in probs)
    with pytest.raises(ValueError):
        squad.fixed_xi(sq, [1, 10, 11])
    assert "4-4-2" in squad.formations() and "2-5-3" not in squad.formations()


def test_save_and_load_lineup(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    assert squad.load_lineup() == {"starters": [], "captain": None}
    squad.save_lineup([3, 1, 3, 2], 1)
    assert squad.load_lineup() == {"starters": [3, 1, 2], "captain": 1}
    squad.clear_lineup()
    assert squad.load_lineup()["starters"] == []
