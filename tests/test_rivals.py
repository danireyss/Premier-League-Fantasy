from __future__ import annotations

import pytest

from flive import rivals

A, B = "1", "2"


@pytest.fixture(autouse=True)
def _no_initial_squads(monkeypatch):
    # Synthetic managers have no initial squad, so no cut initial-squad sales.
    monkeypatch.setattr(rivals, "INITIAL_SQUAD", 0)
    # Never read real ./data: no known rival balances unless a test passes them.
    monkeypatch.setattr(rivals, "load_known", lambda: {})


def _feed(gw_end_ranks=None, payments=()):
    cards = [{"category": "gameweek_end", "created": "2026-08-25 12:00:00", "data": {"gameweek": 1, "ranking": {"ranking": {"positions": [
        {"idUc": int(uid), "rank": r, "points": 0} for uid, r in (gw_end_ranks or {A: 1, B: 2}).items()]}}}}]
    if payments:
        cards.append({"category": "payment", "created": "2026-08-26 12:00:00", "data": {"reason": "Bonus", "payments": [
            {"name": n, "amount": a} for n, a in payments]}})
    return cards


def _scan(owners, team_now_a=(), points=(50, 40)):
    return {
        "owners": owners,
        "users": {
            A: {"name": "Ann", "gws": {"100": {"points": points[0]}}, "team_now": list(team_now_a),
                "value": {"value": 10e6}, "season": {"points": points[0]}},
            B: {"name": "Bob", "gws": {"100": {"points": points[1]}}, "team_now": [],
                "value": {"value": 5e6}, "season": {"points": points[1]}},
        },
    }


def _t(tid, date, typ, fr, to, price):
    names = {"0": "Mister", A: "Ann", B: "Bob"}
    return {"id": tid, "date": date, "type": typ, "id_uc_from": int(fr), "id_uc_to": int(to),
            "from": names[fr], "to": names[to], "price": price}


def test_cash_is_start_plus_income_plus_trades():
    owners = [
        {"id": 7, "slug": "p", "owners": [
            _t(1, "1 Aug 2026", "normal", "0", A, 10e6),       # Ann buys from market
            _t(2, "2 Aug 2026", "clause", A, B, 15e6),         # Bob pays Ann's 1.5x clause
        ]},
    ]
    b = rivals.balances(_scan(owners), _feed(payments=[("Ann", 2e6)]), "Ann", None)
    ann = b.filter(b["manager"] == "Ann").row(0, named=True)
    bob = b.filter(b["manager"] == "Bob").row(0, named=True)
    # GW1, phase 1: 150k/pt + 0.3M x rank (Mister pays linear from GW1).
    assert ann["earned"] == pytest.approx(50 * 0.15 + 0.3)
    assert ann["cash_high"] == pytest.approx(40 + 7.8 + 2 - 10 + 15)
    assert bob["cash_high"] == pytest.approx(40 + 40 * 0.15 + 0.6 - 15)
    assert ann["raises_seen"] == 0


def test_duplicate_history_rows_count_once():
    t = _t(1, "1 Aug 2026", "normal", "0", A, 10e6)
    owners = [{"id": 7, "slug": "p", "owners": [t]}, {"id": 7, "slug": "p", "owners": [t]}]
    b = rivals.balances(_scan(owners), _feed(), "Ann", None)
    assert b.filter(b["manager"] == "Ann")["buys"][0] == pytest.approx(10)


def test_clause_sale_above_default_reveals_a_raise():
    owners = [{"id": 7, "slug": "p", "owners": [
        _t(1, "1 Aug 2026", "normal", "0", A, 10e6),
        _t(2, "9 Aug 2026", "clause", A, B, 40e6),             # sold at 4x: maxed
    ]}]
    b = rivals.balances(_scan(owners), _feed(), "Ann", None)
    # Raising 1.5x -> 4x costs the purchase price.
    assert b.filter(b["manager"] == "Ann")["raises_seen"][0] == pytest.approx(10)


def test_held_multiplier_counts_and_calibration_uses_the_users_balance():
    held = [{"id": 9, "clause": {"floor": 20e6, "multiplier": 3.0}}]   # 3 ticks x 20M/5 = 12M
    owners = [{"id": 9, "slug": "q", "owners": [_t(1, "1 Aug 2026", "normal", "0", A, 20e6)]}]
    scan = _scan(owners, team_now_a=held)
    raw = rivals.balances(scan, _feed(), "Ann", None)
    ann = raw.filter(raw["manager"] == "Ann").row(0, named=True)
    assert ann["raises_seen"] == pytest.approx(12)
    assert ann["cash_est"] == pytest.approx(ann["cash_high"])     # factor 1 without anchor
    # The user's true cash is 6M lower than visible raises explain: factor 1.5.
    cal = rivals.balances(scan, _feed(), "Ann", ann["cash_high"] - 6)
    row = cal.filter(cal["manager"] == "Ann").row(0, named=True)
    assert row["raise_factor"] == pytest.approx(1.5)
    assert row["cash_est"] == pytest.approx(ann["cash_high"] - 6)


def test_feed_rank_beats_points_rank_and_flat_bonus_is_inverted():
    # Phase 3 gameweek: 0.3M x place. Feed says Bob was 1st despite fewer points.
    feed = _feed(gw_end_ranks={A: 2, B: 1})
    assert rivals.gameweek_earning(10, 10, 9) == pytest.approx(10 * 0.35 + 3.0)
    e = rivals.earnings(_scan([])["users"], feed)
    assert e[A][0][2] == 2 and e[B][0][2] == 1


def test_my_balance_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(rivals.store, "DATA_DIR", tmp_path)
    assert rivals.load_my_balance() is None
    rivals.save_my_balance(-12.5, "2026-12-01T21:58:00+00:00")
    assert rivals.load_my_balance() == (-12.5, "2026-12-01T21:58:00+00:00")


def _snap(ts, mult, floor=20e6):
    return {"captured_at": ts, "users": {
        A: {"name": "Ann", "gws": {}, "team_now": [{"id": 9, "clause": {"floor": floor, "multiplier": mult}}]},
        B: {"name": "Bob", "gws": {}, "team_now": []}}}


def test_ticks_between_snapshots_are_exact_and_not_scaled():
    owners = [{"id": 9, "slug": "q", "owners": [_t(1, "1 Aug 2026", "normal", "0", A, 20e6)]}]
    snaps = [_snap("2026-12-01T10:00:00Z", 2.0), _snap("2026-12-02T10:00:00Z", 3.0)]
    vis, tr = rivals.clause_raises(_scan(owners), rivals.transfers(_scan(owners)), {A, B}, snaps)
    assert vis[A] == pytest.approx(4)      # 1 tick held when tracking began
    assert tr[A] == pytest.approx(8)       # 2 ticks bought since, 20M / 5 each
    # Ticks that decay are not refunded and cost nothing.
    vis, tr = rivals.clause_raises(_scan(owners), rivals.transfers(_scan(owners)), {A, B},
                                   [_snap("2026-12-01T10:00:00Z", 3.0), _snap("2026-12-02T10:00:00Z", 2.0)])
    assert tr[A] == 0


def test_feed_transfers_extend_the_scan_once():
    owners = [{"id": 9, "slug": "q", "owners": [_t(1, "1 Aug 2026", "normal", "0", A, 20e6)]}]
    feed = [{"category": "transfer", "created": "2026-12-02 10:00:00", "data": [
        {"id_transfer": 1, "id": 9, "name": "Q", "type": "normal", "id_uc_from": 0, "id_uc_to": int(A),
         "from": "Mister", "to": "Ann", "price": 20e6},                        # already in the scan
        {"id_transfer": 2, "id": 9, "name": "Q", "type": "clause", "id_uc_from": int(A), "id_uc_to": int(B),
         "from": "Ann", "to": "Bob", "price": 30e6}]}]
    t = rivals.transfers(_scan(owners), feed)
    assert t.height == 2 and t["price_m"].sum() == pytest.approx(50)


def test_import_daily_merges_feed_and_saves_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(rivals.store, "DATA_DIR", tmp_path)
    card = {"id": 1, "created": "2026-12-02 10:00:00", "category": "admin", "data": {}, "text": ""}
    daily = tmp_path / "d.json"
    daily.write_text(__import__("json").dumps({"captured_at": "2026-12-02T10:00:00Z", "feed": [card],
                                               "users": _snap("x", 2.0)["users"], "balance": -5_000_000}))
    r = rivals.import_daily(daily)
    assert r["new_feed_cards"] == 1 and r["snapshots"] == 1
    assert rivals.import_daily(daily)["new_feed_cards"] == 0       # idempotent on the archive
    assert rivals.load_my_balance()[0] == pytest.approx(-5)


def test_clause_drop_before_tracking_counts_lost_ticks():
    feed = [{"category": "clauses_drops", "created": "2026-11-20 05:00:00", "data": [
        {"user": "Ann", "floor": 10e6, "old_multiplier": 4, "multiplier": 1.5}]}]   # 5 ticks gone
    snaps = [_snap("2026-12-01T10:00:00Z", 1.5)]
    vis, _ = rivals.clause_raises(_scan([]), rivals.transfers(_scan([])), {A, B}, snaps, feed)
    assert vis[A] == pytest.approx(5)        # 5 ticks paid 10M, lowered: half refunded
    # After tracking began the ticks are already counted: only the refund.
    late = [{**feed[0], "created": "2026-12-02 05:00:00"}]
    vis, tr = rivals.clause_raises(_scan([]), rivals.transfers(_scan([])), {A, B}, snaps, late)
    assert vis[A] == 0 and tr[A] == pytest.approx(-5)


def _hist_rows():
    row = lambda ts, typ, amt, reason: {"ts": ts, "type": typ, "amount": amt, "reason": reason}
    return {"balance": 0, "history": [
        row(1, "Bonificación", 28_490_000, "Starting balance"),
        row(2, "Penalización", -10_000_000, "We start off with 40m not 50"),
        row(3, "Bonificación", 7_200_000, "Jornada 1"),
        row(4, "Bonificación", 6_000_000, "Bonus GW 1-4"),
        row(5, "Penalización", -6_000_000, "Modificación de cláusula (100%) de X"),
        row(6, "Bonificación", 3_000_000, "Modificación de cláusula (50%) de X"),
    ]}


def test_history_gives_start_and_net_ticks():
    h = _hist_rows()
    assert rivals.history_start(h) == pytest.approx(18.49)
    assert rivals.history_ticks(h) == pytest.approx(3.0)          # 6 paid - 3 refunded on lowering
    assert rivals.history_ticks(h, before_ts=6) == pytest.approx(6.0)


def test_capped_history_opening_with_a_sale_guesses_the_lost_buy(monkeypatch):
    monkeypatch.setattr(rivals, "INITIAL_SQUAD", 15)
    owners = [{"id": 7, "slug": "p", "owners": [
        _t(1, "1 Nov 2026", "normal", A, "0", 10.13e6),            # buy cut off; sold to Mister
        _t(2, "2 Nov 2026", "normal", "0", B, 9e6),
        _t(3, "3 Nov 2026", "normal", B, "0", 9e6),
        _t(4, "4 Nov 2026", "normal", "0", B, 9e6),
        _t(5, "5 Nov 2026", "clause", B, A, 15e6)]}]
    # Ann has 15 unexplained initial-squad slots and no visible initial sales:
    # 15 cut initial sales at the typical price, minus the lost buy (Nov: not initial).
    n, effect, band = rivals.truncated_buys(_scan(owners), {A, B})[A]
    assert n == 1
    assert effect == pytest.approx(-10.13 / rivals.SALE_OVER_BUY["toMister"] + 15 * rivals.INITIAL_SALE_M)
    assert band > 0


def test_value_based_clause_sale_is_not_read_as_ticks():
    owners = [{"id": 7, "slug": "p", "owners": [
        _t(1, "1 Aug 2026", "normal", "0", A, 10e6),
        _t(2, "9 Aug 2026", "clause", A, B, 95e6)]}]              # 9.5x: base was value, not price
    vis, _ = rivals.clause_raises(_scan(owners), rivals.transfers(_scan(owners)), {A, B})
    assert vis.get(A, 0) == 0


def test_fielding_a_player_the_capped_list_never_shows_is_a_hidden_stint():
    # Bob owns P now after 5 visible moves that never mention Ann, yet Ann
    # fielded him in GW1: a whole stint of hers was cut by the cap.
    owners = [{"id": 7, "slug": "p", "owners": [
        _t(1, "10 Sep 2026", "normal", "0", B, 5e6),
        _t(2, "11 Sep 2026", "normal", B, "0", 5e6),
        _t(3, "12 Sep 2026", "normal", "0", B, 5e6),
        _t(4, "13 Sep 2026", "normal", B, "0", 5e6),
        _t(5, "14 Sep 2026", "normal", "0", B, 5e6)]}]
    lineups = {A: {"3930": {"xi": [{"id": 7, "name": "P"}]}}, B: {"3930": {"xi": []}}}
    windows = {1: (rivals.dt.date(2026, 8, 21), rivals.dt.date(2026, 8, 24))}
    trades = rivals.transfers(_scan(owners))
    st = rivals.xi_stints(lineups, trades, _scan(owners), windows)
    assert [(s["uid"], s["cls"]) for s in st] == [(A, "hidden")]
    n, effect, _ = rivals.truncated_buys(_scan(owners), {A, B}, None, lineups, trades, windows)[A]
    assert n == 1 and effect > 0          # a flip earns ~18% of its price; no buy was lost


def test_value_on_is_last_value_up_to_the_day_and_none_outside():
    s = [(rivals.dt.date(2026, 8, 1), 1.0), (rivals.dt.date(2026, 8, 3), 2.0)]
    assert rivals._value_on(s, rivals.dt.date(2026, 8, 2)) == 1.0
    assert rivals._value_on(s, rivals.dt.date(2026, 8, 3)) == 2.0
    assert rivals._value_on(s, rivals.dt.date(2026, 7, 1)) is None
    assert rivals._value_on(s, rivals.dt.date(2026, 9, 1)) is None


def test_rival_start_is_forty_minus_his_restart_squad(monkeypatch):
    monkeypatch.setattr(rivals, "INITIAL_SQUAD", 1)
    vals = [{"value": 6e6, "date": "3 Aug 2026"}, {"value": 7e6, "date": "4 Aug 2026"}]
    owners = [{"id": 7, "slug": "p", "values": vals, "owners": [
        _t(1, "4 Aug 2026", "normal", B, "0", 7e6)]}]                  # Bob's initial, sold 4 Aug
    b = rivals.balances(_scan(owners), _feed(), "Ann", None)
    bob = b.filter(b["manager"] == "Bob").row(0, named=True)
    assert bob["start"] == pytest.approx(40 - 6)


def test_known_balance_anchors_a_rival_plus_exact_flows_since():
    owners = [{"id": 7, "slug": "p", "owners": [_t(1, "1 Aug 2026", "normal", "0", B, 10e6)]}]
    base = rivals.balances(_scan(owners), _feed(), "Ann", None, anchors={})
    bob = base.filter(base["manager"] == "Bob").row(0, named=True)
    flows = bob["earned"] + bob["bonuses"] + bob["sales"] - bob["buys"] - bob["raises_tracked"]
    known = {"Bob": {"cash_m": 3.0, "read_at": "2026-12-08T19:59:00Z", "flows_m": flows}}
    # No new flows: the estimate is exactly the known balance, the bound too.
    b = rivals.balances(_scan(owners), _feed(), "Ann", None, anchors=known)
    bob_a = b.filter(b["manager"] == "Bob").row(0, named=True)
    assert bob_a["cash_est"] == pytest.approx(3.0)
    assert bob_a["cash_high"] == pytest.approx(3.0)
    assert bob_a["known_at"] == "2026-12-08T19:59:00Z"
    # Bob sells to Ann afterwards: +15M on top of the anchor.
    owners[0]["owners"].append(_t(2, "9 Dec 2026", "clause", B, A, 15e6))
    b = rivals.balances(_scan(owners), _feed(), "Ann", None, anchors=known)
    assert b.filter(b["manager"] == "Bob")["cash_est"][0] == pytest.approx(18.0)
    # Others are untouched.
    assert b.filter(b["manager"] == "Ann")["known_at"][0] is None


def test_known_balances_file_missing_is_empty(tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(rivals.store, "DATA_DIR", tmp_path)
    assert rivals.load_known() == {}
