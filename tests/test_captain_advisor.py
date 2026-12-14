from __future__ import annotations

from datetime import timedelta

import polars as pl

from flive import queries, squad, store


def opts_frame(rows):
    return squad.captain_options(pl.DataFrame(rows))


def row(fid, name, price, xp, p_start=0.97, trend=0):
    return {"fpl_id": fid, "web_name": name, "price": price, "xp": xp,
            "p_start": p_start, "value_trend": trend}


def test_options_rank_by_armband_extra_not_xp():
    o = opts_frame([row(1, "Star", 20.0, 7.0), row(2, "Cheap", 4.0, 5.0)])
    assert o["web_name"].to_list() == ["Cheap", "Star"]         # 10.0 beats 3.5
    assert o["captain_extra"].to_list() == [10.0, 3.5]


def test_near_threshold_fallback_switches_player():
    # Cheap is just under €5M and rising: at ×2 he adds 5.0, below Mid's 6.0.
    o = opts_frame([row(1, "Cheap", 4.9, 5.0, trend=1), row(2, "Mid", 8.0, 6.0)])
    pick = squad.captain_pick(o)
    assert pick["pick"]["web_name"] == "Cheap"
    assert pick["fallback"]["web_name"] == "Mid" and not pick["fallback"]["_same"]


def test_near_threshold_fallback_can_be_same_player():
    o = opts_frame([row(1, "Cheap", 4.9, 9.0, trend=1), row(2, "Mid", 8.0, 4.0)])
    fb = squad.captain_pick(o)["fallback"]
    assert fb["_same"] and fb["multiplier"] == 2.0 and fb["captain_extra"] == 9.0


def test_no_fallback_when_value_is_not_near_a_line_or_moving_away():
    o = opts_frame([row(1, "Cheap", 4.9, 5.0, trend=-1), row(2, "Mid", 8.0, 6.0)])
    assert squad.captain_pick(o)["fallback"] is None


def test_safe_alternatives_for_risky_pick_and_risky_fallback():
    o = opts_frame([row(1, "Risky", 0.5, 6.0, p_start=0.6), row(2, "Sure", 9.0, 5.0)])
    assert squad.captain_pick(o)["safe"]["web_name"] == "Sure"

    o = opts_frame([row(1, "Cheap", 4.9, 5.0, trend=1), row(2, "Risky", 0.5, 4.0, p_start=0.6),
                    row(3, "Sure", 9.0, 5.0)])
    pick = squad.captain_pick(o)
    assert pick["fallback"]["web_name"] == "Risky"
    assert pick["fallback_safe"]["web_name"] == "Sure"


def test_next_deadline_gw_skips_a_gameweek_already_under_way(monkeypatch):
    now = store.now()
    sched = pl.DataFrame({
        "gw": [12, 12, 13, 13],
        "kickoff_time": [now - timedelta(days=1), now + timedelta(hours=5),
                         now + timedelta(days=3), now + timedelta(days=4)],
    })
    monkeypatch.setattr(queries, "latest_schedule", lambda: sched)
    assert queries.next_deadline_gw() == 13
