"""Club ratings from per-match team totals (project._match_ratings)."""
from datetime import datetime, timedelta, timezone

import polars as pl

from flive import config, project


def _hist(rows):
    """rows: (gw, fixture_id, home_id, away_id, home_xg, away_xg, home_goals, away_goals)."""
    out = []
    t0 = datetime(2026, 8, 1, tzinfo=timezone.utc)
    for gw, fid, h, a, hxg, axg, hg, ag in rows:
        ko = t0 + timedelta(days=7 * gw)
        # two players per side, xG split between them
        for pid, home, xg in ((h * 10, True, hxg / 2), (h * 10 + 1, True, hxg / 2),
                              (a * 10, False, axg / 2), (a * 10 + 1, False, axg / 2)):
            out.append({"gw": gw, "fixture_id": fid, "fpl_id": pid, "was_home": home,
                        "opponent_team": a if home else h, "kickoff_time": ko,
                        "expected_goals": xg, "team_score": hg if home else ag})
    return pl.DataFrame(out)


def test_match_ratings_attack_defence_and_cutoff(monkeypatch):
    h = _hist([
        (1, 1, 1, 2, 3.0, 0.5, 3, 0),
        (2, 2, 2, 1, 1.0, 2.0, 1, 2),
        (3, 3, 1, 2, 9.0, 9.0, 9, 9),  # GW3: must be ignored for before_gw=3
    ])
    monkeypatch.setattr(project, "_history_before", lambda g: h.filter(pl.col("gw") < g))
    monkeypatch.setattr(config, "CLUB_HALF_LIFE", 0.0)       # unweighted
    monkeypatch.setattr(config, "CLUB_GOALS_WEIGHT", 0.0)    # pure xG
    monkeypatch.setattr(config, "PRIOR_MATCHES", 0.0)        # no shrink
    r = project._match_ratings(3).sort("team_id")
    assert r["matches"].to_list() == [2, 2]
    # Club 1: xG for 3.0 and 2.0 (mean 2.5), against 0.5 and 1.0 (0.75).
    # Club 2: for 0.75, against 2.5. League mean 1.625.
    assert abs(r["xg_pm"][0] - 2.5) < 1e-9 and abs(r["xgc_pm"][0] - 0.75) < 1e-9
    assert abs(r["attack"][0] - 2.5 / 1.625) < 1e-9
    assert abs(r["defence"][1] - 2.5 / 1.625) < 1e-9


def test_team_ratings_falls_back_without_history(monkeypatch):
    monkeypatch.setattr(project, "_history_before", lambda g: pl.DataFrame())
    players = pl.DataFrame({"team_id": [1, 2], "xg": [10.0, 5.0], "xgc": [55.0, 110.0]})
    played = pl.DataFrame({"team_id": [1, 2], "matches": [10, 10]})
    r = project.team_ratings(players, played, before_gw=11)
    assert set(r["team_id"].to_list()) == {1, 2}
    assert "attack" in r.columns
