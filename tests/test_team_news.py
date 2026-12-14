"""Team-news overrides: storage, gameweek ranges, and what they do to the
minutes columns and the rating model's start probability."""

from __future__ import annotations

import polars as pl
import pytest

from flive import store, team_news
from flive import rating_model as rm


@pytest.fixture(autouse=True)
def _tmp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)


def _mins(gws=(14, 15)):
    rows = []
    for gw in gws:
        for fid in (1, 2):
            rows.append({"fpl_id": fid, "gw": gw, "availability": 1.0, "start_rate": 0.9,
                         "mins_per_match": 80.0, "xmins": 80.0, "p60": 0.79, "p_play": 1.0})
    return pl.DataFrame(rows).cast({"fpl_id": pl.Int32, "gw": pl.Int32})


def test_no_news_leaves_rows_unchanged():
    df = _mins()
    out = team_news.apply(df)
    assert out.drop("p_start_override").equals(df)
    assert out["p_start_override"].is_null().all()


def test_start_override_cuts_minutes_and_sets_p_start_for_its_gameweek_only():
    team_news.upsert(1, 14, start=0.4, note="benched twice")
    out = team_news.apply(_mins()).sort("gw", "fpl_id")
    r14 = out.filter((pl.col("fpl_id") == 1) & (pl.col("gw") == 14)).row(0, named=True)
    assert r14["start_rate"] == 0.4
    assert r14["mins_per_match"] == pytest.approx(0.4 * 84 + 0.6 * 20)
    assert r14["xmins"] < 80 and r14["p60"] < 0.79
    assert r14["p_start_override"] == pytest.approx(0.4 * 0.88)
    r15 = out.filter((pl.col("fpl_id") == 1) & (pl.col("gw") == 15)).row(0, named=True)
    assert r15["xmins"] == 80.0 and r15["p_start_override"] is None
    other = out.filter(pl.col("fpl_id") == 2)
    assert (other["xmins"] == 80.0).all()


def test_availability_zero_rules_a_player_out_over_a_range():
    team_news.upsert(2, 14, 15, availability=0.0, note="hamstring")
    out = team_news.apply(_mins()).filter(pl.col("fpl_id") == 2)
    assert (out["xmins"] == 0.0).all() and (out["p_play"] == 0.0).all()
    # Availability alone keeps the player's own start history.
    assert out["p_start_override"].is_null().all()


def test_newest_entry_wins_and_remove_prune():
    team_news.upsert(1, 14, start=0.2)
    team_news.upsert(1, 14, start=0.7)
    assert len(team_news.load()) == 1 and team_news.load()[0]["start"] == 0.7
    team_news.upsert(2, 12, 13, availability=0.0)
    team_news.prune(14)
    assert [e["fpl_id"] for e in team_news.load()] == [1]
    team_news.remove(1, 14, 14)
    assert team_news.load() == []


def test_bad_probability_rejected():
    with pytest.raises(ValueError):
        team_news.upsert(1, 14, start=1.5)


def test_rating_model_uses_the_override():
    f = rm.fit(pl.DataFrame(), 14)
    df = pl.DataFrame({"fpl_id": [1, 2], "position": ["MID", "MID"], "p60": [0.8, 0.8],
                       "p_play": [1.0, 1.0], "p_start_override": [0.1, None]}).cast({"fpl_id": pl.Int32})
    out = rm.predict(f, df)
    assert out["p_start"][0] == pytest.approx(0.1)
    assert out["p_start"][1] > 0.5
    assert out["rating_mu"][0] < out["rating_mu"][1]   # a likely cameo rates lower


def test_import_resolves_names_and_reports_misses(tmp_path):
    board = pl.DataFrame({"fpl_id": [427, 156], "web_name": ["Mbeumo", "Neto"],
                          "full_name": ["Bryan Mbeumo", "Pedro Neto"],
                          "team_name": ["Man Utd", "Chelsea"]}).cast({"fpl_id": pl.Int32})
    path = tmp_path / "news.json"
    path.write_text('[{"player": "Mbeumo", "team": "Man Utd", "gw_from": 14, "start": 0.45},'
                    ' {"player": "Nobody", "gw_from": 14, "start": 0.1}]')
    rep = team_news.import_file(str(path), board)
    assert rep["added"] == 1 and rep["missed"] == ["Nobody"]
    assert team_news.load()[0]["fpl_id"] == 427
