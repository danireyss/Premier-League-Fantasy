from __future__ import annotations

import json

import polars as pl

from flive import mister, store

FPL_TEAMS = {5: "Brighton", 15: "Man City", 16: "Man Utd", 19: "Spurs", 18: "Nott'm Forest"}

BOARD = pl.DataFrame({
    "fpl_id": [411, 400, 124, 500, 501],
    "web_name": ["Haaland", "Rúben", "Groß", "Johnson", "Johnson"],
    "full_name": ["Erling Haaland", "Rúben dos Santos Gato Alves Dias", "Pascal Groß",
                  "Brennan Johnson", "Ben Johnson"],
    "team_id": [15, 15, 5, 19, 19],
    "position": ["FWD", "DEF", "MID", "MID", "MID"],
}).with_columns(pl.col("fpl_id", "team_id").cast(pl.Int32))


def record(mid, slug, name, team, pos, gw, home, away, rating, points, base, goals=0):
    return {"mister_id": mid, "slug": slug, "name": name, "team_id": team, "position": pos,
            "gw": gw, "home": home, "away": away, "goals_home": 1, "goals_away": 0,
            "rating_ss": rating, "points": points, "base_points": base, "provider": "mr",
            "stats": {"goals": goals, "accuratePass": 40, "minutesPlayed": 90}}


def test_club_mapping_handles_aliases_and_ampersand():
    names = {60: "Manchester City", 178: "Brighton & Hove Albion", 61: "Manchester United",
             67: "Tottenham Hotspur", 1113: "Nottingham Forest"}
    got = mister.map_clubs(names, FPL_TEAMS)
    assert got == {60: 15, 178: 5, 61: 16, 67: 19, 1113: 18}


def test_club_name_is_the_mode_so_movers_do_not_break_it():
    frame = pl.DataFrame({
        "mister_team": [60, 60, 60],
        "home": ["Manchester City", "Arsenal", "Leeds United"],   # third row: a mover's old club
        "away": ["Fulham", "Manchester City", "Everton"],
    })
    assert mister.club_names(frame) == {60: "Manchester City"}


def test_player_match_uses_full_name_and_refuses_ties():
    city = BOARD.filter(pl.col("team_id") == 15)
    assert mister.match_player("ruben-dias", "Rubén Dias", city) == 400
    assert mister.match_player("erling-haaland", "Erling Haaland", city) == 411
    spurs = BOARD.filter(pl.col("team_id") == 19)
    # Only the surname matches both Johnsons: ambiguous, so no guess.
    assert mister.match_player("johnson", "Johnson", spurs) is None
    assert mister.match_player("brennan-johnson", "Brennan Johnson", spurs) == 500


def test_import_writes_exact_ratings_and_stats(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mister.queries, "player_board", lambda: BOARD)
    store.write("fpl_teams", store.conform("fpl_teams", [
        {"captured_at": store.now(), "team_id": k, "name": v} for k, v in FPL_TEAMS.items()
    ]))
    export = [
        record(48321, "erling-haaland", "Erling Haaland", 60, 4, 2, "Manchester City", "Fulham", 8.2, 16, 10, goals=2),
        record(48321, "erling-haaland", "Erling Haaland", 60, 4, 3, "Arsenal", "Manchester City", 8.6, 14, 11, goals=1),
        record(23312, "ruben-dias", "Rubén Dias", 60, 2, 2, "Manchester City", "Fulham", 6.9, 4, 4),
        record(99999, "nobody-known", "Nobody Known", 60, 3, 2, "Manchester City", "Fulham", 6.5, 2, 2),
    ]
    path = tmp_path / "export.json"
    path.write_text(json.dumps(export))

    report = mister.import_export(path)
    assert report["matched_players"] == 2
    assert report["stored_ratings"] == 3
    assert [u[0] for u in report["unmatched"]] == ["Nobody Known"]

    scores = store.scan("league_scores").collect()
    assert scores.height == 3
    assert (scores["rating_lo"] == scores["rating"]).all()
    assert (scores["rating_hi"] == scores["rating"]).all()

    stored = mister.matches()
    h = stored.filter((pl.col("fpl_id") == 411) & (pl.col("gw") == 2)).row(0, named=True)
    assert h["ss_goals"] == 2 and h["ss_accuratePass"] == 40 and h["base_points"] == 10
    assert h["position"] == "FWD"


def test_reimport_does_not_double_count(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mister.queries, "player_board", lambda: BOARD)
    store.write("fpl_teams", store.conform("fpl_teams", [
        {"captured_at": store.now(), "team_id": k, "name": v} for k, v in FPL_TEAMS.items()
    ]))
    path = tmp_path / "export.json"
    path.write_text(json.dumps([record(48321, "erling-haaland", "Erling Haaland", 60, 4, 2,
                                       "Manchester City", "Fulham", 8.2, 16, 10)]))
    mister.import_export(path)
    mister.import_export(path)
    assert mister.matches().height == 1


def test_one_name_and_transliterated_players_match_within_club_and_position():
    board = pl.DataFrame({
        "fpl_id": [2, 3, 668, 669],
        "web_name": ["Arrizabalaga", "Kepler", "Tutierov", "Tutor"],
        "full_name": ["Kepa Arrizabalaga Revuelta", "Kepa Someone", "Tymur Tutierov", "Tom Tutor"],
        "team_id": [1, 1, 20, 20],
        "position": ["GKP", "MID", "MID", "MID"],
    }).with_columns(pl.col("fpl_id", "team_id").cast(pl.Int32))
    # Two matches per club, so each club's name is unambiguously the mode.
    frame = pl.DataFrame({
        "mister_id": [1, 1, 2, 2],
        "slug": ["kepa", "kepa", "timur-tuterov", "timur-tuterov"],
        "mister_name": ["Kepa", "Kepa", "Timur Tuterov", "Timur Tuterov"],
        "mister_team": [51, 51, 70, 70],
        "position": ["GKP", "GKP", "MID", "MID"],
        "home": ["Arsenal", "Fulham", "Sunderland", "Leeds"],
        "away": ["Chelsea", "Arsenal", "Everton", "Sunderland"],
    })
    out, report = mister.resolve(frame, board, {1: "Arsenal", 20: "Sunderland"})
    # Kepa: the outfield "Kepa Someone" shares the token but not the position.
    assert out["fpl_id"].to_list() == [2, 2, 668, 668]
    assert report["unmatched"] == []


def test_values_capture_parses_and_tracks_change(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    p1 = tmp_path / "v1.psv"
    p1.write_text(
        "captured_at|2026-11-27T10:00:00Z\n"
        "mister_id|slug|mister_team|position|value|trend|owner|clause\n"
        "48321|erling-haaland|60|4|25000000|1|Manager B|225000000\n"
        "23312|ruben-dias|60|2|10500000|-1||\n"
    )
    frame, captured = mister.load_values(p1)
    assert captured == "2026-11-27T10:00:00Z"
    assert frame["position"].to_list() == ["FWD", "DEF"]
    assert frame["owner"].to_list() == ["Manager B", None]
    assert frame["clause"].to_list() == [225000000, None]

    monkeypatch.setattr(mister, "map_ids", lambda f: pl.Series("fpl_id", [411, 400], dtype=pl.Int32))
    mister.import_values(p1)
    p2 = tmp_path / "v2.psv"
    p2.write_text(p1.read_text().replace("2026-11-27", "2026-11-28").replace("25000000", "25981000"))
    mister.import_values(p2)
    latest = mister.latest_values().sort("fpl_id")
    assert latest.height == 2
    assert latest.filter(pl.col("fpl_id") == 411)["value_change"].item() == 981000
    assert latest.filter(pl.col("fpl_id") == 400)["value_change"].item() == 0


def test_one_gameweek_export_names_clubs_from_the_stored_season(tmp_path, monkeypatch):
    # One match per club ties home and away; on 2026-11-30 a GW12-only import
    # filed Forest's McAtee under Chelsea. Stored matches must break the tie.
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    season = pl.DataFrame({
        "captured_at": [store.now()] * 3, "mister_id": [1, 1, 1], "gw": [9, 10, 11],
        "fpl_id": [486] * 3,
        "home": ["Nottingham Forest", "Arsenal", "Nottingham Forest"],
        "away": ["Leeds", "Nottingham Forest", "Spurs"],
    })
    store.write("mister_matches", store.conform("mister_matches", season.to_dicts()))
    gw12 = pl.DataFrame({"mister_id": [1], "gw": [12], "mister_team": [18],
                         "home": ["Chelsea"], "away": ["Nottingham Forest"]})
    assert mister.club_names(mister._with_stored_fixtures(gw12))[18] == "Nottingham Forest"
