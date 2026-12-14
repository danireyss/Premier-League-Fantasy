"""Import the user's Mister league export: exact Sofascore ratings and stats.

Mister (mister.mundodeportivo.com) is where the league is played, and for every
player and gameweek it shows the Sofascore rating, the points that rating paid,
and Sofascore's own per-match stat line. That is ground truth twice over: the
rating the model is trying to predict, and the inputs Sofascore computes it
from. The export is a JSON list of records collected from the user's own
logged-in session; this module maps it onto FPL ids and stores it.

Two tables are written:

* `league_scores` — one exact rating per (gw, fpl_id), so the existing blend,
  calibration and backtest pick it up with no further change.
* `mister_matches` — the full stat line, for fitting a model on the features
  Sofascore actually uses.

Mapping is the only hard part. Mister and FPL spell clubs and players
differently ("Manchester City" / "Man City", "ruben-dias" / "Rúben dos Santos
Gato Alves Dias"), so a player is matched within his club for that gameweek,
by name tokens, and anything ambiguous is reported rather than guessed.
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from pathlib import Path

import polars as pl

from . import queries, store

POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

# Mister's club names where FPL abbreviates beyond what fuzzy matching bridges.
CLUB_ALIASES = {
    "manchester city": "man city",
    "manchester united": "man utd",
    "tottenham hotspur": "spurs",
    "tottenham": "spurs",
    "nottingham forest": "nott'm forest",
    "wolverhampton": "wolves",
    "wolverhampton wanderers": "wolves",
    "brighton & hove albion": "brighton",
    "brighton and hove albion": "brighton",
    "newcastle united": "newcastle",
    "west ham united": "west ham",
    "leeds united": "leeds",
}

STAT_COLUMNS = [c for c in store.SCHEMAS["mister_matches"] if c.startswith("ss_")]


def _norm(text: str) -> str:
    """Lowercase, strip accents, collapse punctuation to single spaces."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("ø", "o").replace("Ø", "o").replace("ß", "ss").replace("đ", "d")
    return re.sub(r"[^a-z0-9']+", " ", text.lower()).strip()


def _tokens(text: str) -> set[str]:
    return {t for t in _norm(text).replace("'", "").split() if t}


def _num(v):
    """A number, or None for Mister's placeholders ("-" for a match not scored)."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def load_export(path: str | Path) -> pl.DataFrame:
    """The raw export as one row per player-match, stats flattened to ss_*."""
    records = json.loads(Path(path).read_text())
    rows = []
    for r in records:
        stats = r.get("stats") or {}
        row = {
            "mister_id": r.get("mister_id"),
            "slug": r.get("slug") or "",
            "mister_name": r.get("name") or "",
            "mister_team": r.get("team_id"),
            "position": POSITIONS.get(r.get("position")),
            "gw": r.get("gw"),
            "home": r.get("home"),
            "away": r.get("away"),
            "goals_home": _num(r.get("goals_home")),
            "goals_away": _num(r.get("goals_away")),
            "rating": _num(r.get("rating_ss")),
            "points": _num(r.get("points")),
            "base_points": _num(r.get("base_points")),
            "provider": r.get("provider"),
        }
        for col in STAT_COLUMNS:
            v = stats.get(col[3:])
            row[col] = float(v) if isinstance(v, (int, float)) else None
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def club_names(frame: pl.DataFrame) -> dict[int, str]:
    """Each Mister club id's name: the side that turns up in most of its matches.

    Mister files a player under his *current* club, so a mid-season mover
    brings his old club's fixtures with him and no name is common to every
    row. The club itself is in nearly all of them, which a mode survives.
    """
    out: dict[int, str] = {}
    for team, grp in frame.group_by("mister_team"):
        counts: dict[str, int] = {}
        for home, away in grp.select("home", "away").iter_rows():
            for side in {home, away} - {None}:
                counts[side] = counts.get(side, 0) + 1
        if counts:
            out[int(team[0])] = max(counts, key=counts.get)
    return out


def map_clubs(mister_names: dict[int, str], fpl_teams: dict[int, str]) -> dict[int, int]:
    """Mister club id → FPL team id, by alias then closest name."""
    fpl_norm = {_norm(n): tid for tid, n in fpl_teams.items()}
    # Normalised the same way as the names they are looked up with, or an
    # alias holding "&" or an apostrophe could never be hit.
    aliases = {_norm(k): _norm(v) for k, v in CLUB_ALIASES.items()}
    out: dict[int, int] = {}
    for mid, name in mister_names.items():
        key = aliases.get(_norm(name), _norm(name))
        if key in fpl_norm:
            out[mid] = fpl_norm[key]
            continue
        best = difflib.get_close_matches(key, list(fpl_norm), n=1, cutoff=0.6)
        if best:
            out[mid] = fpl_norm[best[0]]
    return out


def _same(a: str, b: str) -> bool:
    """Equal tokens, or the same name transliterated: Tuterov / Tutierov,
    Yarmolyuk / Yarmoliuk. Short tokens must match exactly."""
    if a == b:
        return True
    return min(len(a), len(b)) >= 5 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def match_player(slug: str, name: str, candidates: pl.DataFrame, min_hits: int = 2) -> int | None:
    """The one FPL player in `candidates` whose name fits best.

    Scores each candidate by how many of the Mister name tokens (from the slug,
    which carries the full name, and the display name) appear in the FPL full
    and web names, allowing for transliteration, with a bonus when the FPL web
    name is among them. Returns None below `min_hits` or on a tie, so it never
    guesses. Within one club a single unique hit is enough — it is what
    one-name players (Kepa, Alisson) and nicknames (Tosin) leave — so callers
    pass `min_hits=1` there and keep 2 for a league-wide search.
    """
    want = _tokens(slug.replace("-", " ")) | (_tokens(name) - {""})
    want = {t for t in want if len(t) > 1}
    scored = []
    for fid, full, web in candidates.select("fpl_id", "full_name", "web_name").iter_rows():
        have = _tokens(full) | _tokens(web)
        hit = sum(1 for w in want if any(_same(w, h) for h in have))
        # The surname is what both sides always carry; reward it.
        if any(_same(w, h) for w in want for h in _tokens(web)):
            hit += 1
        scored.append((hit, fid))
    scored.sort(reverse=True)
    if not scored or scored[0][0] < min_hits:
        return None
    if len(scored) > 1 and scored[1][0] == scored[0][0]:
        return None
    return int(scored[0][1])


def _with_stored_fixtures(frame: pl.DataFrame) -> pl.DataFrame:
    """`frame`'s club/fixture rows plus every stored match's, one per (player, gw).

    A club is named by the side common to most of its matches. A one-gameweek
    export has a single match per club, where home and away tie and the mode
    can name the opponent (2026-11-30: McAtee filed under Chelsea). The stored
    season breaks the tie.
    """
    cols = ["mister_id", "gw", "mister_team", "home", "away"]
    if not set(cols) <= set(frame.columns):
        return frame
    parts = [frame.select(cols)]
    # mister_matches keeps no club id: give each stored row the club its
    # player is filed under in `frame` (his current one, as Mister files it).
    club_of = frame.select("mister_id", "mister_team").unique("mister_id")
    stored = (
        store.scan("mister_matches").select("mister_id", "gw", "home", "away").collect()
        .cast({"mister_id": frame.schema["mister_id"], "gw": frame.schema["gw"]})
        .join(club_of, on="mister_id")
        .select(cols)
    )
    if not stored.is_empty():
        parts.append(stored.cast(frame.select(cols).schema))
    return pl.concat(parts).unique(["mister_id", "gw"], keep="first")


def resolve(frame: pl.DataFrame, board: pl.DataFrame, fpl_teams: dict[int, str]) -> tuple[pl.DataFrame, dict]:
    """Attach fpl_id to every export row; report what could not be mapped."""
    clubs = map_clubs(club_names(_with_stored_fixtures(frame)), fpl_teams)
    cache: dict[tuple[int, int], int | None] = {}
    ids = []
    for mid, slug, name, team, pos in frame.select(
        "mister_id", "slug", "mister_name", "mister_team", "position"
    ).iter_rows():
        key = (mid, team)
        if key not in cache:
            fpl_team = clubs.get(team)
            pool = board.filter(pl.col("team_id") == fpl_team) if fpl_team is not None else board.head(0)
            hit = match_player(slug, name, pool)
            if hit is None and pos is not None:
                # One shared name token is enough only inside the club *and*
                # position, so a teammate who merely shares a first name with
                # a player FPL does not list cannot be picked up instead.
                hit = match_player(slug, name, pool.filter(pl.col("position") == pos), min_hits=1)
            if hit is None:
                # A mid-season mover sits at his new FPL club; try the league,
                # within his position so a shared surname cannot pass.
                wide = board.filter(pl.col("position") == pos) if pos is not None else board
                hit = match_player(slug, name, wide)
            cache[key] = hit
        ids.append(cache[key])
    out = frame.with_columns(pl.Series("fpl_id", ids, dtype=pl.Int32))
    missing = out.filter(pl.col("fpl_id").is_null()).unique("mister_id")
    report = {
        "rows": out.height,
        "players": out["mister_id"].n_unique(),
        "matched_players": out.filter(pl.col("fpl_id").is_not_null())["mister_id"].n_unique(),
        "unmatched": missing.select("mister_name", "slug").rows()[:50],
        "clubs_unmapped": sorted(set(club_names(frame).values()) - {club_names(frame)[k] for k in clubs}),
    }
    return out, report


def import_export(path: str | Path) -> dict:
    """Load, map and store an export. Returns the mapping report plus counts."""
    frame = load_export(path)
    board = queries.player_board()
    teams = store.scan("fpl_teams").collect().unique("team_id", keep="last")
    fpl_teams = dict(teams.select("team_id", "name").iter_rows())
    mapped, report = resolve(frame, board, fpl_teams)
    good = mapped.filter(pl.col("fpl_id").is_not_null())
    now = store.now()

    store.write("mister_matches", store.conform(
        "mister_matches", [{"captured_at": now, **r} for r in good.to_dicts()]
    ))
    rated = good.filter(pl.col("rating").is_not_null() & (pl.col("rating") > 0))
    names = dict(board.select("fpl_id", "web_name").iter_rows())
    store.write("league_scores", store.conform("league_scores", [
        {"captured_at": now, "gw": r["gw"], "fpl_id": r["fpl_id"],
         "web_name": names.get(r["fpl_id"]), "rating": r["rating"], "points": r["points"],
         "rating_lo": r["rating"], "rating_hi": r["rating"]}
        for r in rated.select("gw", "fpl_id", "rating", "points").to_dicts()
    ]))
    report["stored_matches"] = good.height
    report["stored_ratings"] = rated.height
    return report


def matches() -> pl.DataFrame:
    """Stored Mister rows, latest capture per (gw, mister_id).

    Keyed on Mister's own id, so a re-import that corrects a player's FPL
    mapping replaces the wrong row instead of sitting beside it.
    """
    return (
        store.scan("mister_matches").collect()
        .sort("captured_at").unique(["gw", "mister_id"], keep="last")
        .sort(["fpl_id", "gw"])
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Import a Mister ratings export.")
    ap.add_argument("path")
    report = import_export(ap.parse_args().path)
    print(json.dumps(report, indent=2, default=str))


# --- Market values --------------------------------------------------------------

def load_values(path: str | Path) -> tuple[pl.DataFrame, str | None]:
    """A values capture: the pipe-separated Search-list dump the Mister tab
    posts (`captured_at|…` line, header, one row per player)."""
    lines = Path(path).read_text().splitlines()
    captured = None
    if lines and lines[0].startswith("captured_at|"):
        captured, lines = lines[0].split("|", 1)[1], lines[1:]
    header, *body = lines
    cols = header.split("|")
    rows = [dict(zip(cols, line.split("|"))) for line in body if line.strip()]

    def _int(v):
        return int(v) if v not in (None, "") else None

    frame = pl.DataFrame([{
        "mister_id": _int(r["mister_id"]), "slug": r["slug"], "mister_team": _int(r["mister_team"]),
        "position": POSITIONS.get(_int(r["position"]) or 0), "value": _int(r["value"]),
        "trend": _int(r["trend"]) or 0,
        # Mister lists unowned players under the house account, or no one.
        "owner": (r["owner"] or None) if r["owner"] not in ("", "Mister") else None,
        "clause": _int(r["clause"]),
    } for r in rows], schema_overrides={"value": pl.Int64, "clause": pl.Int64})
    return frame, captured


def map_ids(frame: pl.DataFrame) -> pl.Series:
    """fpl_id for each Mister player in `frame` (mister_id, slug, mister_team,
    position): the mapping already settled by imported matches first, then the
    same club-and-name matching `resolve` uses for players who have not played."""
    stored = matches()
    known = (
        dict(stored.sort("captured_at").select("mister_id", "fpl_id")
             .unique("mister_id", keep="last").iter_rows())
        if not stored.is_empty() else {}
    )
    board = queries.player_board()
    teams = store.scan("fpl_teams").collect().unique("team_id", keep="last")
    export = _latest_export()
    # Fixtures name each Mister club: the stored season, plus the latest raw
    # export if there is one. Without either, only known players map.
    fixtures = (
        _with_stored_fixtures(load_export(export)) if export is not None
        else None
    )
    clubs = (
        map_clubs(club_names(fixtures), dict(teams.select("team_id", "name").iter_rows()))
        if fixtures is not None else {}
    )
    out = []
    for mid, slug, team, pos in frame.select("mister_id", "slug", "mister_team", "position").iter_rows():
        if mid in known:
            out.append(known[mid])
            continue
        pool = board.filter(pl.col("team_id") == clubs[team]) if team in clubs else board.head(0)
        hit = match_player(slug, "", pool)
        if hit is None and pos is not None:
            hit = match_player(slug, "", pool.filter(pl.col("position") == pos), min_hits=1)
        if hit is None:
            # League-wide only within the same position: a surname alone is
            # how Simon Moore (a keeper FPL does not list) became Mikey Moore.
            wide = board.filter(pl.col("position") == pos) if pos is not None else board
            hit = match_player(slug, "", wide)
        out.append(hit)
    return pl.Series("fpl_id", out, dtype=pl.Int32)


def _latest_export() -> Path | None:
    # Newest by modification time: names like gw12 vs gw1-12 do not sort by age.
    files = list((store.DATA_DIR / "imports").glob("mister_ratings_*.json"))
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def import_values(path: str | Path) -> dict:
    """Store one values capture. Returns counts and any unmapped players."""
    frame, captured = load_values(path)
    frame = frame.with_columns(map_ids(frame))
    when = store.now()
    if captured:
        from datetime import datetime

        when = datetime.fromisoformat(captured.replace("Z", "+00:00"))
    good = frame.filter(pl.col("fpl_id").is_not_null())
    store.write("mister_values", store.conform(
        "mister_values", [{"captured_at": when, **r} for r in good.drop("mister_team").to_dicts()]
    ))
    return {
        "players": frame.height,
        "mapped": good.height,
        "unmapped": frame.filter(pl.col("fpl_id").is_null()).select("slug").to_series().to_list(),
        "owned": good.filter(pl.col("owner").is_not_null()).height,
    }


def latest_values() -> pl.DataFrame:
    """The most recent capture per player, plus the change since the previous one."""
    raw = store.scan("mister_values").collect()
    if raw.is_empty():
        return raw.with_columns(pl.lit(None, pl.Int64).alias("value_change"))
    # unique() does not keep row order, and the change below reads the previous
    # capture by position, so sort again after it.
    raw = raw.unique(["fpl_id", "captured_at"], keep="last").sort("fpl_id", "captured_at")
    return (
        raw.with_columns((pl.col("value") - pl.col("value").shift(1).over("fpl_id")).alias("value_change"))
        .group_by("fpl_id").agg(pl.all().sort_by("captured_at").last())
    )


def values_main() -> None:
    """`flive-mister-values <path>`: store one market-values capture."""
    import argparse

    ap = argparse.ArgumentParser(description="Import a Mister market-values capture.")
    ap.add_argument("path")
    report = import_values(ap.parse_args().path)
    print(json.dumps(report, indent=2, default=str))
