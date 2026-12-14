"""Team news: hand-entered (or researched) overrides of a player's chance to
play and to start, per gameweek.

FPL's own flags (`status`, `chance_next_round`) already reach the minutes
model through `project._availability`. What they miss is lineup news — a
manager benching a fit player for tactical reasons (Mbeumo, GW12-13), a late
knock reported in a press conference, a suspension served. Those moved one
player's xP more than any style factor in the 2026-12-04 study, so they get
their own input.

An entry is one player and a gameweek range:

    {"fpl_id": 427, "gw_from": 14, "gw_to": 14,
     "availability": 1.0,     # P(fit and in the squad), 0-1, optional
     "start": 0.4,            # P(starts | available), 0-1, optional
     "note": "benched GW12-13, 50-50 (Pochettino presser)",
     "source": "https://...", "updated_at": "..."}

`apply` rewrites the minutes columns of `league.expected_points`'s frame for
matching (player, gw) rows and sets `p_start_override`, which
`rating_model.predict` uses in place of its history-based P(start | rated).
Stored as JSON under the data dir (gitignored), newest entry per
(fpl_id, gw range) wins.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import polars as pl

from . import store
from .config import BENCH_CERTAIN, START_REACHES_60, TEAM_NEWS_BENCH_MINUTES, TEAM_NEWS_START_MINUTES

FILE = "team_news.json"
_SCHEMA = {"fpl_id": pl.Int32, "gw_from": pl.Int32, "gw_to": pl.Int32, "availability": pl.Float64,
           "start": pl.Float64, "note": pl.Utf8, "source": pl.Utf8, "updated_at": pl.Utf8}


def _path():
    return store.DATA_DIR / FILE


def load() -> list[dict]:
    try:
        return json.loads(_path().read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save(entries: list[dict]) -> None:
    _path().parent.mkdir(parents=True, exist_ok=True)
    _path().write_text(json.dumps(entries, indent=1, default=str))


def frame(entries: list[dict] | None = None) -> pl.DataFrame:
    rows = load() if entries is None else entries
    if not rows:
        return pl.DataFrame(schema=_SCHEMA)
    return pl.DataFrame([{k: r.get(k) for k in _SCHEMA} for r in rows], schema=_SCHEMA, strict=False)


def upsert(fpl_id: int, gw_from: int, gw_to: int | None = None, availability: float | None = None,
           start: float | None = None, note: str = "", source: str = "") -> list[dict]:
    """Add or replace the entry for this player and gameweek range."""
    gw_to = gw_from if gw_to is None else gw_to
    for v in (availability, start):
        if v is not None and not 0.0 <= v <= 1.0:
            raise ValueError("availability and start are probabilities in [0, 1]")
    entries = [e for e in load()
               if not (e.get("fpl_id") == fpl_id and e.get("gw_from") == gw_from and e.get("gw_to") == gw_to)]
    entries.append({"fpl_id": int(fpl_id), "gw_from": int(gw_from), "gw_to": int(gw_to),
                    "availability": availability, "start": start, "note": note, "source": source,
                    "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    save(entries)
    return entries


def remove(fpl_id: int, gw_from: int, gw_to: int) -> list[dict]:
    entries = [e for e in load()
               if not (e.get("fpl_id") == fpl_id and e.get("gw_from") == gw_from and e.get("gw_to") == gw_to)]
    save(entries)
    return entries


def prune(before_gw: int) -> list[dict]:
    """Drop entries whose range ended before `before_gw`."""
    entries = [e for e in load() if int(e.get("gw_to") or 0) >= before_gw]
    save(entries)
    return entries


def for_rows(df: pl.DataFrame, entries: list[dict] | None = None) -> pl.DataFrame:
    """(fpl_id, gw) -> availability/start overrides for the rows of `df`."""
    news = frame(entries)
    out_schema = {"fpl_id": pl.Int32, "gw": pl.Int32, "_n_avail": pl.Float64, "_n_start": pl.Float64}
    if news.is_empty() or df.is_empty():
        return pl.DataFrame(schema=out_schema)
    keys = df.select(pl.col("fpl_id").cast(pl.Int32), pl.col("gw").cast(pl.Int32)).unique()
    return (
        keys.join(news, on="fpl_id", how="inner")
        .filter((pl.col("gw") >= pl.col("gw_from")) & (pl.col("gw") <= pl.col("gw_to")))
        .sort("updated_at").unique(["fpl_id", "gw"], keep="last")
        .select("fpl_id", "gw", pl.col("availability").alias("_n_avail"), pl.col("start").alias("_n_start"))
        .cast(out_schema)
    )


def apply(df: pl.DataFrame, entries: list[dict] | None = None) -> pl.DataFrame:
    """Override availability and starting for rows with team news.

    `df` is the per-fixture frame `league.expected_points` builds from the
    minutes model (availability, start_rate, mins_per_match, xmins, p60,
    p_play, gw). A given `availability` replaces FPL's; a given `start`
    replaces the history-based start rate and sets the minutes a player is
    expected to play when available to start x TEAM_NEWS_START_MINUTES +
    (1 - start) x TEAM_NEWS_BENCH_MINUTES. xmins, p60 and p_play are then
    recomputed with the minutes model's own formulas, and p_start_override
    carries P(start | rated) to the rating model. Rows without news are
    returned unchanged (p_start_override null).
    """
    if df.is_empty() or "gw" not in df.columns:
        return df.with_columns(pl.lit(None, pl.Float64).alias("p_start_override"))
    news = for_rows(df, entries)
    if news.is_empty():
        return df.with_columns(pl.lit(None, pl.Float64).alias("p_start_override"))
    dtypes = {"fpl_id": df.schema["fpl_id"], "gw": df.schema["gw"]}
    out = df.join(news.cast(dtypes), on=["fpl_id", "gw"], how="left")
    has = pl.col("_n_avail").is_not_null() | pl.col("_n_start").is_not_null()
    avail = pl.coalesce(pl.col("_n_avail"), pl.col("availability"))
    start = pl.coalesce(pl.col("_n_start"), pl.col("start_rate"))
    mins = (pl.when(pl.col("_n_start").is_not_null())
            .then(pl.col("_n_start") * TEAM_NEWS_START_MINUTES
                  + (1.0 - pl.col("_n_start")) * TEAM_NEWS_BENCH_MINUTES)
            .otherwise(pl.col("mins_per_match")))
    out = out.with_columns(
        pl.when(has).then(avail).otherwise(pl.col("availability")).alias("availability"),
        pl.when(has).then(start).otherwise(pl.col("start_rate")).alias("start_rate"),
        pl.when(has).then(mins).otherwise(pl.col("mins_per_match")).alias("mins_per_match"),
        has.alias("_has"),
    ).with_columns(
        pl.when(pl.col("_has")).then(pl.col("availability") * pl.col("mins_per_match").clip(0.0, 90.0))
        .otherwise(pl.col("xmins")).alias("xmins"),
        pl.when(pl.col("_has")).then(pl.col("availability") * pl.col("start_rate") * START_REACHES_60)
        .otherwise(pl.col("p60")).alias("p60"),
    ).with_columns(
        pl.when(pl.col("_has")).then(pl.max_horizontal(
            pl.col("p60"),
            pl.col("availability") * (pl.col("mins_per_match") / BENCH_CERTAIN).clip(0.0, 1.0),
        )).otherwise(pl.col("p_play")).alias("p_play"),
    ).with_columns(
        # P(60+ | rated): only when a start probability was given; an
        # availability-only entry leaves the player's own start history.
        pl.when(pl.col("_n_start").is_not_null() & (pl.col("p_play") > 0))
        .then((pl.col("p60") / pl.col("p_play")).clip(0.0, 1.0))
        .otherwise(None).alias("p_start_override"),
    )
    return out.drop("_n_avail", "_n_start", "_has")


def import_file(path: str, board: pl.DataFrame | None = None) -> dict:
    """Import researched news: a JSON list of {player, team?, gw_from, gw_to?,
    availability?, start?, note?, source?}. Names resolve like the returns
    importer (web name, then full name, then a unique substring), narrowed by
    `team` when given; misses are reported, never guessed."""
    from . import queries

    board = queries.player_board() if board is None else board
    rows = json.loads(open(path).read())
    added, missed = 0, []
    for r in rows:
        name = str(r.get("player") or "").strip()
        cand = board
        if r.get("team"):
            t = str(r["team"]).casefold()
            narrowed = board.filter(pl.col("team_name").str.to_lowercase().str.contains(t, literal=True))
            cand = narrowed if not narrowed.is_empty() else board
        key = name.casefold()
        hit = cand.filter(pl.col("web_name").str.to_lowercase() == key)
        if hit.height != 1:
            hit = cand.filter(pl.col("full_name").str.to_lowercase() == key)
        if hit.height != 1:
            hit = cand.filter(pl.col("web_name").str.to_lowercase().str.contains(key, literal=True)
                              | pl.col("full_name").str.to_lowercase().str.contains(key, literal=True))
        if hit.height != 1 or r.get("gw_from") is None:
            missed.append(name if hit.height <= 1 else f"{name} (matches {hit.height})")
            continue
        upsert(int(hit["fpl_id"][0]), int(r["gw_from"]), r.get("gw_to"), r.get("availability"),
               r.get("start"), r.get("note") or "", r.get("source") or "")
        added += 1
    return {"added": added, "missed": missed, "entries": len(load())}


def main(argv: list[str] | None = None) -> None:
    """`flive-team-news <json>`: import researched team news."""
    import argparse

    ap = argparse.ArgumentParser(description="Import team-news overrides (availability / start).")
    ap.add_argument("path")
    print(json.dumps(import_file(ap.parse_args(argv).path), indent=2))
