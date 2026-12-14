"""Per-match FPL history: one row per player per fixture played this season.

    uv run flive-backfill              # every player with minutes
    uv run flive-backfill --ids 1 2 3  # a quick subset

The live snapshots only reach back to when the ingest daemon started. FPL's
`element-summary/{id}/` carries every match a player has played, which is what
the backtest needs to rebuild a past gameweek's view. It is one request per
player, so the backfill walks the game sequentially with a pause between calls:
the API is unofficial and ~700 requests fired at once is how an IP gets banned.

The table is append-only. A re-run or a refresh writes duplicates, and
`matches()` keeps the latest capture per (fpl_id, fixture_id).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from datetime import datetime

import polars as pl

from . import parse, store
from .clients import FPL
from .parse import _f, _i, _ts

log = logging.getLogger("flive.history")

# Pause between element-summary calls. Sequential and slow on purpose.
PAUSE = 0.4
# Rows held in memory before a parquet part is written. Keeps file count low
# without losing much if the run is interrupted.
BATCH_PLAYERS = 100

_INT_COLS = (
    "minutes", "starts", "total_points", "goals_scored", "assists", "bps",
    "defensive_contribution", "tackles", "recoveries",
    "clearances_blocks_interceptions", "saves", "clean_sheets",
    "goals_conceded", "yellow_cards", "red_cards", "own_goals",
    "penalties_missed", "penalties_saved",
)
_FLOAT_COLS = (
    "influence", "creativity", "threat", "ict_index", "expected_goals",
    "expected_assists", "expected_goals_conceded",
)


def parse_history(
    payload: dict,
    team_id: int | None,
    sides: dict[int, tuple[int, int]] | None = None,
    captured_at: datetime | None = None,
) -> list[dict]:
    """Flatten an element-summary payload into `player_matches` rows.

    `team_id` is the player's current club. A player who moved mid-season
    played earlier matches for someone else, so when `sides` (fixture_id ->
    (home, away) from the schedule) is given, the club is read off the fixture
    and `team_id` is only the fallback. Rows with 0 minutes (on the bench, or
    not in the squad) are dropped: the table holds matches played.
    """
    captured_at = captured_at or store.now()
    sides = sides or {}
    out = []
    for h in payload.get("history") or []:
        minutes = _i(h.get("minutes")) or 0
        if minutes <= 0:
            continue
        home = bool(h.get("was_home"))
        hs, as_ = _i(h.get("team_h_score")), _i(h.get("team_a_score"))
        fid = _i(h.get("fixture"))
        club = team_id
        if fid in sides:
            club = sides[fid][0] if home else sides[fid][1]
        row = {
            "captured_at": captured_at,
            "gw": _i(h.get("round")),
            "fixture_id": fid,
            "fpl_id": _i(h.get("element")),
            "team_id": club,
            "opponent_team": _i(h.get("opponent_team")),
            "was_home": home,
            "kickoff_time": _ts(h.get("kickoff_time")),
            "team_score": hs if home else as_,
            "opp_score": as_ if home else hs,
        }
        row.update({c: _i(h.get(c)) for c in _INT_COLS})
        row.update({c: _f(h.get(c)) for c in _FLOAT_COLS})
        out.append(row)
    return out


def matches() -> pl.DataFrame:
    """Every match played, latest capture per (fpl_id, fixture_id)."""
    return (
        store.scan("player_matches")
        .sort("captured_at")
        .unique(subset=["fpl_id", "fixture_id"], keep="last")
        .sort(["fpl_id", "kickoff_time"])
        .collect()
    )


def _sides(schedule: list[dict]) -> dict[int, tuple[int, int]]:
    return {
        fx["id"]: (fx.get("team_h"), fx.get("team_a"))
        for fx in schedule
        if fx.get("id") is not None
    }


async def _fetch(
    fpl: FPL,
    ids: list[int],
    clubs: dict[int, int | None],
    sides: dict[int, tuple[int, int]],
    gws: set[int],
) -> int:
    """Walk `ids` one at a time, writing rows for `gws` only. Returns rows written."""
    written, buf, failed = 0, [], []
    t0 = time.monotonic()
    for n, pid in enumerate(ids, 1):
        try:
            payload = await fpl.element_summary(pid)
            rows = parse_history(payload, clubs.get(pid), sides)
            rows = [r for r in rows if r["gw"] in gws]
            buf.extend(rows)
        except Exception as exc:  # one bad player must not sink the run
            failed.append(pid)
            log.warning("element-summary %d failed: %s", pid, exc)
        if n % BATCH_PLAYERS == 0 or n == len(ids):
            store.write("player_matches", store.conform("player_matches", buf))
            written += len(buf)
            buf = []
            log.info(
                "%d/%d players, %d rows, %.0fs", n, len(ids), written, time.monotonic() - t0
            )
        if n < len(ids):
            await asyncio.sleep(PAUSE)
    if failed:
        log.warning("%d players failed: %s", len(failed), failed[:20])
    return written


async def backfill(only_ids: list[int] | None = None, fpl: FPL | None = None) -> int:
    """Whole-season history for every player with minutes (or just `only_ids`)."""
    own = fpl is None
    fpl = fpl or FPL()
    try:
        bootstrap = await fpl.bootstrap()
        clubs = {pid: m["team_id"] for pid, m in parse.player_meta(bootstrap).items()}
        if only_ids:
            ids = list(only_ids)
        else:
            # A player with no season minutes has no history rows; skip the call.
            ids = [
                el["id"] for el in bootstrap.get("elements", [])
                if (_i(el.get("minutes")) or 0) > 0
            ]
        sides = _sides(await fpl.schedule())
        # Only settled gameweeks. A match in progress would be stored half-done,
        # and its gameweek would then look already stored to the ingest hook,
        # which would never come back for the final numbers.
        gws = settled_gws(bootstrap)
        log.info("backfilling %d players, gw<=%s", len(ids), max(gws, default=None))
        return await _fetch(fpl, ids, clubs, sides, gws)
    finally:
        if own:
            await fpl.aclose()


async def refresh(gw: int, fpl: FPL | None = None) -> int:
    """Add one finished gameweek: only players the live feed shows with minutes."""
    own = fpl is None
    fpl = fpl or FPL()
    try:
        live = await fpl.live(gw)
        ids = [
            el["id"] for el in live.get("elements", [])
            if (_i((el.get("stats") or {}).get("minutes")) or 0) > 0
        ]
        bootstrap = await fpl.bootstrap()
        clubs = {pid: m["team_id"] for pid, m in parse.player_meta(bootstrap).items()}
        sides = _sides(await fpl.fixtures(gw))
        log.info("gw%d refresh: %d players", gw, len(ids))
        return await _fetch(fpl, ids, clubs, sides, {gw})
    finally:
        if own:
            await fpl.aclose()


def settled_gws(bootstrap: dict) -> set[int]:
    """Gameweeks FPL has finished and data-checked: their numbers no longer move."""
    return {
        ev["id"] for ev in bootstrap.get("events", [])
        if ev.get("finished") and ev.get("data_checked")
    }


def finished_gw(bootstrap: dict) -> int | None:
    """The latest settled gameweek."""
    return max(settled_gws(bootstrap), default=None)


def stored_gws() -> set[int]:
    df = store.scan("player_matches").select("gw").unique().collect()
    return {g for g in df["gw"].to_list() if g is not None}


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill per-match FPL history.")
    ap.add_argument("--ids", type=int, nargs="+", help="only these fpl ids")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    t0 = time.monotonic()
    n = asyncio.run(backfill(args.ids))
    print(f"wrote {n} player_matches rows in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    main()
