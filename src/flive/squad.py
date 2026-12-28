"""My Team: the user's own squad, its best eleven, and the swaps worth making.

Everything here is built on `queries.league_projections`, so it inherits that
model's caveats in full: a projection built mostly on priors is an ordering
rather than a number, and the best eleven it picks is only as good as that
ordering.

The selection logic is kept apart from the data access. `aggregate`, `best_xi`
and `suggest` take DataFrames and touch nothing else, so they can be tested on
synthetic frames; `squad_projection` and `transfer_suggestions` are the thin
wrappers that fetch the real projection first.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import polars as pl

from . import queries, store
from .config import CAPTAIN_MULTIPLIER_TIERS, CAPTAIN_NEAR_THRESHOLD_M

# --- Squad shape ---------------------------------------------------------------
# [ASSUMPTION] BeManager's squad rules are not documented anywhere this app can
# read. The size is FPL's fifteen. There is deliberately no per-position quota:
# the league does not cap how many of a position a squad holds, so any mix is
# valid as long as `best_xi` can field a legal eleven from it.
SQUAD_SIZE = 15
# [ASSUMPTION] Also FPL's. `transfer_suggestions` takes it as a parameter, so
# this is only the default.
MAX_PER_CLUB = 3

# [ASSUMPTION] Formation rules for the starting eleven, as (min, max) per
# position. FPL's again: one keeper, at least three defenders and one forward.
XI_SIZE = 11
XI_LIMITS: dict[str, tuple[int, int]] = {
    "GKP": (1, 1),
    "DEF": (3, 5),
    "MID": (2, 5),
    "FWD": (1, 3),
}
POSITIONS = ["GKP", "DEF", "MID", "FWD"]

# Prices are Mister market values in €M (whole euros divided by a million), so
# a sum of two of them is not always exact in floating point, and an exact
# comparison could refuse a swap that costs precisely the money available.
_PRICE_EPS = 1e-6


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
#
# The squad is current state, not a time series, so it does not go through
# `store.write`: that is append-only by design and would need a schema entry in
# store.SCHEMAS. Instead it is one small parquet file under the same data
# directory, rewritten whole on every save. The directory is resolved at call
# time from `store.DATA_DIR` so it follows FLIVE_DATA_DIR exactly as the store
# does.

SQUAD_SCHEMA: dict[str, pl.DataType] = {
    "saved_at": store.TS,
    "slot": pl.Int32,    # the order the user entered them in
    "fpl_id": pl.Int32,
}


def squad_path() -> Path:
    return store.DATA_DIR / "my_squad" / "squad.parquet"


def save_squad(fpl_ids: list[int]) -> Path:
    """Replace the saved squad with these players, in this order.

    Duplicates are dropped, keeping the first. A squad longer than SQUAD_SIZE
    is refused rather than truncated, since which players to lose is not this
    function's call. A shorter one is allowed: a squad being built up is still
    worth saving.
    """
    ids: list[int] = list(dict.fromkeys(int(i) for i in fpl_ids))
    if len(ids) > SQUAD_SIZE:
        raise ValueError(f"a squad has at most {SQUAD_SIZE} players, got {len(ids)}")
    path = squad_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    saved_at = store.now()
    df = pl.DataFrame(
        {"saved_at": [saved_at] * len(ids), "slot": list(range(len(ids))), "fpl_id": ids},
        schema=SQUAD_SCHEMA,
    )
    # Write then rename, so the Streamlit process never reads a half-written
    # file if it happens to load the squad mid-save.
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(path)
    return path


def bank_path() -> Path:
    return squad_path().with_name("bank.json")


def save_bank(money_m: float) -> None:
    """Remember the user's Mister balance (€M) between sessions."""
    import json

    path = bank_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"money_m": float(money_m), "saved_at": store.now().isoformat()}))


def load_bank() -> float:
    import json

    try:
        return float(json.loads(bank_path().read_text())["money_m"])
    except Exception:
        return 0.0


def lineup_path() -> Path:
    return squad_path().with_name("lineup.json")


def save_lineup(starters: list[int], captain: int | None) -> None:
    """Remember the user's own eleven and captain for the saved squad."""
    import json

    path = lineup_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "starters": [int(i) for i in dict.fromkeys(starters)],
        "captain": None if captain is None else int(captain),
        "saved_at": store.now().isoformat(),
    }))


def load_lineup() -> dict:
    """{'starters': [...], 'captain': id | None}, or empty values if none saved."""
    import json

    try:
        d = json.loads(lineup_path().read_text())
        return {"starters": [int(i) for i in d.get("starters", [])],
                "captain": None if d.get("captain") is None else int(d["captain"])}
    except Exception:
        return {"starters": [], "captain": None}


def clear_lineup() -> None:
    lineup_path().unlink(missing_ok=True)


def load_squad() -> list[int]:
    """The saved squad's fpl_ids in slot order, or [] if none has been saved."""
    path = squad_path()
    if not path.exists():
        return []
    try:
        df = pl.read_parquet(path)
    except Exception:
        return []
    return df.sort("slot")["fpl_id"].cast(pl.Int64).to_list()


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def _club_col(df: pl.DataFrame) -> str:
    # team_id is the stable key; team_name is a fallback for frames without it.
    return "team_id" if "team_id" in df.columns else "team_name"


def _mister_positions(frame: pl.DataFrame) -> pl.DataFrame:
    """`position` as Mister lists the player, falling back to FPL's.

    Formations, the XI and like-for-like transfers are Mister's rules, so they
    have to use Mister's positions. The two disagree for dozens of players —
    the user's own squad is three forwards on Mister and none on FPL, which
    made the XI unbuildable — and Mister's is the one the league plays by.
    """
    try:
        from . import mister

        listed = mister.latest_values().select(
            "fpl_id", pl.col("position").alias("_mister_pos")
        ).filter(pl.col("_mister_pos").is_not_null())
    except Exception:
        return frame
    if listed.is_empty() or "fpl_id" not in frame.columns:
        return frame
    return (
        frame.join(listed, on="fpl_id", how="left")
        .with_columns(pl.coalesce("_mister_pos", "position").alias("position"))
        .drop("_mister_pos")
    )


def aggregate(proj: pl.DataFrame) -> pl.DataFrame:
    """Collapse per-fixture projection rows to one row per player.

    Mirrors the Projection tab: xp sums across the range, rating_mu and xmins
    average (they are per match), and p_excellent / p_negative become the
    chance of at least one such return, 1 - prod(1 - p), which is neither the
    sum nor the mean.

    Columns: fpl_id, web_name, team_id (if present), team_name, position,
    price (Mister value, €M; null when Mister does not list him), owner (when
    present), fixtures, xmins, rating_mu, p_excellent, p_negative, xp.
    """
    if proj.is_empty():
        return pl.DataFrame()
    proj = _mister_positions(proj)
    meta = [c for c in ("web_name", "team_id", "team_name", "position", "price", "owner", "clause_m",
                        "value_trend")
            if c in proj.columns]
    return (
        proj.group_by("fpl_id")
        .agg(
            *[pl.col(c).first() for c in meta],
            pl.len().cast(pl.Int32).alias("fixtures"),
            pl.col("xmins").mean().alias("xmins"),
            *([pl.col("p_start").mean().alias("p_start")] if "p_start" in proj.columns else []),
            pl.col("rating_mu").mean().alias("rating_mu"),
            (1.0 - (1.0 - pl.col("p_excellent")).product()).alias("p_excellent"),
            (1.0 - (1.0 - pl.col("p_negative")).product()).alias("p_negative"),
            pl.col("xp").sum().alias("xp"),
        )
        .sort("xp", descending=True, nulls_last=True)
    )


def squad_projection(
    fpl_ids: list[int], gws: list[int] | None, proj: pl.DataFrame | None = None
) -> pl.DataFrame:
    """The squad's projection over `gws`, one row per player.

    Columns as `aggregate`. A player with no fixture in the range (a blank)
    has no projection rows at all, so he is filled in from the player board
    with fixtures = 0 and xp = 0 rather than silently vanishing from the squad.
    A player id the board does not know is dropped.

    Pass `proj` — `league_projections(gws)` already fetched — to reuse it; the
    projection is the expensive part and a UI usually holds a cached copy.
    """
    ids = [int(i) for i in fpl_ids]
    if not ids:
        return pl.DataFrame()
    if proj is None:
        proj = queries.league_projections(gws)
    agg = aggregate(proj.filter(pl.col("fpl_id").is_in(ids))) if not proj.is_empty() else pl.DataFrame()

    have = set(agg["fpl_id"].to_list()) if not agg.is_empty() else set()
    missing = [i for i in ids if i not in have]
    if missing:
        board = queries.player_board()
        if not board.is_empty():
            blanks = board.filter(pl.col("fpl_id").is_in(missing)).select(
                "fpl_id", "web_name", "team_id", "team_name", "position", "price",
                *[c for c in ("owner", "clause_m", "value_trend") if c in board.columns],
                pl.lit(0, pl.Int32).alias("fixtures"),
                pl.lit(0.0).alias("xmins"),
                pl.lit(None, pl.Float64).alias("rating_mu"),
                pl.lit(0.0).alias("p_excellent"),
                pl.lit(0.0).alias("p_negative"),
                pl.lit(0.0).alias("xp"),
            )
            agg = blanks if agg.is_empty() else pl.concat([agg, blanks], how="diagonal_relaxed")
    if agg.is_empty():
        return agg
    return agg.sort("xp", descending=True, nulls_last=True)


def squad_problems(proj: pl.DataFrame, max_per_club: int = MAX_PER_CLUB) -> list[str]:
    """Ways an aggregated squad breaks the assumed shape rules, for the UI.

    Empty list means valid. Advisory only: nothing else here refuses to work
    on a squad that fails these.
    """
    problems: list[str] = []
    n = proj.height
    # Only an oversized squad is flagged: Mister's size rule is unknown, and a
    # 12-man Mister squad is legal there, so "expected 15" was noise.
    if n > SQUAD_SIZE:
        problems.append(f"{n} players, more than {SQUAD_SIZE}")
    if proj.is_empty():
        return problems
    club = _club_col(proj)
    name = "team_name" if "team_name" in proj.columns else club
    over = (
        proj.group_by(club).agg(pl.len().alias("n"), pl.col(name).first().alias("name"))
        .filter(pl.col("n") > max_per_club)
    )
    for row in over.iter_rows(named=True):
        problems.append(f"{row['n']} players from {row['name']}, limit {max_per_club}")
    return problems


# ---------------------------------------------------------------------------
# Captaincy
# ---------------------------------------------------------------------------

def captain_multiplier(value_m: float | None) -> float:
    """The captain multiplier a player of this Mister value (€M) would get.

    CAPTAIN_MULTIPLIER_TIERS: < €5M x3, €5M to < €10M x2, ≥ €10M x1.5. A null
    (or NaN) value is assumed to be the lowest multiplier — the cautious
    guess; `captain_notes` flags it.
    """
    lowest = min(m for _, m in CAPTAIN_MULTIPLIER_TIERS)
    if value_m is None or value_m != value_m:
        return lowest
    for upper, mult in CAPTAIN_MULTIPLIER_TIERS:
        if value_m < upper:
            return mult
    return lowest


_captain_multiplier = captain_multiplier  # best_xi's parameter shadows the name


def captain_multiplier_expr(price: str = "price") -> pl.Expr:
    """`captain_multiplier` as a Polars expression over a €M column."""
    lowest = min(m for _, m in CAPTAIN_MULTIPLIER_TIERS)
    v = pl.col(price).cast(pl.Float64)
    expr = pl.when(v.is_null() | v.is_nan()).then(pl.lit(lowest))
    for upper, mult in CAPTAIN_MULTIPLIER_TIERS:
        expr = expr.when(v < upper).then(pl.lit(mult))
    return expr.otherwise(pl.lit(lowest)).cast(pl.Float64)


def captain_notes(value_m: float | None, trend: int | None = None,
                  margin: float = CAPTAIN_NEAR_THRESHOLD_M) -> list[str]:
    """Caveats on a captain's multiplier: no value on file, or a value within
    `margin` €M of a tier boundary and moving toward it (Mister's `value_trend`:
    +1 rising, -1 falling), so the multiplier may change before the deadline.
    """
    if value_m is None or value_m != value_m:
        return ["no Mister value on file — assumed the lowest multiplier "
                f"(×{captain_multiplier(None):g})"]
    notes = []
    now = captain_multiplier(value_m)
    for upper, _ in CAPTAIN_MULTIPLIER_TIERS:
        if upper == float("inf"):
            continue
        gap = value_m - upper
        if 0 < -gap <= margin and (trend or 0) > 0:
            notes.append(
                f"€{value_m:.2f}M and rising, €{-gap:.2f}M under €{upper:g}M — "
                f"×{now:g} may drop to ×{captain_multiplier(upper):g}"
            )
        elif 0 <= gap <= margin and (trend or 0) < 0:
            notes.append(
                f"€{value_m:.2f}M and falling, €{gap:.2f}M over €{upper:g}M — "
                f"×{now:g} may rise to ×{captain_multiplier(upper - 1e-9):g}"
            )
    return notes


def _crossed_multiplier(value_m: float | None, trend: int | None,
                        margin: float = CAPTAIN_NEAR_THRESHOLD_M) -> float | None:
    """The multiplier a player would get if his value crossed the nearest tier
    line it is heading toward, or None when he is not near one."""
    if value_m is None or value_m != value_m:
        return None
    for upper, _ in CAPTAIN_MULTIPLIER_TIERS:
        if upper == float("inf"):
            continue
        gap = value_m - upper
        if 0 < -gap <= margin and (trend or 0) > 0:
            return captain_multiplier(upper)
        if 0 <= gap <= margin and (trend or 0) < 0:
            return captain_multiplier(upper - 1e-9)
    return None


def captain_options(proj: pl.DataFrame) -> pl.DataFrame:
    """Every squad player ranked by what the armband would add.

    `proj` is a squad projection (`squad_projection`/`aggregate`). Adds:
    `multiplier` (from Mister value), `captain_extra` = (multiplier - 1) * xp,
    `notes` (value caveats) and, for a player near a tier line and moving
    toward it, `multiplier_if_crossed` / `extra_if_crossed`. Sorted by
    `captain_extra`, best first.
    """
    if proj.is_empty():
        return proj
    trend = "value_trend" if "value_trend" in proj.columns else None
    rows = []
    for r in proj.iter_rows(named=True):
        value = r.get("price")
        t = r.get(trend) if trend else None
        mult = captain_multiplier(value)
        crossed = _crossed_multiplier(value, t)
        xp = r.get("xp") or 0.0
        rows.append({
            "fpl_id": r["fpl_id"],
            "multiplier": mult,
            "captain_extra": (mult - 1.0) * xp,
            "notes": "; ".join(captain_notes(value, t)),
            "multiplier_if_crossed": crossed,
            "extra_if_crossed": (crossed - 1.0) * xp if crossed is not None else None,
        })
    extra = pl.DataFrame(rows, schema={
        "fpl_id": proj.schema["fpl_id"], "multiplier": pl.Float64, "captain_extra": pl.Float64,
        "notes": pl.Utf8, "multiplier_if_crossed": pl.Float64, "extra_if_crossed": pl.Float64,
    })
    return proj.join(extra, on="fpl_id", how="left").sort("captain_extra", descending=True, nulls_last=True)


# A captain "near-certain to start" for the safe alternative.
SAFE_START = 0.9


def captain_pick(options: pl.DataFrame) -> dict | None:
    """The recommended captain, plus the fallback if his multiplier changes.

    `pick` is the top of `captain_options`. When he sits near a tier line and
    heading for it, `fallback` is whoever would then be best — comparing his
    crossed-over extra against everyone else's — so the advice survives an
    overnight value change. `safe` is the best option among near-certain
    starters (p_start >= SAFE_START) when the pick is not one himself: a
    captain who does not play adds nothing, and expected value alone hides
    that risk. Returns None for an empty squad.
    """
    if options.is_empty():
        return None
    top = options.row(0, named=True)
    out = {"pick": top, "fallback": None}
    if top.get("extra_if_crossed") is not None:
        others = options.slice(1)
        best_other = others.row(0, named=True) if others.height else None
        if best_other is None or top["extra_if_crossed"] >= best_other["captain_extra"]:
            out["fallback"] = {**top, "captain_extra": top["extra_if_crossed"],
                               "multiplier": top["multiplier_if_crossed"], "_same": True}
        else:
            out["fallback"] = {**best_other, "_same": False}
    out["safe"] = _safe_alternative(options, top, exclude=[])
    fb = out["fallback"]
    out["fallback_safe"] = (
        _safe_alternative(options, fb, exclude=[top["fpl_id"]])
        if fb is not None and not fb.get("_same") else None
    )
    return out


def _safe_alternative(options: pl.DataFrame, choice: dict, exclude: list[int]) -> dict | None:
    """Best near-certain starter, offered only when `choice` is not one."""
    if "p_start" not in options.columns or (choice.get("p_start") or 0) >= SAFE_START:
        return None
    sure = options.filter((pl.col("p_start") >= SAFE_START) & ~pl.col("fpl_id").is_in(exclude))
    return sure.row(0, named=True) if sure.height else None


# ---------------------------------------------------------------------------
# Best eleven
# ---------------------------------------------------------------------------

def _formations() -> list[dict[str, int]]:
    """Every outfield split the XI_LIMITS allow, keeper included."""
    out = []
    (gk_lo, gk_hi) = XI_LIMITS["GKP"]
    for gk, d, m, f in product(
        range(gk_lo, gk_hi + 1),
        range(XI_LIMITS["DEF"][0], XI_LIMITS["DEF"][1] + 1),
        range(XI_LIMITS["MID"][0], XI_LIMITS["MID"][1] + 1),
        range(XI_LIMITS["FWD"][0], XI_LIMITS["FWD"][1] + 1),
    ):
        if gk + d + m + f == XI_SIZE:
            out.append({"GKP": gk, "DEF": d, "MID": m, "FWD": f})
    return out


def _best_shape(ranked: pl.DataFrame, value: str) -> tuple[float, dict[str, int]] | None:
    """The best formation and its total of `value`, taking each position's
    top n by `value` (`ranked` must already be sorted by it)."""
    by_pos = {pos: ranked.filter(pl.col("position") == pos)[value] for pos in POSITIONS}
    best: tuple[float, dict[str, int]] | None = None
    for shape in _formations():
        if any(by_pos[p].len() < k for p, k in shape.items()):
            continue
        total = sum(by_pos[p].head(k).sum() for p, k in shape.items())
        # Ties go to the first formation found, which is the most defensive —
        # an arbitrary but deterministic choice.
        if best is None or total > best[0] + 1e-12:
            best = (total, shape)
    return best


def best_xi(proj: pl.DataFrame, captain_multiplier: float | None = None) -> dict:
    """The eleven starters and captain that maximise projected points under
    the formation rules, captain bonus included.

    `proj` is one row per player with at least fpl_id, position and xp — the
    output of `squad_projection` — and `price` (Mister value, €M) for the
    captain rule. Positions do not interact, so for a given formation the best
    eleven is the top n of each position by xp, and the best formation is the
    best of those.

    Captaincy (Mister league, user-confirmed 2026-11-28). The captain's points
    are multiplied by a factor that depends on his market value — under €5M
    ×3, €5M to under €10M ×2, €10M and up ×1.5 (CAPTAIN_MULTIPLIER_TIERS; no
    value → ×1.5, flagged). So the best captain is the starter with the most
    *extra* points, (multiplier − 1) × xp, not simply the highest xp: a €4M
    defender on 4 xp (+8) beats a €12M midfielder on 6 xp (+3). The search is
    exact: every squad player is tried as captain with his xp boosted, and the
    eleven re-picked around him, so a cheap ×3 player can earn a start through
    his captaincy alone. The vice is the next-best starter by the same
    measure. `xp` includes the captain's extra.

    Pass `captain_multiplier` to override the tiers with one multiplier for
    everyone (2.0 for FPL-style doubling); the captain is then the top-xp
    starter, as before.

    Bench order. The backup keeper comes first, then outfielders by xp
    descending. That is FPL's layout — the keeper has his own bench slot and
    only ever replaces the keeper — and it keeps the outfield order meaningful
    as an auto-sub priority list. [ASSUMPTION] BeManager's sub rules are not
    known.

    Returns a dict:
        starters      DataFrame, the eleven, ordered GKP, DEF, MID, FWD then xp,
                      with `multiplier` (what he would get as captain) and
                      `captain_extra` ((multiplier − 1) × xp, the same if)
        bench         DataFrame, the rest, ordered as described above
        formation     str, e.g. "4-4-2" (DEF-MID-FWD)
        captain       int | None, fpl_id
        vice_captain  int | None, fpl_id
        captain_multiplier, vice_multiplier   float | None
        captain_bonus float, the captain's extra points (included in xp)
        captain_notes list[str], caveats on the captain's multiplier (no value
                      on file, or near a tier boundary and moving toward it)
        vice_notes    list[str], the same for the vice
        xp            float, the eleven's total, captain bonus included

    Raises ValueError if the squad cannot field any legal eleven.
    """
    if proj.is_empty():
        raise ValueError("empty squad")
    mult = (pl.lit(float(captain_multiplier)) if captain_multiplier is not None
            else captain_multiplier_expr("price") if "price" in proj.columns
            else pl.lit(_captain_multiplier(None)))
    ranked = (
        proj.with_columns(pl.col("xp").fill_null(0.0))
        .with_columns(mult.cast(pl.Float64).alias("multiplier"))
        .with_columns(((pl.col("multiplier") - 1.0) * pl.col("xp")).alias("captain_extra"))
        .sort(["xp", "fpl_id"], descending=[True, False])
    )
    base = _best_shape(ranked, "xp")
    if base is None:
        counts = {p: ranked.filter(pl.col("position") == p).height for p in POSITIONS}
        raise ValueError(f"no legal eleven from this squad: {counts}")

    # Try every player as captain: boost his xp by his extra, re-pick, and keep
    # the eleven only if he is in it. Candidates in order of extra (then xp,
    # then id), so a tie goes to the bigger bonus.
    candidates = ranked.sort(["captain_extra", "xp", "fpl_id"], descending=[True, True, False])
    best: tuple[float, dict[str, int], pl.DataFrame, int] | None = None
    for cid, extra in zip(candidates["fpl_id"].to_list(), candidates["captain_extra"].to_list()):
        boosted = ranked.with_columns(
            (pl.col("xp") + pl.when(pl.col("fpl_id") == cid).then(extra).otherwise(0.0)).alias("_v")
        ).sort(["_v", "fpl_id"], descending=[True, False])
        found = _best_shape(boosted, "_v")
        if found is None:
            continue
        total, shape = found
        xi = pl.concat([boosted.filter(pl.col("position") == p).head(k) for p, k in shape.items()])
        if cid not in xi["fpl_id"].to_list():
            continue
        if best is None or total > best[0] + 1e-12:
            best = (total, shape, xi, cid)
    if best is None:  # only if every candidate is negative and never starts
        total, shape = base
        xi = pl.concat([ranked.filter(pl.col("position") == p).head(k) for p, k in shape.items()])
        captain = None
    else:
        total, shape, xi, captain = best

    pos_order = pl.col("position").replace_strict(
        {p: i for i, p in enumerate(POSITIONS)}, default=len(POSITIONS)
    )
    starters = xi.drop([c for c in ("_v",) if c in xi.columns]).sort(
        [pos_order, pl.col("xp")], descending=[False, True]
    )
    starter_ids = starters["fpl_id"].to_list()
    rest = ranked.filter(~pl.col("fpl_id").is_in(starter_ids))
    bench = pl.concat([
        rest.filter(pl.col("position") == "GKP"),
        rest.filter(pl.col("position") != "GKP"),
    ])

    def row(fid):
        return starters.filter(pl.col("fpl_id") == fid).row(0, named=True) if fid is not None else None

    others = starters.filter(pl.col("fpl_id") != captain).sort(
        ["captain_extra", "xp", "fpl_id"], descending=[True, True, False]
    )
    vice = others["fpl_id"][0] if others.height else None
    cap_row, vice_row = row(captain), row(vice)

    def notes(r):
        if r is None or captain_multiplier is not None:
            return []
        return captain_notes(r.get("price"), r.get("value_trend"))

    return {
        "starters": starters,
        "bench": bench,
        "formation": f"{shape['DEF']}-{shape['MID']}-{shape['FWD']}",
        "captain": captain,
        "vice_captain": vice,
        "captain_multiplier": cap_row["multiplier"] if cap_row else None,
        "vice_multiplier": vice_row["multiplier"] if vice_row else None,
        "captain_bonus": float(cap_row["captain_extra"]) if cap_row else 0.0,
        "captain_notes": notes(cap_row),
        "vice_notes": notes(vice_row),
        "xp": float(total),
    }


def formations() -> list[str]:
    """Every legal formation as 'DEF-MID-FWD', most defensive first."""
    return [f"{s['DEF']}-{s['MID']}-{s['FWD']}" for s in _formations()]


def lineup_problems(proj: pl.DataFrame, starters: list[int],
                    formation: str | None = None) -> list[str]:
    """Why these starters aren't a legal eleven (in `formation`, if given); [] if they are."""
    ids = list(dict.fromkeys(int(i) for i in starters))
    known = set(proj["fpl_id"].cast(pl.Int64).to_list())
    out = [f"{len([i for i in ids if i not in known])} pick(s) not in the squad"] \
        if any(i not in known for i in ids) else []
    pos = dict(zip(proj["fpl_id"].cast(pl.Int64).to_list(), proj["position"].to_list()))
    have = {p: sum(1 for i in ids if pos.get(i) == p) for p in POSITIONS}
    if formation:
        d, m, f = (int(x) for x in formation.split("-"))
        want = {"GKP": 1, "DEF": d, "MID": m, "FWD": f}
        out += [f"{p}: pick {want[p]} (have {have[p]})" for p in POSITIONS if have[p] != want[p]]
    else:
        if len(ids) != XI_SIZE:
            out.append(f"pick {XI_SIZE} starters (have {len(ids)})")
        out += [f"{p}: {lo}–{hi} allowed (have {have[p]})"
                for p, (lo, hi) in XI_LIMITS.items() if not lo <= have[p] <= hi]
    return out


def fixed_xi(proj: pl.DataFrame, starters: list[int], captain: int | None = None) -> dict:
    """Score the user's own eleven: same dict as `best_xi`, but the starters
    (and, if given, the captain) are the user's, not the search's.

    With no captain (or one not among the starters) the armband goes to the
    starter with the most extra points, as best_xi would pick within this
    eleven. Raises ValueError if the eleven isn't legal.
    """
    problems = lineup_problems(proj, starters)
    if problems:
        raise ValueError("; ".join(problems))
    ids = [int(i) for i in dict.fromkeys(starters)]
    ranked = (
        proj.with_columns(pl.col("xp").fill_null(0.0))
        .with_columns((captain_multiplier_expr("price") if "price" in proj.columns
                       else pl.lit(_captain_multiplier(None))).cast(pl.Float64).alias("multiplier"))
        .with_columns(((pl.col("multiplier") - 1.0) * pl.col("xp")).alias("captain_extra"))
        .sort(["xp", "fpl_id"], descending=[True, False])
    )
    pos_order = pl.col("position").replace_strict(
        {p: i for i, p in enumerate(POSITIONS)}, default=len(POSITIONS))
    starters_df = ranked.filter(pl.col("fpl_id").is_in(ids)).sort(
        [pos_order, pl.col("xp")], descending=[False, True])
    rest = ranked.filter(~pl.col("fpl_id").is_in(ids))
    bench = pl.concat([rest.filter(pl.col("position") == "GKP"),
                       rest.filter(pl.col("position") != "GKP")])
    by_extra = starters_df.sort(["captain_extra", "xp", "fpl_id"], descending=[True, True, False])
    cap = int(captain) if captain is not None and int(captain) in ids else int(by_extra["fpl_id"][0])
    others = by_extra.filter(pl.col("fpl_id") != cap)
    vice = int(others["fpl_id"][0]) if others.height else None

    def row(fid):
        return starters_df.filter(pl.col("fpl_id") == fid).row(0, named=True) if fid is not None else None

    cap_row, vice_row = row(cap), row(vice)
    counts = {p: starters_df.filter(pl.col("position") == p).height for p in POSITIONS}
    bonus = float(cap_row["captain_extra"])
    return {
        "starters": starters_df,
        "bench": bench,
        "formation": f"{counts['DEF']}-{counts['MID']}-{counts['FWD']}",
        "captain": cap,
        "vice_captain": vice,
        "captain_multiplier": cap_row["multiplier"],
        "vice_multiplier": vice_row["multiplier"] if vice_row else None,
        "captain_bonus": bonus,
        "captain_notes": captain_notes(cap_row.get("price"), cap_row.get("value_trend")),
        "vice_notes": captain_notes(vice_row.get("price"), vice_row.get("value_trend")) if vice_row else [],
        "xp": float(starters_df["xp"].sum()) + bonus,
    }


# ---------------------------------------------------------------------------
# Transfers
# ---------------------------------------------------------------------------

SUGGESTION_COLUMNS = [
    "out_id", "out_name", "out_team", "position", "out_price", "out_xp",
    "in_id", "in_name", "in_team", "in_price", "in_owner", "in_cost", "in_xp",
    "xp_gain", "bank_after",
]


def suggest(
    squad: pl.DataFrame,
    pool: pl.DataFrame,
    budget_in_bank: float,
    max_per_club: int = MAX_PER_CLUB,
    n: int = 10,
) -> pl.DataFrame:
    """Best single like-for-like swaps, from aggregated frames.

    `squad` and `pool` are both shaped like `aggregate`'s output; players in
    the squad are removed from the pool. Money is in €M of Mister market
    value: `budget_in_bank` is the user's Mister balance and `price` each
    player's value. A swap is kept when it is the same position, the incoming
    price is within bank + outgoing price, the incoming player's club stays
    within `max_per_club` after the outgoing player leaves, and it gains xp.
    Ranked by xp gain, top `n`.

    A player with no Mister value (null `price`) is never suggested in, and a
    squad player with none is never suggested out: either would need a price
    this app does not have, and treating it as 0 would make him look free.

    What the incoming player costs (`in_cost`) is his market value when he is
    free, and his release clause (`clause_m`) when another manager owns him:
    on Mister an owned player can only be taken by paying the clause. An owned
    player with no clause on file is skipped rather than guessed at.

    [ASSUMPTION] The outgoing player is sold at his current market value.
    """
    if squad.is_empty() or pool.is_empty():
        return pl.DataFrame(schema={
            c: pl.Utf8 if c in ("out_name", "out_team", "position", "in_name", "in_team", "in_owner")
            else pl.Int32 if c in ("out_id", "in_id") else pl.Float64
            for c in SUGGESTION_COLUMNS
        })
    club = _club_col(squad)
    name_col = "team_name" if "team_name" in squad.columns else club

    club_counts = squad.group_by(club).agg(pl.len().alias("club_n"))
    outs = squad.select(
        pl.col("fpl_id").alias("out_id"),
        pl.col("web_name").alias("out_name"),
        pl.col(club).alias("out_club"),
        pl.col(name_col).alias("out_team"),
        "position",
        pl.col("price").alias("out_price"),
        pl.col("xp").fill_null(0.0).alias("out_xp"),
    ).filter(pl.col("out_price").is_not_null())
    ins = (
        pool.filter(~pl.col("fpl_id").is_in(squad["fpl_id"].to_list())
                    & pl.col("price").is_not_null())
        .with_columns(
            (pl.col("owner") if "owner" in pool.columns else pl.lit(None, pl.Utf8)).alias("_owner"),
            (pl.col("clause_m") if "clause_m" in pool.columns else pl.lit(None, pl.Float64)).alias("_clause"),
        )
        .with_columns(
            pl.when(pl.col("_owner").is_null()).then(pl.col("price"))
            .otherwise(pl.col("_clause")).alias("_cost")
        )
        .filter(pl.col("_cost").is_not_null())
        .join(club_counts, on=club, how="left")
        .select(
            pl.col("fpl_id").alias("in_id"),
            pl.col("web_name").alias("in_name"),
            pl.col(club).alias("in_club"),
            pl.col(name_col).alias("in_team"),
            "position",
            pl.col("price").alias("in_price"),
            pl.col("_owner").alias("in_owner"),
            pl.col("_cost").alias("in_cost"),
            pl.col("xp").fill_null(0.0).alias("in_xp"),
            pl.col("club_n").fill_null(0),
        )
    )
    # The club count after the swap: the incoming club's current count, plus
    # one for him, minus one if the outgoing player was from the same club.
    after = pl.col("club_n") + 1 - (pl.col("out_club") == pl.col("in_club")).cast(pl.Int64)
    return (
        outs.join(ins, on="position", how="inner")
        .filter(
            (pl.col("in_cost") <= budget_in_bank + pl.col("out_price") + _PRICE_EPS)
            & (after <= max_per_club)
        )
        .with_columns(
            (pl.col("in_xp") - pl.col("out_xp")).alias("xp_gain"),
            (budget_in_bank + pl.col("out_price") - pl.col("in_cost")).alias("bank_after"),
        )
        .filter(pl.col("xp_gain") > 0)
        .sort(["xp_gain", "bank_after"], descending=[True, True])
        .head(n)
        .select(SUGGESTION_COLUMNS)
    )


def transfer_suggestions(
    squad_ids: list[int],
    gws: list[int] | None,
    budget_in_bank: float,
    max_per_club: int = MAX_PER_CLUB,
    n: int = 10,
    proj: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Best single swaps for the squad over `gws`, ranked by xp gain.

    Columns: out_id, out_name, out_team, position, out_price, out_xp, in_id,
    in_name, in_team, in_price, in_owner, in_cost, in_xp, xp_gain, bank_after
    (money in €M). See `suggest` for
    the rules. Squad players with a blank in the range still count (xp 0),
    so they show up as the obvious outs they are.
    """
    # Fetched once and shared: before, this built the league projection twice.
    if proj is None:
        proj = queries.league_projections(gws)
    squad = squad_projection(squad_ids, gws, proj=proj)
    pool = aggregate(proj) if not proj.is_empty() else pl.DataFrame()
    return suggest(squad, pool, budget_in_bank, max_per_club=max_per_club, n=n)
