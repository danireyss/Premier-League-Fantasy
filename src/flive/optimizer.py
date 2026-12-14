"""Team optimizer: which buys raise the user's best legal eleven the most.

"How can I fix my team right now?" is answered by scoring every affordable
target by how much it raises `squad.best_xi` — captain bonus included, Mister
positions — over a range of gameweeks, then picking buys greedily within the
money available, and comparing combinations that keep money back.

Cost of a target (Mister rules, CLAUDE.md):
  * owned by another manager → his release clause (`clause_m`);
  * free → his market value (`price`), but only when he is on today's daily
    market. That market is not captured, so free players enter only through
    `extra_candidates` (the user ticks who is on it).

Speed. `best_xi` re-picks the eleven around every possible captain with
Polars, ~15 ms a call; the search needs hundreds of calls. `_xi_value` is the
same computation (same formations, tie-breaks and captain rule) in plain
Python on a handful of tuples, and returns only the total. The search ranks
with it; every number the optimizer *reports* — base, each plan step, each
alternative, the final eleven — is recomputed with the real `best_xi`, so the
reported gains are exactly best_xi(after) − best_xi(before).

[ASSUMPTION] Buying adds a player without selling anyone: Mister's sale rules,
squad-size limit and per-club limit are unknown, so none is enforced. Squad
players who drop out of the eleven are listed as "consider selling" only.
"""

from __future__ import annotations

from itertools import combinations

import polars as pl

from . import squad as sq

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Fast best-XI total
# ---------------------------------------------------------------------------

_SHAPES = [tuple(f[p] for p in sq.POSITIONS) for f in sq._formations()]
_POS_INDEX = {p: i for i, p in enumerate(sq.POSITIONS)}


def _tuples(frame: pl.DataFrame) -> dict[int, tuple[int, int, float, float]]:
    """fpl_id → (fpl_id, position index, xp, captain multiplier).

    Players whose position is not one of POSITIONS can never start, exactly as
    in best_xi (it filters per position), so they are dropped.
    """
    price = frame["price"].to_list() if "price" in frame.columns else [None] * frame.height
    out = {}
    for fid, pos, xp, p in zip(frame["fpl_id"].to_list(), frame["position"].to_list(),
                               frame["xp"].to_list(), price):
        if pos not in _POS_INDEX:
            continue
        out[int(fid)] = (int(fid), _POS_INDEX[pos], float(xp or 0.0), sq.captain_multiplier(p))
    return out


def _best_shape(lists: list[list[float]]):
    best = None
    for shape in _SHAPES:
        if any(len(lists[i]) < k for i, k in enumerate(shape)):
            continue
        total = sum(sum(lists[i][:k]) for i, k in enumerate(shape))
        if best is None or total > best[0] + _EPS:
            best = (total, shape)
    return best


def _xi_value(players: list[tuple[int, int, float, float]]) -> float:
    """`best_xi(...)["xp"]` for these players, or -inf if no legal eleven.

    Mirrors best_xi: per position, players ordered by (value desc, id asc);
    the first formation wins ties; every player is tried as captain in order of
    (extra desc, xp desc, id asc) with his xp boosted by (multiplier − 1)·xp,
    and kept only if he makes that eleven; strictly better totals win.
    """
    by_pos: list[list[tuple[float, int]]] = [[] for _ in sq.POSITIONS]
    for fid, pos, xp, _ in players:
        by_pos[pos].append((xp, fid))
    for lst in by_pos:
        lst.sort(key=lambda t: (-t[0], t[1]))
    plain = [[v for v, _ in lst] for lst in by_pos]
    base = _best_shape(plain)
    if base is None:
        return float("-inf")

    order = sorted(players, key=lambda t: (-(t[3] - 1.0) * t[2], -t[2], t[0]))
    best = None
    for fid, pos, xp, mult in order:
        extra = (mult - 1.0) * xp
        boosted = sorted((((v + extra) if f == fid else v), f) for v, f in by_pos[pos])
        boosted.sort(key=lambda t: (-t[0], t[1]))
        lists = list(plain)
        lists[pos] = [v for v, _ in boosted]
        found = _best_shape(lists)
        if found is None:
            continue
        total, shape = found
        if fid not in {f for _, f in boosted[:shape[pos]]}:
            continue
        if best is None or total > best + _EPS:
            best = total
    return base[0] if best is None else best


def _real_xi(frame: pl.DataFrame) -> dict | None:
    try:
        return sq.best_xi(frame)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def _candidates(agg: pl.DataFrame, own: set[int], min_xmins: float, include_owned: bool,
                extra_candidates) -> pl.DataFrame:
    """Every buyable target with its cost and how it would be bought."""
    if agg.is_empty():
        return pl.DataFrame()
    pool = agg.filter(~pl.col("fpl_id").is_in(list(own)) & (pl.col("xmins").fill_null(0) >= min_xmins))
    owner = pl.col("owner") if "owner" in pool.columns else pl.lit(None, pl.Utf8)
    clause = pl.col("clause_m") if "clause_m" in pool.columns else pl.lit(None, pl.Float64)
    pool = pool.with_columns(owner.alias("owner"), clause.alias("clause_m"))
    parts = []
    if include_owned:
        parts.append(pool.filter(pl.col("owner").is_not_null() & pl.col("clause_m").is_not_null())
                     .with_columns(pl.col("clause_m").alias("cost"), pl.lit("clause").alias("how")))
    extra = [int(i) for i in (extra_candidates or [])]
    if extra:
        parts.append(pool.filter(pl.col("owner").is_null() & pl.col("price").is_not_null()
                                 & pl.col("fpl_id").is_in(extra))
                     .with_columns(pl.col("price").alias("cost"), pl.lit("market").alias("how")))
    parts = [p for p in parts if p.height]
    if not parts:
        return pl.DataFrame()
    return pl.concat(parts, how="diagonal_relaxed").with_columns(pl.col("cost").cast(pl.Float64))


def optimize(
    ids: list[int],
    gws: list[int] | None,
    budget_m: float,
    proj: pl.DataFrame | None = None,
    max_buys: int = 3,
    min_gain: float = 0.5,
    min_xmins: float = 45,
    reserve_m: float = 0.0,
    include_owned: bool = True,
    extra_candidates: list[int] | None = None,
    n_alternatives: int = 8,
    combo_pool: int = 10,
) -> dict:
    """Best buys for the squad `ids` over `gws` with `budget_m` €M to spend.

    Returns a dict:
        base_xp, base_xi   best_xi of the current squad (base_xi None if the
                           squad cannot field an eleven; base_xp is then -inf)
        singles            DataFrame, every affordable target: fpl_id, web_name,
                           team_name, position, owner, how ("clause"/"market"),
                           cost, xp, xmins, gain (over base), gain_per_m
        plan               DataFrame, greedy buys in order: step, fpl_id,
                           web_name, team_name, position, owner, how, cost,
                           gain (this step), cum_gain, money_left
        plan_ids           list[int], the buys
        alternatives       DataFrame: combo, ids, n_buys, cost, money_left,
                           gain, gain_per_gw, captain — the non-dominated
                           (gain, money left) combos from the top singles plus
                           the best of each size, scored jointly
        final_xp, final_xi best_xi after the plan
        bench_after        DataFrame, current squad players outside the final
                           eleven ("consider selling")
        spendable          budget − reserve
        gws                the gameweeks used
    """
    ids = [int(i) for i in dict.fromkeys(ids)]
    own = set(ids)
    if proj is None:
        from . import queries
        proj = queries.league_projections(gws)
    n_gw = max(len(gws or []), 1)
    spendable = float(budget_m) - float(reserve_m)

    agg = sq.aggregate(proj) if not proj.is_empty() else pl.DataFrame()
    base_frame = sq.squad_projection(ids, gws, proj=proj)
    base_xi = _real_xi(base_frame) if not base_frame.is_empty() else None
    base_xp = base_xi["xp"] if base_xi else float("-inf")

    cands = _candidates(agg, own, min_xmins, include_owned, extra_candidates)
    if not cands.is_empty():
        cands = cands.filter(pl.col("cost") <= spendable + sq._PRICE_EPS)

    rows_by_id: dict[int, dict] = {}
    if not cands.is_empty():
        rows_by_id = {int(r["fpl_id"]): r for r in cands.iter_rows(named=True)}
    base_t = _tuples(base_frame) if not base_frame.is_empty() else {}
    cand_t = _tuples(cands) if not cands.is_empty() else {}

    def fast(buy: list[int]) -> float:
        return _xi_value(list(base_t.values()) + [cand_t[b] for b in buy if b in cand_t])

    def frame_for(buy: list[int]) -> pl.DataFrame:
        if not buy:
            return base_frame
        add = cands.filter(pl.col("fpl_id").is_in(buy)).select(
            [c for c in base_frame.columns if c in cands.columns])
        return pl.concat([base_frame, add], how="diagonal_relaxed") if not base_frame.is_empty() else add

    fast_base = fast([])

    # --- singles ------------------------------------------------------------
    single_rows = []
    for fid, r in rows_by_id.items():
        g = fast([fid]) - fast_base
        single_rows.append({
            "fpl_id": fid, "web_name": r.get("web_name"), "team_name": r.get("team_name"),
            "position": r.get("position"), "owner": r.get("owner"), "how": r["how"],
            "cost": r["cost"], "xp": r.get("xp"), "xmins": r.get("xmins"), "gain": g,
            "gain_per_m": g / r["cost"] if r["cost"] and r["cost"] > 0 else None,
        })
    singles_schema = {
        "fpl_id": pl.Int64, "web_name": pl.Utf8, "team_name": pl.Utf8, "position": pl.Utf8,
        "owner": pl.Utf8, "how": pl.Utf8, "cost": pl.Float64, "xp": pl.Float64,
        "xmins": pl.Float64, "gain": pl.Float64, "gain_per_m": pl.Float64,
    }
    singles = pl.DataFrame(single_rows, schema=singles_schema).sort(
        ["gain", "cost"], descending=[True, False])

    # --- greedy plan --------------------------------------------------------
    buys: list[int] = []
    spent = 0.0
    current = fast_base
    for _ in range(max_buys):
        best = None
        for fid, r in rows_by_id.items():
            if fid in buys or spent + r["cost"] > spendable + sq._PRICE_EPS:
                continue
            v = fast(buys + [fid])
            # Ties: the cheaper buy.
            if best is None or v > best[0] + _EPS or (abs(v - best[0]) <= _EPS and r["cost"] < best[2]):
                best = (v, fid, r["cost"])
        # Never a buy that adds nothing, even with min_gain = 0.
        if best is None or best[0] - current < max(min_gain, 1e-9):
            break
        buys.append(best[1])
        spent += best[2]
        current = best[0]

    plan_rows, prev_xp, money = [], base_xp, float(budget_m)
    final_xi = base_xi
    for step, fid in enumerate(buys, 1):
        xi = _real_xi(frame_for(buys[:step]))
        r = rows_by_id[fid]
        money -= r["cost"]
        plan_rows.append({
            "step": step, "fpl_id": fid, "web_name": r.get("web_name"),
            "team_name": r.get("team_name"), "position": r.get("position"),
            "owner": r.get("owner"), "how": r["how"], "cost": r["cost"],
            "gain": xi["xp"] - prev_xp, "cum_gain": xi["xp"] - base_xp,
            "money_left": money,
        })
        prev_xp, final_xi = xi["xp"], xi
    plan = pl.DataFrame(plan_rows, schema={
        "step": pl.Int64, "fpl_id": pl.Int64, "web_name": pl.Utf8, "team_name": pl.Utf8,
        "position": pl.Utf8, "owner": pl.Utf8, "how": pl.Utf8, "cost": pl.Float64,
        "gain": pl.Float64, "cum_gain": pl.Float64, "money_left": pl.Float64,
    })
    final_xp = final_xi["xp"] if final_xi else float("-inf")

    # --- alternatives -------------------------------------------------------
    top = [r["fpl_id"] for r in singles.filter(pl.col("gain") > 0).head(combo_pool).iter_rows(named=True)]
    combos = []
    for k in range(1, max_buys + 1):
        for c in combinations(top, k):
            cost = sum(rows_by_id[i]["cost"] for i in c)
            if cost > spendable + sq._PRICE_EPS:
                continue
            combos.append({"ids": list(c), "cost": cost, "fast": fast(list(c)) - fast_base})
    keep: dict[tuple, dict] = {}
    for c in combos:   # non-dominated in (gain, money kept)
        if not any(o["fast"] >= c["fast"] - _EPS and o["cost"] <= c["cost"] + sq._PRICE_EPS
                   and (o["fast"] > c["fast"] + _EPS or o["cost"] < c["cost"] - sq._PRICE_EPS)
                   for o in combos):
            keep[tuple(c["ids"])] = c
    for k in range(1, max_buys + 1):   # plus the best of each size
        sized = [c for c in combos if len(c["ids"]) == k]
        if sized:
            c = max(sized, key=lambda c: (c["fast"], -c["cost"]))
            keep[tuple(c["ids"])] = c
    chosen = sorted(keep.values(), key=lambda c: (-c["fast"], c["cost"]))[:n_alternatives]
    alt_rows = []
    for c in chosen:
        xi = _real_xi(frame_for(c["ids"]))
        if xi is None:
            continue
        names = {r["fpl_id"]: r["web_name"] for r in xi["starters"].iter_rows(named=True)}
        gain = xi["xp"] - base_xp
        alt_rows.append({
            "combo": " + ".join(str(rows_by_id[i].get("web_name")) for i in c["ids"]),
            "ids": c["ids"], "n_buys": len(c["ids"]), "cost": c["cost"],
            "money_left": float(budget_m) - c["cost"], "gain": gain, "gain_per_gw": gain / n_gw,
            "captain": names.get(xi["captain"]),
        })
    alternatives = pl.DataFrame(alt_rows, schema={
        "combo": pl.Utf8, "ids": pl.List(pl.Int64), "n_buys": pl.Int64, "cost": pl.Float64,
        "money_left": pl.Float64, "gain": pl.Float64, "gain_per_gw": pl.Float64, "captain": pl.Utf8,
    }).sort(["gain", "cost"], descending=[True, False])

    # --- sell candidates ----------------------------------------------------
    if final_xi is not None and not base_frame.is_empty():
        in_xi = set(final_xi["starters"]["fpl_id"].to_list())
        bench_after = base_frame.filter(~pl.col("fpl_id").is_in(list(in_xi)))
    else:
        bench_after = pl.DataFrame()

    return {
        "base_xp": base_xp, "base_xi": base_xi,
        "singles": singles, "plan": plan, "plan_ids": buys,
        "alternatives": alternatives,
        "final_xp": final_xp, "final_xi": final_xi,
        "bench_after": bench_after,
        "spendable": spendable, "gws": list(gws or []),
    }
