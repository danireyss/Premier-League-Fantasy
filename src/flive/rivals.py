"""Rivals: an estimate of every manager's Mister cash, rebuilt from public data.

Mister never shows another manager's balance. Everything that moves money is
public, though:

    cash = start budget
         + each gameweek: points x phase rate + flat place bonus   (Economy Plan)
         + phase bonuses                                          (feed payments)
         + sales - buys                       (every player's ownership history)
         - clause raises                      (not logged anywhere: estimated)

Clause raises are the hole. Raising a clause costs money (to the 4x max costs
the purchase price) but leaves no transfer record. Two traces of it are
visible: the multiplier on players a manager still holds, and clause sales
above 1.5x the seller's purchase price. Neither catches a raise that later
decayed or was followed by a normal sale, so the visible total is a floor.
The user's own balance is known exactly, so the ratio (real spend / visible
spend) is measured on the user and applied to everyone: `cash_est`.
`cash_high` assumes no hidden raises at all, an upper bound.

Clause raises come in two kinds here. **Tracked**: from the first daily
squad snapshot on, two snapshots in a row show every tick bought in between,
which costs exactly ticks x purchase price / 5. **Visible** (before tracking
began): ticks held at the first snapshot, plus clause sales above 1.5x; this
is the floor that `raise_factor` scales.

Known balances: a rival's real balance, when the user learns it (a screenshot
he shares, say), anchors that rival. His estimate becomes that figure plus
only the exactly-known flows since (earnings, bonuses, trades, tracked clause
ticks), so the unknowable history (start, lost transfers, pre-tracking ticks)
drops out. `flive-rivals-anchor <manager> <cash €M> [--at ISO]`.

Inputs (each needs the user's OK; they read the user's Mister account):
- `scripts/mister/scan_owners.js` → `feed/owners_<date>.json`: every player's
  ownership history (~530 requests, run rarely).
- `scripts/mister/refresh_rivals.js` → `feed/daily_<ts>.json`, imported by
  `flive-rivals-import`: the feed (merged into `feed/feed_archive.json`, since
  Mister keeps only ~a month), every squad (`feed/squads/<ts>.json`) and the
  user's balance. ~30 requests, meant for once a day.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

import polars as pl

from flive import config, store

FEED_GLOB = "feed/feed_json_*.json"
SCAN_GLOB = "feed/owners_????-??-??.json"
TRADE_TYPES = ("normal", "clause", "barter")
# Lowering a clause refunds half of each tick's cost (user's ledger: Bruno
# 7.2M tick, +3.6M back; Haaland 6.0M ticks, +3.0M each).
LOWER_REFUND = 0.5
# Bid cancellations come as a placeholder pair (often 999,999,999) that nets
# to zero; leave both legs out of every sum.
CANCEL_TYPES = ("cancellation", "cancelled")
# Mister lists only a player's 5 most recent transfers.
HISTORY_CAP = 5


def _feed_dir() -> Path:
    return store.DATA_DIR / "imports" / "feed"


def _latest(pattern: str) -> Path | None:
    files = list((store.DATA_DIR / "imports").glob(pattern))
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def load_feed() -> list:
    """Every feed card ever saved: the archive, plus any raw feed exports."""
    cards: dict = {}
    for f in sorted(_feed_dir().glob("feed_json_*.json"), key=lambda f: f.stat().st_mtime):
        for c in json.loads(f.read_text()):
            cards[c["id"]] = c
    archive = _feed_dir() / "feed_archive.json"
    if archive.exists():
        for c in json.loads(archive.read_text()):
            cards[c["id"]] = c
    return sorted(cards.values(), key=lambda c: c["created"])


def load_snapshots() -> list[dict]:
    """Daily squad snapshots, oldest first: [{captured_at, users}]."""
    files = sorted((_feed_dir() / "squads").glob("*.json"))
    return [json.loads(f.read_text()) for f in files]


def load_inputs() -> tuple[dict, list, list, dict | None, dict | None] | None:
    """(ownership scan, feed cards, squad snapshots, the user's balance
    history or None), or None without a scan."""
    scan = _latest(SCAN_GLOB)
    feed = load_feed()
    if scan is None or not feed:
        return None
    return json.loads(scan.read_text()), feed, load_snapshots(), load_my_history(), load_lineups()


def import_daily(path: str | Path) -> dict:
    """Store one `refresh_rivals.js` capture: feed, squads, the user's balance."""
    d = json.loads(Path(path).read_text())
    cards = {c["id"]: c for c in load_feed()}
    before = len(cards)
    for c in d["feed"]:
        cards[c["id"]] = c
    _feed_dir().mkdir(parents=True, exist_ok=True)
    (_feed_dir() / "feed_archive.json").write_text(
        json.dumps(sorted(cards.values(), key=lambda c: c["created"])))
    ts = d["captured_at"]
    squads = _feed_dir() / "squads"
    squads.mkdir(exist_ok=True)
    (squads / f"{ts[:19].replace(':', '')}.json").write_text(
        json.dumps({"captured_at": ts, "users": d["users"]}))
    if d.get("lineups"):
        (_feed_dir() / f"lineups_gw_{ts[:10]}.json").write_text(json.dumps(d["lineups"]))
    if d.get("balance") is not None:
        save_my_balance(d["balance"] / 1e6, ts)
    return {"captured_at": ts, "new_feed_cards": len(cards) - before, "feed_cards": len(cards),
            "managers": len(d["users"]), "snapshots": len(load_snapshots()),
            "balance_m": None if d.get("balance") is None else d["balance"] / 1e6}


def main() -> None:
    print(json.dumps(import_daily(sys.argv[1]), indent=2))


def balance_path() -> Path:
    return store.DATA_DIR / "imports" / "feed" / "my_balance.json"


def save_my_balance(cash_m: float, read_at: str | None = None) -> None:
    """The user's real Mister balance, read off /team at the time of a scan.

    Kept apart from the Optimizer's money box (`squad.save_bank`), which the
    user edits freely for what-ifs; calibration needs the real figure.
    """
    path = balance_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cash_m": float(cash_m), "read_at": read_at or store.now().isoformat()}))


def load_my_balance() -> tuple[float, str] | None:
    try:
        d = json.loads(balance_path().read_text())
        return float(d["cash_m"]), d["read_at"]
    except Exception:
        return None


def load_my_history() -> dict | None:
    """The user's own Mister balance history (`/ajax/sw/balance`): exact."""
    f = _latest("feed/my_balance_history_*.json")
    return json.loads(f.read_text()) if f else None


def known_path() -> Path:
    return store.DATA_DIR / "imports" / "feed" / "known_balances.json"


def load_known() -> dict[str, dict]:
    """manager name -> {cash_m, read_at, flows_m}: rivals' real balances."""
    try:
        return json.loads(known_path().read_text())
    except Exception:
        return {}


def _flows() -> pl.Expr:
    """The exactly-known money flows so far (€M): what changes after an anchor."""
    return (pl.col("earned") + pl.col("bonuses") + pl.col("sales") - pl.col("buys")
            - pl.col("raises_tracked"))


def anchor_rival(manager: str, cash_m: float, read_at: str | None = None) -> dict:
    """Record a rival's real balance, read at `read_at` (default now).

    The current inputs must cover the flows up to `read_at` and no later: run
    the daily refresh just before, or set `read_at` to the last refresh when
    the balance was read then.
    """
    inputs = load_inputs()
    if inputs is None:
        raise SystemExit("no rivals inputs yet")
    scan, feed, snaps, hist, lineups = inputs
    mine = load_my_balance()
    from flive.queries import MY_MANAGER

    b = balances(scan, feed, MY_MANAGER, mine[0] if mine else None, snaps, hist, lineups, anchors={})
    row = b.filter(pl.col("manager") == manager)
    if row.is_empty():
        raise SystemExit(f"no manager {manager!r}; have {sorted(b['manager'])}")
    model = float(row["cash_est"][0])
    flows = float(row.select(_flows())[0, 0])
    known = load_known()
    known[manager] = {"cash_m": float(cash_m), "read_at": read_at or store.now().isoformat(),
                      "flows_m": flows, "model_m": model}
    known_path().parent.mkdir(parents=True, exist_ok=True)
    known_path().write_text(json.dumps(known, indent=1, ensure_ascii=False))
    return {"manager": manager, "cash_m": cash_m, "model_was_m": round(model, 2),
            "model_error_m": round(model - cash_m, 2)}


def anchor_main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Record a rival's real Mister balance.")
    ap.add_argument("manager")
    ap.add_argument("cash_m", type=float, help="balance in €M, e.g. 42.5")
    ap.add_argument("--at", help="when it was read (ISO); default now")
    a = ap.parse_args()
    print(json.dumps(anchor_rival(a.manager, a.cash_m, a.at), indent=2, ensure_ascii=False))


def _is_clause_row(e: dict) -> bool:
    return "cláusula" in e.get("reason", "")


def history_start(hist: dict) -> float:
    """Effective starting cash, €M: the starting balance plus the admin's
    pre-season adjustments (everything that is neither a transfer, a clause
    change, a gameweek payment nor a bonus)."""
    admin = [e for e in hist["history"]
             if e["type"] in ("Bonificación", "Penalización") and not _is_clause_row(e)
             and "Jornada" not in e["reason"] and "onus" not in e["reason"]]
    return sum(e["amount"] for e in admin) / 1e6


def history_ticks(hist: dict, before_ts: float | None = None) -> float:
    """Net clause-tick spending, €M (ticks bought minus half-tick refunds)."""
    rows = [e for e in hist["history"] if _is_clause_row(e) and (before_ts is None or e["ts"] < before_ts)]
    return -sum(e["amount"] for e in rows) / 1e6


def _date(s: str) -> dt.date:
    return dt.datetime.strptime(s.replace("Sept", "Sep"), "%d %b %Y").date()


def phase_of(gw: int) -> int:
    for i, (lo, hi, _, _) in enumerate(config.ECONOMY_PHASES, start=1):
        if lo <= gw <= hi:
            return i
    return len(config.ECONOMY_PHASES)


def gameweek_earning(points: int, rank: int, gw: int) -> float:
    """€M one manager earns for one gameweek."""
    ph = phase_of(gw)
    rate = config.ECONOMY_PHASES[ph - 1][2]
    return points * rate + config.ECONOMY_FLAT_BONUS[ph][rank - 1]


def _paid_gws(feed: list) -> int:
    """The last gameweek Mister has paid out (its gameweek_end card)."""
    ends = [x["data"]["gameweek"] for x in feed if x["category"] == "gameweek_end"]
    return max(ends, default=0)


def earnings(users: dict, feed: list) -> dict[str, list[tuple[int, int, int, float]]]:
    """Per manager: (gw, points, rank, €M) for every paid gameweek.

    Mister's own rank is used where the feed has it; otherwise rank by points,
    ties sharing the better place.
    """
    feed_rank = {}
    for x in feed:
        if x["category"] == "gameweek_end":
            for p in x["data"]["ranking"]["ranking"]["positions"]:
                feed_rank[(x["data"]["gameweek"], str(p["idUc"]))] = p["rank"]
    paid = _paid_gws(feed)
    gw_ids = sorted({int(g) for u in users.values() for g in u.get("gws", {})})[:paid]
    out: dict[str, list] = defaultdict(list)
    for n, gid in enumerate(gw_ids, start=1):
        pts = {uid: (u.get("gws", {}).get(str(gid)) or {}).get("points") or 0 for uid, u in users.items()}
        order = sorted(pts.values(), reverse=True)
        for uid, p in pts.items():
            rank = feed_rank.get((n, uid), order.index(p) + 1)
            out[uid].append((n, p, rank, gameweek_earning(p, rank, n)))
    return out


def bonuses(users: dict, feed: list) -> dict[str, float]:
    """Phase bonuses, €M. A phase whose payment cards are in the feed uses them;
    an earlier finished phase uses the Economy Plan table by phase-points rank,
    which matched every payment the user's history shows (phases 1-3)."""
    by_name = {u["name"]: uid for uid, u in users.items()}
    ends = sorted((x["created"], x["data"]["gameweek"]) for x in feed if x["category"] == "gameweek_end")
    out: dict[str, float] = defaultdict(float)
    paid_phases = set()
    for x in feed:
        if x["category"] != "payment":
            continue
        last_gw = max((gw for created, gw in ends if created <= x["created"]), default=0)
        if last_gw:
            paid_phases.add(phase_of(last_gw))
        for p in x["data"]["payments"]:
            if p["name"] in by_name:
                out[by_name[p["name"]]] += p["amount"] / 1e6
    earn = earnings(users, feed)
    paid_gw = _paid_gws(feed)
    for ph, (lo, hi, _, table) in enumerate(config.ECONOMY_PHASES, start=1):
        if hi > paid_gw or ph in paid_phases:
            continue
        pts = {uid: sum(r[1] for r in rows if lo <= r[0] <= hi) for uid, rows in earn.items()}
        order = sorted(pts.values(), reverse=True)
        for uid, p in pts.items():
            out[uid] += table[order.index(p)]
    return out


def transfers(scan: dict, feed: list | None = None) -> pl.DataFrame:
    """Every transfer, once: the ownership scan plus the feed's transfer cards
    (which carry what happened since the scan). Players' histories overlap, so
    dedupe on the transfer id."""
    seen: dict[int, dict] = {}
    for pl_ in scan["owners"]:
        for t in pl_["owners"]:
            seen[t["id"]] = {
                "id": t["id"], "slug": pl_["slug"], "mister_id": pl_["id"],
                "date": _date(t["date"]), "type": t["type"],
                "from_id": str(t["id_uc_from"]), "to_id": str(t["id_uc_to"]),
                "from": t["from"], "to": t["to"], "price_m": (t["price"] or 0) / 1e6,
            }
    for c in feed or []:
        if c["category"] != "transfer":
            continue
        for t in c["data"] if isinstance(c["data"], list) else [c["data"]]:
            if t.get("id_transfer") is None or t["id_transfer"] in seen:
                continue
            seen[t["id_transfer"]] = {
                "id": t["id_transfer"], "slug": (t.get("name") or "").lower().replace(" ", "-"),
                "mister_id": t.get("id"), "date": dt.date.fromisoformat(c["created"][:10]),
                "type": t["type"], "from_id": str(t["id_uc_from"]), "to_id": str(t["id_uc_to"]),
                "from": t["from"], "to": t["to"], "price_m": (t["price"] or 0) / 1e6,
            }
    schema = {"id": pl.Int64, "slug": pl.Utf8, "mister_id": pl.Int64, "date": pl.Date,
              "type": pl.Utf8, "from_id": pl.Utf8, "to_id": pl.Utf8, "from": pl.Utf8,
              "to": pl.Utf8, "price_m": pl.Float64}
    return pl.DataFrame(list(seen.values()), schema=schema).sort(["date", "id"])


def ticks(mult: float | None) -> int:
    """Clause ticks bought: +0.5x each above the 1.5x default, at most 5."""
    if not mult:
        return 0
    m = min(mult, config.CLAUSE_MAX_MULT)
    return max(round((m - config.CLAUSE_DEFAULT_MULT) / config.CLAUSE_TICK_MULT), 0)


def _tick_cost(n: int, price_m: float) -> float:
    n_max = (config.CLAUSE_MAX_MULT - config.CLAUSE_DEFAULT_MULT) / config.CLAUSE_TICK_MULT
    return n * price_m / n_max


def _held(users: dict) -> dict[tuple[str, int], tuple[int, float]]:
    """(manager, player) → (ticks, purchase price €M) in one squad snapshot."""
    out = {}
    for uid, u in users.items():
        for p in u.get("team_now", []):
            c = p.get("clause") or {}
            if c.get("floor"):
                out[(uid, p["id"])] = (ticks(c.get("multiplier")), c["floor"] / 1e6)
    return out


def clause_raises(scan: dict, trades: pl.DataFrame, managers: set[str],
                  snapshots: list[dict] | None = None, feed: list | None = None) -> tuple[dict[str, float], dict[str, float]]:
    """(visible, tracked) clause-raise spending per manager, €M.

    Visible covers the time before the first squad snapshot and is a floor
    (ticks decay; a raise followed by a normal sale leaves nothing). Tracked is
    exact: ticks gained between consecutive snapshots, plus ticks a clause sale
    reveals beyond the seller's last snapshot.
    """
    snapshots = snapshots or []
    base_users = snapshots[0]["users"] if snapshots else scan["users"]
    base_date = (dt.date.fromisoformat(snapshots[0]["captured_at"][:10]) if snapshots
                 else dt.date.max)
    held = [(dt.date.fromisoformat(s_["captured_at"][:10]), _held(s_["users"])) for s_ in snapshots]
    visible: dict[str, float] = defaultdict(float)
    tracked: dict[str, float] = defaultdict(float)

    # Clause sales: the price over what the seller paid shows his ticks.
    for _, hist in trades.group_by("mister_id"):
        rows = hist.sort(["date", "id"]).to_dicts()
        for i, t in enumerate(rows):
            seller = t["from_id"]
            if t["type"] != "clause" or seller not in managers:
                continue
            paid = [h for h in rows[:i] if h["to_id"] == seller and h["type"] in TRADE_TYPES]
            if not paid or paid[-1]["price_m"] <= 0:
                continue
            price = paid[-1]["price_m"]
            # The clause base is max(price, value then): only an exact half-step
            # multiple of the price says how many ticks there were. Anything else
            # (Dunk sold at 9.5x) was value-based: unknown, left to the factor.
            ratio = t["price_m"] / price
            half = (ratio - config.CLAUSE_DEFAULT_MULT) / config.CLAUSE_TICK_MULT
            if not (abs(half - round(half)) < 1e-3 and 0 <= round(half) <= 5):
                continue
            n = int(round(half))
            if t["date"] <= base_date:  # day resolution: the first snapshot ends its day
                visible[seller] += _tick_cost(n, price)
                continue
            known = 0
            for day, h in held:
                if day <= t["date"] and (seller, t["mister_id"]) in h:
                    k_, floor = h[(seller, t["mister_id"])]
                    if abs(floor - price) < 0.01:
                        known = k_
            tracked[seller] += _tick_cost(max(n - known, 0), price)

    # Feed "clauses_drops" cards are owners LOWERING a clause (user, 2026-12-02;
    # Mister posts them in a 05:45 batch). Each lowered tick was paid for and
    # refunds half its cost, so it nets half a tick. Before tracking began the
    # ticks are not on the baseline squad, so count that net cost; after it,
    # the bought tick is already counted, so only credit the refund.
    by_name = {u["name"]: uid for uid, u in base_users.items()}
    for c in feed or []:
        if c["category"] != "clauses_drops":
            continue
        before_tracking = dt.date.fromisoformat(c["created"][:10]) < base_date
        for d in c["data"]:
            uid = by_name.get(d.get("user"))
            lost = ticks(d.get("old_multiplier")) - ticks(d.get("multiplier"))
            if uid not in managers or lost <= 0 or not d.get("floor"):
                continue
            cost = _tick_cost(lost, d["floor"] / 1e6)
            if before_tracking:
                visible[uid] += cost * (1 - LOWER_REFUND)
            else:
                tracked[uid] -= cost * LOWER_REFUND

    # Ticks held when tracking began (or now, without snapshots).
    for (uid, _), (n, floor) in _held(base_users).items():
        visible[uid] += _tick_cost(n, floor)

    # Ticks bought between consecutive snapshots.
    for (_, prev), (_, cur) in zip(held, held[1:]):
        for key, (n, floor) in cur.items():
            before = prev.get(key)
            n0 = before[0] if before and abs(before[1] - floor) < 0.01 else 0
            if n > n0:
                tracked[key[0]] += _tick_cost(n - n0, floor)
    return visible, tracked


# Lost-transfer estimator (scratchpad REPORT_lostbuys, 2026-12-01): fitted on
# the scan's visible buy->sale pairs bought before October, validated blind on
# the user's ledger (estimate -18.9M vs true -19.1M; per manager expect ±5-10M).
SALE_OVER_BUY = {"toMister": 1.013, "toMgr": 1.727, "clause": 2.515}  # ratio of sums
P_INITIAL = {8: 0.47, 9: 0.05, 10: 0.04}  # share of manager sales with no prior buy, by month
INITIAL_SQUAD = 15        # [DATA: user's ledger; ASSUMPTION for rivals]
INITIAL_SALE_M = 1.29     # median visible initial-squad sale price
LOAN_FEE_SHARE = 0.22     # loan fee / lender's buy price, median of visible loans
_SD_LOG = {"toMister": 0.35, "toMgr": 0.67, "clause": 0.65}
# Lineup evidence (scratchpad REPORT_lineups, 2026-12-01). Only each gameweek's
# XI is history (the bench shown is today's squad). A manager fielding a player
# his capped list never shows him owning = a whole stint the cap hid: a flip
# (net +18% of the buy on early short flips) or, if fielded in GW1, possibly an
# initial-squad player sold later. Blind on the user: exactly his 8 lost stints.
P_INITIAL_GW1 = 0.23      # P(initial | fielded GW1, status unknown): 17 of 75 GW1 XIs
P_INITIAL_LATER = 0.03
FLIP_GAIN, FLIP_SD = 0.18, 0.5
INITIAL_DUMP_M = 0.86     # median sure-initial sale before GW1 (n=56)
_REF_DIV = {"mister_buy": 1.0, "toMister": 1.0, "toMgr": 1.32, "clause": 2.0}


def load_lineups() -> dict | None:
    """Every manager's XI per gameweek: {uid: {gw_id: {xi: [...]}}} (GW1 = 3930)."""
    f = _latest("feed/lineups_gw*.json")
    return json.loads(f.read_text()) if f else None


def gw_windows() -> dict[int, tuple[dt.date, dt.date]]:
    """Gameweek → (first, last) kickoff date, from the FPL fixtures table."""
    try:
        f = store.scan("fixtures").collect().unique("fixture_id", keep="last")
    except Exception:
        return {}
    if f.is_empty():
        return {}
    g = f.group_by("gw").agg(pl.col("kickoff_time").min().alias("a"), pl.col("kickoff_time").max().alias("b"))
    return {r["gw"]: (r["a"].date(), r["b"].date()) for r in g.iter_rows(named=True) if r["gw"] and r["a"]}


def xi_stints(lineups: dict, trades: pl.DataFrame, scan: dict,
              windows: dict[int, tuple[dt.date, dt.date]], gw0: int = 3930) -> list[dict]:
    """Every (manager, player) run of XI appearances, classified against the
    visible transfers over the gameweek's kickoff window: visible, prefix (before
    the first visible row: initial or a cut buy) or hidden (capped list, the
    manager nowhere in it)."""
    capped = {p_["id"]: len(p_["owners"]) >= HISTORY_CAP for p_ in scan["owners"]}
    rows: dict[int, list] = defaultdict(list)
    for r in trades.sort(["date", "id"]).iter_rows(named=True):
        if r["mister_id"] is not None:
            rows[r["mister_id"]].append(r)

    def status(pid: int, uid: str, gw: int) -> str:
        rs = rows.get(pid, [])
        if not rs:
            return "prefix" if pid in capped else "noscan"
        a, b = windows[gw]
        first = rs[0]
        pre = {first["from_id"]} | ({first["to_id"]} if first["type"] == "loan_back" else set())
        holders = set(pre) if first["date"] >= a else set()
        for i, r in enumerate(rs):
            end = rs[i + 1]["date"] if i + 1 < len(rs) else dt.date.max
            if r["date"] <= b and end >= a:
                holders.add(r["to_id"])
        if uid in holders and (uid not in pre or first["date"] < a):
            return "visible"
        if uid in pre and first["date"] >= a:
            return "prefix"
        if uid in holders:
            return "visible"
        return "hidden" if capped.get(pid) else "visible"

    out: list[dict] = []
    for uid, gws in lineups.items():
        for gid in sorted(gws, key=int):
            gw = int(gid) - gw0 + 1
            if gw not in windows:
                continue
            for p_ in gws[gid].get("xi") or []:
                pid = p_.get("id")
                if not pid:
                    continue
                c = status(pid, uid, gw)
                last = next((s_ for s_ in reversed(out) if s_["uid"] == uid and s_["pid"] == pid), None)
                if last and last["cls"] == c and gw - last["gws"][-1] <= 3:
                    last["gws"].append(gw)
                else:
                    out.append({"uid": uid, "pid": pid, "name": p_.get("name"), "cls": c, "gws": [gw]})
    return out


def truncated_buys(scan: dict, managers: set[str], users: dict | None = None,
                   lineups: dict | None = None, trades: pl.DataFrame | None = None,
                   windows: dict | None = None) -> dict[str, tuple[int, float, float]]:
    """Cash effect of transfers lost to Mister's 5-transfer cap, per manager:
    (capped lists, €M added to cash (negative = lost buys), ± band €M).

    For each capped list, the owner when the window opens (`from` of the first
    row, `to` if it is a loan_back) had either bought the player (cash out,
    estimated from his later sale price / SALE_OVER_BUY) or got him in the
    initial squad (no cost; more likely the earlier the row). Initial-squad
    players whose whole story was cut were sold for cash nobody can see:
    counted at the typical initial sale price. A cut loan earned a fee.
    """
    import math
    users = users or scan["users"]
    held_initial = {uid: sum(1 for p in u.get("team_now", []) if p.get("transfer_origin") is None)
                    for uid, u in users.items()}
    held_value = {uid: {p["id"]: max(p.get("value") or 0, (p.get("clause") or {}).get("floor") or 0) / 1e6
                        for p in u.get("team_now", [])} for uid, u in users.items()}
    sure = defaultdict(int)
    items: dict[str, list] = defaultdict(list)
    first_xi: dict[str, dict[int, int]] = defaultdict(dict)
    hidden: dict[str, list] = defaultdict(list)
    if lineups and trades is not None and windows:
        stints = xi_stints(lineups, trades, scan, windows)
        later: dict[int, list] = defaultdict(list)
        for r in trades.sort(["date", "id"]).iter_rows(named=True):
            if r["mister_id"] is not None:
                later[r["mister_id"]].append(r)
        for st_ in stints:
            fx = first_xi[st_["uid"]]
            fx[st_["pid"]] = min(fx.get(st_["pid"], 99), st_["gws"][0])
            if st_["cls"] == "hidden":
                after = windows[st_["gws"][-1]][0]
                ref = next((r for r in later.get(st_["pid"], [])
                            if r["date"] >= after and r["price_m"] and r["type"] in ("normal", "clause")), None)
                if ref is None:
                    value = 1.29
                else:
                    kind = ("clause" if ref["type"] == "clause" else "mister_buy" if ref["from_id"] == "0"
                            else "toMister" if ref["to_id"] == "0" else "toMgr")
                    value = ref["price_m"] / _REF_DIV[kind]
                hidden[st_["uid"]].append((value, P_INITIAL_GW1 if st_["gws"][0] == 1 else 0.0))
    for pl_ in scan["owners"]:
        hist = sorted((t for t in pl_["owners"] if t["type"] not in CANCEL_TYPES),
                      key=lambda t: (_date(t["date"]), t["id"]))
        if not hist:
            continue
        first = hist[0]
        owner = str(first["id_uc_to"] if first["type"] == "loan_back" else first["id_uc_from"])
        if owner not in managers:
            continue
        if len(pl_["owners"]) < HISTORY_CAP:
            sure[owner] += 1          # complete list opening with his sale: initial squad
            continue
        sale = next((t for t in hist if str(t["id_uc_from"]) == owner
                     and t["type"] in ("normal", "clause") and t["price"]), None)
        if sale:
            kind = "clause" if sale["type"] == "clause" else "toMister" if sale["id_uc_to"] == 0 else "toMgr"
            buy = sale["price"] / 1e6 / SALE_OVER_BUY[kind]
            sd = buy * (math.exp(_SD_LOG[kind]) - 1)
        else:                          # still held: today's clause base
            buy = held_value.get(owner, {}).get(pl_["id"], 1.0)
            sd = buy * 0.5
        fx = first_xi[owner].get(pl_["id"])
        p_init = (P_INITIAL_GW1 if fx == 1 else P_INITIAL_LATER if fx
                  else P_INITIAL.get(_date(first["date"]).month, 0.0))
        items[owner].append((buy, p_init, sd, first["type"] == "loan_back"))
    out = {}
    for m in managers:
        its = items.get(m, [])
        hid = hidden.get(m, [])
        unknown = max(INITIAL_SQUAD - sure[m] - held_initial.get(m, 0), 0)
        p_sum = sum(i[1] for i in its) + sum(h[1] for h in hid)
        scale = min(1.0, unknown / p_sum) if p_sum else 1.0
        buys = var = fees = 0.0
        for buy, p_init, sd, loan_back in its:
            q = 1 - p_init * scale
            buys += q * buy
            var += (q * sd) ** 2 + p_init * scale * (1 - p_init * scale) * buy * buy
            if loan_back:
                fees += LOAN_FEE_SHARE * buy * q
        flips = 0.0
        for value, p_h in hid:
            p_h *= scale
            flips += p_h * value + (1 - p_h) * FLIP_GAIN * value
            var += (FLIP_SD * value) ** 2 + p_h * (1 - p_h) * ((1 - FLIP_GAIN) * value) ** 2
        cut_initial = max(unknown - p_sum * scale, 0)
        if lineups:
            # Hidden flips are now found, not guessed; unseen initials were dumped cheap.
            effect = -buys + fees + flips + cut_initial * INITIAL_DUMP_M
            band = math.sqrt(var + (cut_initial * 1.5) ** 2)
        else:
            effect = -buys + fees + cut_initial * INITIAL_SALE_M
            band = math.sqrt(var + (cut_initial * 1.5) ** 2 + (0.6 * len(its)) ** 2)
        out[m] = (len(its) + len(hid), effect, band)
    return out


# Value-history estimator (scratchpad REPORT_values, 2026-12-02). Each player's
# daily Mister value (1 Jul-31 Oct) prices lost buys and the 3 Aug initial
# squads: start = €40M - value of the squad Mister drew on 3 Aug (exact for
# the user: 36.897 for 13 listed + 0.407 for 2 delisted = 37.304).
RESTART = dt.date(2026, 8, 3)
P_INIT_BY_SALE = [(dt.date(2026, 8, 5), 1.0), (dt.date(2026, 8, 20), 0.26)]  # complete lists
P_INIT_GW1_V, P_INIT_LATER_V = 0.28, 0.02     # sold >= 21 Aug: fielded in GW1 / not
BUY_OVER_VALUE, BUY_SD_LOG = 1.047, 0.36      # buy ≈ value on the stint-end day (n=489)
FLIP_SALE_OVER_VALUE = 1.209                  # hidden short flips' sale (n=365)
LOAN_FEE_OF_VALUE = 0.33
UNSEEN_INIT_V3 = 0.69                          # 3 Aug value of an initial never seen


def value_series(scan: dict) -> dict[int, list[tuple[dt.date, float]]]:
    """Player → [(date, €M)] daily values, oldest first (empty without values)."""
    out = {}
    for p_ in scan["owners"]:
        pts = [(_date(v["date"]), v["value"] / 1e6) for v in p_.get("values") or [] if v.get("value")]
        if pts:
            out[p_["id"]] = sorted(pts)
    return out


def _value_on(series: list[tuple[dt.date, float]] | None, day: dt.date) -> float | None:
    """The last value on or before `day`; None outside the series."""
    if not series or day < series[0][0] or day > series[-1][0]:
        return None
    best = None
    for d, v in series:
        if d > day:
            break
        best = v
    return best


def value_based_lost(scan: dict, managers: set[str], users: dict, lineups: dict | None,
                     trades: pl.DataFrame, windows: dict | None) -> dict[str, tuple[int, float, float, float, float]]:
    """Per manager: (items, lost-transfer cash effect €M, ± band, initial squad
    value on 3 Aug V €M, ± V band). Falls back to `truncated_buys`' rules per
    item where a value is missing."""
    import math
    vals = value_series(scan)
    old = truncated_buys(scan, managers, users, lineups, trades, windows)
    pre = lambda pid: pid in vals and vals[pid][0][0] <= RESTART
    v3 = lambda pid: _value_on(vals.get(pid), RESTART)
    first_xi: dict[tuple[str, int], int] = {}
    hidden: dict[str, list] = defaultdict(list)
    if lineups and windows:
        for st_ in xi_stints(lineups, trades, scan, windows):
            key = (st_["uid"], st_["pid"])
            first_xi[key] = min(first_xi.get(key, 99), st_["gws"][0])
            if st_["cls"] == "hidden":
                hidden[st_["uid"]].append(st_)

    def p_init(pid: int, owner: str, day: dt.date) -> float:
        if not pre(pid):
            return 0.0
        for cut, p in P_INIT_BY_SALE:
            if day <= cut:
                return p
        return P_INIT_GW1_V if first_xi.get((owner, pid)) == 1 else P_INIT_LATER_V

    sure_v = defaultdict(float)
    sure_n = defaultdict(int)
    items: dict[str, list] = defaultdict(list)
    for p_ in scan["owners"]:
        hist = sorted((t for t in p_["owners"] if t["type"] not in CANCEL_TYPES),
                      key=lambda t: (_date(t["date"]), t["id"]))
        if not hist:
            continue
        first = hist[0]
        owner = str(first["id_uc_to"] if first["type"] == "loan_back" else first["id_uc_from"])
        if owner not in managers:
            continue
        if len(p_["owners"]) < HISTORY_CAP:
            sure_n[owner] += 1
            sure_v[owner] += v3(p_["id"]) or UNSEEN_INIT_V3
            continue
        day = _date(first["date"])
        v = _value_on(vals.get(p_["id"]), day)
        items[owner].append((p_["id"], day, v, first["type"] == "loan_back"))
    for uid, u in users.items():
        for p_ in u.get("team_now", []):
            if p_.get("transfer_origin") is None and uid in managers:
                sure_n[uid] += 1
                sure_v[uid] += v3(p_["id"]) or (p_.get("value") or 0) / 1e6
    out = {}
    sd_f = math.exp(BUY_SD_LOG) - 1
    for m in managers:
        n_old, eff_old, band_old = old.get(m, (0, 0.0, 0.0))
        its = items.get(m, [])
        if not vals:
            out[m] = (n_old, eff_old, band_old, None, None)
            continue
        effect = var = V = var_v = p_sum = 0.0
        for pid, day, v, loan_back in its:
            p = p_init(pid, m, day)
            p_sum += p
            if v is None:            # outside the series: today's floor as the price
                v = 1.0
            buy = BUY_OVER_VALUE * v
            effect -= (1 - p) * buy
            if loan_back:
                effect += LOAN_FEE_OF_VALUE * v * (1 - p)
            var += ((1 - p) * buy * sd_f) ** 2 + p * (1 - p) * buy ** 2
            if p and v3(pid):
                V += p * v3(pid)
                var_v += p * (1 - p) * v3(pid) ** 2
        for st_ in hidden.get(m, []):
            g1, gk = st_["gws"][0], st_["gws"][-1]
            vb = _value_on(vals.get(st_["pid"]), windows[g1][0]) or 1.0
            vs = _value_on(vals.get(st_["pid"]), windows[gk][1]) or vb
            p = P_INIT_GW1_V if g1 == 1 and pre(st_["pid"]) else 0.0
            p_sum += p
            effect += FLIP_SALE_OVER_VALUE * vs - (1 - p) * BUY_OVER_VALUE * vb
            var += (vb * sd_f) ** 2 + p * (1 - p) * (BUY_OVER_VALUE * vb) ** 2
            if p and v3(st_["pid"]):
                V += p * v3(st_["pid"])
                var_v += p * (1 - p) * v3(st_["pid"]) ** 2
        unseen = max(INITIAL_SQUAD - sure_n[m] - p_sum, 0)
        effect += unseen * INITIAL_DUMP_M
        V += sure_v[m] + unseen * UNSEEN_INIT_V3
        var += (unseen * 1.5) ** 2
        var_v += (unseen * 1.5) ** 2
        out[m] = (len(its) + len(hidden.get(m, [])), effect, math.sqrt(var), V, math.sqrt(var_v))
    return out


def balances(scan: dict, feed: list, my_name: str, my_cash_m: float | None,
             snapshots: list[dict] | None = None, history: dict | None = None,
             lineups: dict | None = None, anchors: dict[str, dict] | None = None) -> pl.DataFrame:
    """One row per manager: the cash estimate and what it rests on (€M).

    `anchors` (default: `load_known()`) are rivals' real balances: an anchored
    rival's cash is that figure plus the exact flows since it was read.

    With the user's own balance history: his start balance stands in for
    everyone's (restart adjustments are private; see CLAUDE.md), the raise
    factor is fitted on his real clause-tick spend, and his own row is exact.
    """
    users = snapshots[-1]["users"] if snapshots else scan["users"]
    managers = set(users)
    trades = transfers(scan, feed).filter(~pl.col("type").is_in(CANCEL_TYPES))
    windows = gw_windows() if lineups else None
    cut = (value_based_lost(scan, managers, users, lineups, trades, windows) if value_series(scan)
           else {m: (*v, None, None) for m, v in truncated_buys(scan, managers, users, lineups, trades, windows).items()})
    my_start = history_start(history) if history else config.ECONOMY_START_M
    earn = earnings(users, feed)
    bonus = bonuses(users, feed)
    visible, tracked = clause_raises(scan, trades, managers, snapshots, feed)
    rows = []
    for uid, u in users.items():
        buys = trades.filter(pl.col("to_id") == uid)["price_m"].sum()
        sells = trades.filter(pl.col("from_id") == uid)["price_m"].sum()
        e = sum(r[3] for r in earn.get(uid, []))
        n_cut, lost_m, lost_band, squad_v, v_band = cut.get(uid, (0, 0.0, 0.0, None, None))
        # Start: the user's exact one; a rival's = €40M - his 3 Aug squad value
        # when value histories exist, else assumed equal to the user's.
        if u["name"] == my_name or squad_v is None:
            start, start_band = my_start, 0.0
        else:
            start, start_band = config.ECONOMY_START_M - squad_v, v_band or 0.0
        base = start + e + bonus.get(uid, 0.0) + sells - buys - tracked.get(uid, 0.0)
        rows.append({
            "uid": uid, "manager": u["name"], "earned": e, "bonuses": bonus.get(uid, 0.0),
            "sales": sells, "buys": buys, "raises_seen": visible.get(uid, 0.0),
            "raises_tracked": tracked.get(uid, 0.0), "cut_buys": n_cut, "lost_m": lost_m,
            "lost_band": lost_band, "start": start, "start_band": start_band,
            # Upper bound: no hidden ticks, lost transfers and start at the top of their bands.
            "cash_high": base - visible.get(uid, 0.0) + lost_m + lost_band + start_band,
            "_base": base + lost_m,
            "squad_value": (u.get("value") or {}).get("value", 0) / 1e6,
            "points": (u.get("season") or {}).get("points"),
            "trades": trades.filter((pl.col("to_id") == uid) | (pl.col("from_id") == uid)).height,
        })
    df = pl.DataFrame(rows)
    # Hidden (pre-tracking) tick spending as a multiple of the visible part.
    # Fitted on the user's real clause rows when his history is there (exact:
    # only ticks, so start and transfer errors cannot leak in); otherwise on
    # his whole balance residual, which also soaks up those errors.
    k = 1.0
    me = df.filter(pl.col("manager") == my_name)
    if me.height and me["raises_seen"][0] > 0:
        if history:
            before = (dt.datetime.fromisoformat(snapshots[0]["captured_at"].replace("Z", "+00:00")).timestamp()
                      if snapshots else None)
            k = history_ticks(history, before) / me["raises_seen"][0]
        elif my_cash_m is not None:
            k = (me["_base"][0] - my_cash_m) / me["raises_seen"][0]
        k = min(max(k, 1.0), 3.0)
    df = df.with_columns(
        (pl.col("_base") - k * pl.col("raises_seen")).alias("cash_est"),
        pl.lit(k).alias("raise_factor"),
    )
    known = load_known() if anchors is None else anchors
    df = df.with_columns(pl.lit(None, pl.Utf8).alias("known_at"))
    for name, a in known.items():
        is_m = pl.col("manager") == name
        cash = pl.lit(a["cash_m"]) + _flows() - pl.lit(a["flows_m"])
        df = df.with_columns(
            pl.when(is_m).then(cash).otherwise(pl.col("cash_est")).alias("cash_est"),
            pl.when(is_m).then(cash).otherwise(pl.col("cash_high")).alias("cash_high"),
            pl.when(is_m).then(pl.lit(a["read_at"])).otherwise(pl.col("known_at")).alias("known_at"),
        )
    if my_cash_m is not None:   # the user's own row is known, not estimated
        df = df.with_columns(
            pl.when(pl.col("manager") == my_name).then(pl.lit(my_cash_m)).otherwise(pl.col(c)).alias(c)
            for c in ("cash_est", "cash_high"))
    return df.drop("_base").sort("cash_est", descending=True)


def manager_log(scan: dict, uid: str, feed: list | None = None) -> pl.DataFrame:
    """A manager's transfers, newest first: + is money in, - is money out."""
    t = transfers(scan, feed).filter((pl.col("to_id") == uid) | (pl.col("from_id") == uid))
    return (
        t.with_columns(
            pl.when(pl.col("to_id") == uid).then(-pl.col("price_m")).otherwise(pl.col("price_m")).alias("cash_m"),
            pl.when(pl.col("to_id") == uid).then(pl.lit("buy")).otherwise(pl.lit("sell")).alias("side"),
        )
        .select("date", "side", "type", "slug", "from", "to", "cash_m")
        .sort("date", descending=True)
    )
