"""My Team: your best eleven on a pitch, the optimizer (best buys for the real
Mister squad), single-swap suggestions, and the saved-squad editor."""

from __future__ import annotations

import html
import unicodedata

import polars as pl
import streamlit as st

from flive import optimizer, queries, squad

from ui.common import _gameweeks, _league_projections, _players, _theme, eur

BANK_KEY = "my_team_bank"   # read by the home page too
SAVED_FLAG = "_my_team_saved"
XI_MODE_KEY = "mt_xi_mode"
MODEL_BEST, MY_LINEUP = "Model's best", "My lineup"

CAPTAIN_HELP = (
    "Captain's points are multiplied by his Mister value: under €5M ×3, "
    "€5M–€10M ×2, €10M+ ×1.5. So the pick is the starter with the most extra "
    "points, (multiplier − 1) × xP — often a cheap player, not the top scorer."
)


# --- cached reads ----------------------------------------------------------------
# Keyed on the squad itself, so a saved change is a new entry anyway; the save
# handler clears them as well so nothing stale outlives its TTL.
@st.cache_data(ttl=300, show_spinner=False)
def _squad_proj(ids: tuple[int, ...], gws: tuple[int, ...]) -> pl.DataFrame:
    return squad.squad_projection(list(ids), list(gws), proj=_league_projections(gws))


@st.cache_data(ttl=300, show_spinner=False)
def _transfers(ids: tuple[int, ...], gws: tuple[int, ...], bank: float) -> pl.DataFrame:
    return squad.transfer_suggestions(
        list(ids), list(gws), bank, proj=_league_projections(gws)
    )


@st.cache_data(ttl=300, show_spinner=False)
def _optimize(ids: tuple[int, ...], gws: tuple[int, ...], budget: float, max_buys: int,
              reserve: float, extra: tuple[int, ...]) -> dict:
    return optimizer.optimize(
        list(ids), list(gws), budget, proj=_league_projections(gws), max_buys=max_buys,
        reserve_m=reserve, extra_candidates=list(extra),
    )


def _clear_caches() -> None:
    _squad_proj.clear()
    _transfers.clear()


# --- pitch ------------------------------------------------------------------------
_PITCH = {
    "dark": dict(grass="#1f3a2a", stripe="#234131", line="rgba(255,255,255,.18)",
                 chip="#1a1a19", text="#f2f1ec", sub="#b9b8ae", bench="#262624"),
    "light": dict(grass="#3f8f5a", stripe="#46996a", line="rgba(255,255,255,.45)",
                  chip="#ffffff", text="#1f1f1d", sub="#5d5c57", bench="#f0efec"),
}
_GOLD, _SILVER, _WARN = "#e0a400", "#9aa3ad", "#e66767"


def _chip(row: dict, captain: int | None, vice: int | None, fx: dict[int, str],
          c: dict) -> str:
    fid = row["fpl_id"]
    badge = ""
    if fid == captain:
        mult = row.get("multiplier")
        badge = (f"<span class='mt-badge' style='background:{_GOLD}'>C"
                 f"{f' ×{mult:g}' if mult else ''}</span>")
    elif fid == vice:
        badge = f"<span class='mt-badge' style='background:{_SILVER}'>V</span>"
    p_start = row.get("p_start")
    risk = (f"<div class='mt-risk' style='color:{_WARN}'>⚠ {p_start:.0%} to start</div>"
            if p_start is not None and p_start < 0.7 else "")
    xp = row.get("xp")
    return (
        f"<div class='mt-chip' style='background:{c['chip']};color:{c['text']}'>"
        f"{badge}<div class='mt-name'>{html.escape(row['web_name'])}</div>"
        f"<div class='mt-sub' style='color:{c['sub']}'>{html.escape(row['team_name'])}"
        f" · {html.escape(fx.get(fid, '—'))}</div>"
        f"<div class='mt-xp'>{'—' if xp is None else f'{xp:.1f}'}"
        f"<span style='color:{c['sub']};font-weight:400;font-size:.7rem'> xP</span></div>"
        f"{risk}</div>"
    )


def _pitch(xi: dict, fx: dict[int, str]) -> None:
    c = _PITCH[_theme()]
    starters = xi["starters"]
    rows_html = []
    # Forwards at the top, keeper at the bottom: how a pitch is usually read.
    for pos in reversed(squad.POSITIONS):
        line = starters.filter(pl.col("position") == pos).sort("xp", descending=True)
        if line.height:
            chips = "".join(_chip(r, xi["captain"], xi["vice_captain"], fx, c)
                            for r in line.iter_rows(named=True))
            rows_html.append(f"<div class='mt-row'>{chips}</div>")
    bench = xi["bench"]
    bench_html = "".join(
        f"<div style='display:flex;flex-direction:column;align-items:center;gap:2px'>"
        f"<span style='font-size:.7rem;color:{c['sub']}'>{i + 1}. {r['position']}</span>"
        f"{_chip(r, None, None, fx, c)}</div>"
        for i, r in enumerate(bench.iter_rows(named=True))
    )
    st.html(f"""
<style>
.mt-pitch{{background:repeating-linear-gradient(180deg,{c['grass']} 0 56px,{c['stripe']} 56px 112px);
  border-radius:14px;padding:18px 8px;position:relative;overflow:hidden;
  border:2px solid {c['line']}}}
.mt-pitch:before{{content:'';position:absolute;left:8%;right:8%;top:50%;border-top:2px solid {c['line']}}}
.mt-pitch:after{{content:'';position:absolute;left:50%;top:50%;width:110px;height:110px;
  margin:-55px 0 0 -55px;border:2px solid {c['line']};border-radius:50%}}
.mt-row{{display:flex;justify-content:space-evenly;gap:8px;margin:10px 0;position:relative;z-index:1}}
.mt-chip{{position:relative;width:132px;border-radius:10px;padding:8px 6px 6px;text-align:center;
  box-shadow:0 2px 6px rgba(0,0,0,.35);font-family:inherit}}
.mt-name{{font-weight:700;font-size:.9rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.mt-sub{{font-size:.7rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.mt-xp{{font-size:1.15rem;font-weight:700;margin-top:2px}}
.mt-risk{{font-size:.65rem;font-weight:600}}
.mt-badge{{position:absolute;top:-9px;right:-6px;color:#111;font-weight:800;font-size:.7rem;
  border-radius:10px;padding:1px 7px;box-shadow:0 1px 3px rgba(0,0,0,.4)}}
.mt-bench{{display:flex;gap:10px;flex-wrap:wrap;justify-content:center;margin-top:10px;
  background:{c['bench']};border-radius:12px;padding:10px}}
</style>
<div class='mt-pitch'>{''.join(rows_html)}</div>
{f"<div class='mt-bench'>{bench_html}</div>" if bench.height else ""}
""")


def _fixture_map(ids: tuple[int, ...], gws: tuple[int, ...]) -> dict[int, str]:
    """fpl_id -> 'LIV (A), EVE (H)' over the chosen gameweeks."""
    proj = _league_projections(gws)
    if proj.is_empty() or "opponent" not in proj.columns:
        return {}
    out: dict[int, list[str]] = {}
    for r in proj.filter(pl.col("fpl_id").is_in(list(ids))).sort("gw").iter_rows(named=True):
        out.setdefault(r["fpl_id"], []).append(f"{(r['opponent'] or '?')[:3].upper()} ({r['venue']})")
    return {k: ", ".join(v) for k, v in out.items()}


# --- squad editor helpers ----------------------------------------------------------
def _fold(text: str) -> str:
    """Drop accents, so typing "ruben" finds "Rúben"."""
    text = unicodedata.normalize("NFKD", text.replace("ß", "ss"))
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _search_alias(web_name: str, full_name: str | None) -> str:
    """First + last name, accent-free, when the display name alone hides it.

    FPL's web_name is often a single name ("Rúben", "Gabriel"), so searching
    the picker for "dias" or "ruben dias" found nothing.
    """
    parts = (full_name or "").split()
    short = f"{parts[0]} {parts[-1]}" if len(parts) >= 2 else (full_name or "")
    alias = _fold(short)
    return "" if not alias or alias.lower() == web_name.lower() else alias


def _lineup_editor(proj: pl.DataFrame, current: dict | None, best: dict) -> None:
    """Formation, starters per position and captain for the saved squad."""
    start_from = current or best
    cur_ids = start_from["starters"]["fpl_id"].to_list()
    cur_cap = start_from["captain"]
    rows = proj.sort("xp", descending=True).select(
        "fpl_id", "web_name", "position", "xp", "p_start", "price").to_dicts()
    info = {r["fpl_id"]: r for r in rows}

    def short(i: int) -> str:
        r = info[i]
        return f"{r['web_name']} · {r['xp'] or 0:.1f}"

    def long(i: int | None) -> str:
        if i is None:
            return "Auto (most extra points)"
        r = info[i]
        mult = squad.captain_multiplier(r["price"])
        start = f" · {r['p_start']:.0%} to start" if r["p_start"] is not None else ""
        return f"{r['web_name']} · ×{mult:g} · {r['xp'] or 0:.1f} xP{start} · +{(mult - 1) * (r['xp'] or 0):.1f} as captain"

    with st.container(border=True):
        st.markdown("**Set my lineup**")
        forms = squad.formations()
        f0 = start_from["formation"]
        formation = st.selectbox("Formation", forms, index=forms.index(f0) if f0 in forms else 0,
                                 key="mt_formation")
        d, m, f = (int(x) for x in formation.split("-"))
        want = {"GKP": 1, "DEF": d, "MID": m, "FWD": f}
        picks: list[int] = []
        cols = st.columns(2)
        for k, pos in enumerate(squad.POSITIONS):
            opts = [r["fpl_id"] for r in rows if r["position"] == pos]
            with cols[k % 2]:
                chosen = st.multiselect(
                    f"{pos} · pick {want[pos]}", opts, default=[i for i in cur_ids if i in opts],
                    format_func=short, key=f"mt_xi_{pos}",
                    help="Your squad's players at this Mister position, with their xP.")
            picks += chosen
        cap_opts = [None] + picks
        cap_default = cur_cap if current is not None and cur_cap in picks else None
        captain = st.selectbox("Captain", cap_opts, index=cap_opts.index(cap_default),
                               format_func=long, key="mt_captain", help=CAPTAIN_HELP)
        problems = squad.lineup_problems(proj, picks, formation)
        if problems:
            st.caption(":material/rule: " + " · ".join(problems))
        else:
            preview = squad.fixed_xi(proj, picks, captain)
            gap = preview["xp"] - best["xp"]
            gap_txt = "level with the model's best" if abs(gap) < 0.05 else f"{gap:+.1f} vs the model's best"
            st.caption(f"This lineup: **{preview['xp']:.1f} xP** ({gap_txt}), "
                       f"captain {proj.filter(pl.col('fpl_id') == preview['captain'])['web_name'][0]} "
                       f"×{preview['captain_multiplier']:g}.")
        b1, b2, _ = st.columns([1, 1.4, 3])
        if b1.button("Save lineup", type="primary", icon=":material/save:",
                     disabled=bool(problems), key="mt_save_lineup"):
            squad.save_lineup(picks, captain)
            st.session_state[SAVED_FLAG] = "Lineup saved."
            st.rerun()
        if b2.button("Copy the model's best", icon=":material/auto_awesome:", key="mt_copy_best"):
            squad.save_lineup(best["starters"]["fpl_id"].to_list(), best["captain"])
            for k in ("mt_formation", "mt_captain", *(f"mt_xi_{p}" for p in squad.POSITIONS)):
                st.session_state.pop(k, None)
            st.session_state[SAVED_FLAG] = "Lineup set to the model's best."
            st.rerun()


# =====================================================================================
st.title("My Team")

if (flag := st.session_state.pop(SAVED_FLAG, False)):
    st.toast(flag if isinstance(flag, str) else "Squad saved.", icon=":material/check:")

board = _players()
if board.is_empty():
    st.info("No player data yet — start the ingest daemon with `uv run flive-ingest`.")
    st.stop()

gw_options = _gameweeks()
if not gw_options:
    st.info("No fixture list yet — start the ingest daemon with `uv run flive-ingest`.")
    st.stop()

real = queries.my_mister_squad()
saved = squad.load_squad()
next_gw = queries.next_deadline_gw()
ahead = [g for g in gw_options if next_gw is None or g >= next_gw] or gw_options

# --- controls: which squad, which gameweeks, how much money ------------------------
c1, c2, c3 = st.columns([1.6, 2.4, 1.2])
sources = [s for s, ok in (("Mister (live)", bool(real)), ("Saved squad", bool(saved))) if ok]
with c1:
    source = st.segmented_control(
        "Squad", sources or ["Saved squad"], default=(sources or ["Saved squad"])[0],
        key="mt_source",
        help="Mister (live) is the squad you own on Mister, from the latest values "
             "capture. Saved squad is the one in the Edit squad tab, for what-ifs.",
    ) or (sources or ["Saved squad"])[0]
with c2:
    gws = st.multiselect(
        "Gameweeks", gw_options, default=[g for g in [next_gw] if g in gw_options] or gw_options[:1],
        key="my_team_gws", help="Pick several to plan a run; a double gameweek counts twice.",
    )
with c3:
    money = st.number_input(
        "Money €M", -100.0, 1000.0, float(st.session_state.get(BANK_KEY, squad.load_bank())),
        step=0.1, format="%.1f", key="mt_money",
        help="Your Mister balance, used by the optimizer and transfer suggestions. "
             "Remembered between sessions.",
    )
if float(money) != squad.load_bank():
    squad.save_bank(float(money))
st.session_state[BANK_KEY] = float(money)

ids = tuple(real if source == "Mister (live)" and real else saved)
gw_key = tuple(sorted(gws))
gw_txt = (f"GW{gw_key[0]}" if len(gw_key) == 1 else f"GW{gw_key[0]}–{gw_key[-1]}") if gw_key else ""

# --- summary strip ---------------------------------------------------------------
xi = proj = None
problems: list[str] = []
if ids and gw_key and not _league_projections(gw_key).is_empty():
    proj = _squad_proj(ids, gw_key)
    problems = squad.squad_problems(proj)
    try:
        xi = squad.best_xi(proj)
    except ValueError:
        xi = None

# "My lineup" (saved squad only): the user's own eleven, formation and captain,
# scored by the model, instead of the model's best.
best = xi
lineup = squad.load_lineup()
xi_default = MY_LINEUP if lineup["starters"] else MODEL_BEST
mine = source == "Saved squad" and st.session_state.get(XI_MODE_KEY, xi_default) == MY_LINEUP
lineup_issue = None
if mine and proj is not None:
    starters_saved = [i for i in lineup["starters"] if i in ids]
    if not starters_saved:
        lineup_issue = "No lineup saved yet. Pick one below."
    else:
        try:
            xi = squad.fixed_xi(proj, starters_saved, lineup["captain"])
        except ValueError as e:
            lineup_issue = f"Saved lineup doesn't fit this squad any more: {e}."

names = dict(zip(proj["fpl_id"].to_list(), proj["web_name"].to_list())) if proj is not None else {}
m1, m2, m3, m4 = st.columns(4)
own = mine and xi is not best and xi is not None and best is not None
m1.metric(f"Expected points {gw_txt}".strip(), f"{xi['xp']:.1f}" if xi else "—",
          (f"{gap:+.1f} vs model's best" if abs(gap := xi['xp'] - best['xp']) >= 0.05
           else "level with model's best") if own else None,
          delta_color="normal" if own and abs(xi['xp'] - best['xp']) >= 0.05 else "off", border=True,
          help="The eleven's xP, including the captain's extra points.")
cap_mult = xi.get("captain_multiplier") if xi else None
m2.metric("Captain", names.get(xi["captain"], "—") if xi else "—",
          f"×{cap_mult:g} · +{xi['captain_bonus']:.1f} xP" if cap_mult else None,
          delta_color="off", border=True, help=CAPTAIN_HELP)
m3.metric("Formation", xi["formation"] if xi else "—", border=True)
m4.metric("Money", eur(float(money)), border=True)
for label, key in (("Captain", "captain_notes"), ("Vice", "vice_notes")):
    for note in (xi.get(key) if xi else None) or []:
        st.caption(f":material/warning: {label}: {note}")
if problems:
    st.warning("Squad check: " + " · ".join(problems), icon=":material/rule:")

t_xi, t_opt, t_tr, t_edit = st.tabs([
    ":material/sports_soccer: Lineup", ":material/auto_awesome: Optimizer",
    ":material/swap_horiz: Swaps", ":material/edit: Edit squad",
])

# --- Lineup ----------------------------------------------------------------------
with t_xi:
    if not ids:
        st.info("No squad yet. Pick one in **Edit squad**.")
    elif not gw_key:
        st.info("Pick at least one gameweek above.")
    elif proj is None:
        st.warning("Nothing to project yet: club ratings need at least one finished gameweek.")
    elif xi is None:
        st.warning("This squad can't field a legal eleven yet — fill the missing positions.")
    else:
        if source == "Saved squad":
            st.segmented_control(
                "Eleven", [MODEL_BEST, MY_LINEUP], default=xi_default, key=XI_MODE_KEY,
                help="Model's best: the eleven and captain with the most xP. "
                     "My lineup: your own formation, starters and captain, scored by the model.",
            )
        if mine:
            _lineup_editor(proj, xi if xi is not best else None, best)
            if lineup_issue:
                st.info(lineup_issue + " Showing the model's best until then.",
                        icon=":material/info:")
        _pitch(xi, _fixture_map(ids, gw_key))
        vice = xi["vice_captain"]
        st.caption(
            (f"Your eleven for {gw_txt}, scored by the model. " if own
             else f"Best eleven for {gw_txt} by expected points (xP). ")
            + f"**C** is the captain, **V** the vice ({names.get(vice, '—')}, takes the armband "
            "if the captain doesn't play). ⚠ marks a player under 70% to start. Bench is in order."
            + ("" if source == "Saved squad" else
               " Pick **Saved squad** at the top to set your own formation, starters and captain.")
        )
        if own:
            dropped = [n for i, n in names.items()
                       if i in best["starters"]["fpl_id"].to_list()
                       and i not in xi["starters"]["fpl_id"].to_list()]
            added = [n for i, n in names.items()
                     if i in xi["starters"]["fpl_id"].to_list()
                     and i not in best["starters"]["fpl_id"].to_list()]
            diff = []
            if added:
                diff.append(f"you start {', '.join(added)} instead of {', '.join(dropped)}")
            if xi["captain"] != best["captain"]:
                diff.append(f"you captain {names.get(xi['captain'])} instead of "
                            f"{names.get(best['captain'])}")
            if xi["formation"] != best["formation"]:
                diff.append(f"{xi['formation']} instead of {best['formation']}")
            st.caption(
                f"**Model's best:** {best['formation']}, captain {names.get(best['captain'], '—')}, "
                f"{best['xp']:.1f} xP"
                + (f" — differences: {'; '.join(diff)}." if diff else " — same as yours.")
            )
        with st.expander("Squad table"):
            st.dataframe(
                proj.sort("xp", descending=True).select(
                    "web_name", "position", "team_name", "xp", "p_start", "rating_mu",
                    "price", "clause_m"),
                hide_index=True, width="stretch",
                column_config={
                    "web_name": "Player", "position": st.column_config.TextColumn("Pos", width="small"),
                    "team_name": "Club",
                    "xp": st.column_config.ProgressColumn("xP", format="%.1f", min_value=0.0,
                                                          max_value=max(float(proj["xp"].max() or 1), 1.0)),
                    "p_start": st.column_config.NumberColumn("Start %", format="percent"),
                    "rating_mu": st.column_config.NumberColumn("Rating", format="%.2f"),
                    "price": st.column_config.NumberColumn("Value", format="€%.1fM"),
                    "clause_m": st.column_config.NumberColumn("Clause", format="€%.1fM"),
                },
            )

# --- Optimizer -------------------------------------------------------------------
with t_opt:
    opt_ids = real or saved
    if not opt_ids:
        st.caption("No Mister squad captured and no saved squad — nothing to optimise.")
    else:
        st.caption("Best buys for your **Mister** squad"
                   + ("" if real else " (none captured — using the saved squad)")
                   + f", spending the {eur(float(money))} above.")
        free = board.filter(pl.col("owner").is_null() & pl.col("price").is_not_null()) \
            if "owner" in board.columns else board.head(0)
        free_labels = {
            f"{r['web_name']} · {r['team_name']} · {eur(r['price'])}": r["fpl_id"]
            for r in free.sort("web_name").iter_rows(named=True)
        }
        o1, o2, o3 = st.columns(3)
        horizon = o1.number_input("Plan horizon (gameweeks)", 1, len(ahead), min(4, len(ahead)),
                                  key="opt_horizon", help=f"Counted from GW{ahead[0]}.")
        max_buys = o2.number_input("Max buys", 1, 3, 3, key="opt_buys")
        reserve = o3.number_input("Keep in reserve €M", 0.0, 1000.0, 0.0, step=1.0,
                                  format="%.1f", key="opt_reserve")
        market = st.multiselect(
            "Free players on today's market", list(free_labels), key="opt_market",
            placeholder="Optional — tick who's on Mister's market today",
            help="Mister's daily market isn't captured. Players owned by other managers "
                 "are always considered, at their clause.",
        )
        ogws = tuple(ahead[: int(horizon)])
        span = f"GW{ogws[0]}" if len(ogws) == 1 else f"GW{ogws[0]}–{ogws[-1]}"
        with st.spinner("Scoring every target…"):
            res = _optimize(tuple(opt_ids), ogws, float(money), int(max_buys), float(reserve),
                            tuple(free_labels[m] for m in market))
        if res["base_xi"] is None:
            st.warning("This squad can't field a legal eleven, so there's no baseline to improve on.")
        else:
            plan = res["plan"]
            if plan.is_empty():
                st.info(f"No buy adds 0.5+ xP over {span} within €{res['spendable']:.1f}M.")
            else:
                gain = res["final_xp"] - res["base_xp"]
                with st.container(border=True):
                    st.markdown(f"#### :material/trending_up: Recommended: buy "
                                f"{' + '.join(plan['web_name'].to_list())}")
                    k1, k2, k3 = st.columns(3)
                    k1.metric(f"Extra xP, {span}", f"+{gain:.1f}")
                    k2.metric("Total cost", eur(float(plan["cost"].sum())))
                    k3.metric("Money left", eur(float(plan["money_left"][-1])))
                    st.dataframe(
                        plan.select("web_name", "position", "team_name", "how", "owner", "cost", "gain"),
                        hide_index=True, width="stretch",
                        column_config={
                            "web_name": "Player", "position": st.column_config.TextColumn("Pos", width="small"),
                            "team_name": "Club", "how": "How", "owner": "From",
                            "cost": st.column_config.NumberColumn("Cost", format="€%.1fM"),
                            "gain": st.column_config.NumberColumn("xP gain", format="+%.1f"),
                        },
                    )
                    fxi = res["final_xi"]
                    if fxi is not None:
                        fst = fxi["starters"]
                        cap = fst.filter(pl.col("fpl_id") == fxi["captain"]).row(0, named=True) \
                            if fxi["captain"] is not None else None
                        st.markdown(
                            f"**XI after buying** · {fxi['formation']} · {fxi['xp']:.1f} xP"
                            + (f" · captain **{cap['web_name']}** ×{fxi['captain_multiplier']:g}"
                               if cap else ""))
                        st.caption(" · ".join(
                            f"**{pos}** " + ", ".join(fst.filter(pl.col("position") == pos)["web_name"].to_list())
                            for pos in squad.POSITIONS if fst.filter(pl.col("position") == pos).height))
                        sells = res["bench_after"]
                        if not sells.is_empty():
                            st.caption(":material/sell: Consider selling (out of the XI after): " + ", ".join(
                                f"{r['web_name']} ({r['position']}, {r['xp']:.1f} xP)"
                                for r in sells.sort("xp").iter_rows(named=True)))

            alts = res["alternatives"]
            if not alts.is_empty():
                st.markdown("**Cheaper alternatives** — combos that keep more money back")
                st.dataframe(
                    alts.select("combo", "cost", "money_left", "gain", "gain_per_gw", "captain"),
                    hide_index=True, width="stretch",
                    column_config={
                        "combo": "Buy", "cost": st.column_config.NumberColumn("Cost", format="€%.1fM"),
                        "money_left": st.column_config.NumberColumn("Money left", format="€%.1fM"),
                        "gain": st.column_config.NumberColumn("xP gain", format="+%.1f"),
                        "gain_per_gw": st.column_config.NumberColumn("Per GW", format="+%.1f"),
                        "captain": "Captain",
                    },
                )
            singles = res["singles"]
            if not singles.is_empty():
                with st.expander("Top 15 single buys"):
                    st.dataframe(
                        singles.head(15).select("web_name", "position", "team_name", "how", "owner",
                                                "cost", "xp", "gain", "gain_per_m"),
                        hide_index=True, width="stretch",
                        column_config={
                            "web_name": "Player", "position": st.column_config.TextColumn("Pos", width="small"),
                            "team_name": "Club", "how": "How", "owner": "From",
                            "cost": st.column_config.NumberColumn("Cost", format="€%.1fM"),
                            "xp": st.column_config.NumberColumn("xP", format="%.1f"),
                            "gain": st.column_config.NumberColumn("XI gain", format="+%.1f"),
                            "gain_per_m": st.column_config.NumberColumn("Gain/€M", format="%.2f"),
                        },
                    )
            st.caption("Projections: the order is more reliable than the exact numbers. "
                       "Squad size and per-club limits aren't enforced (Mister's aren't known).")

# --- Swaps -----------------------------------------------------------------------
with t_tr:
    if not ids or not gw_key or proj is None:
        st.info("Needs a squad and at least one gameweek.")
    else:
        st.caption(f"One-for-one swaps for the **{source.lower()}** over {gw_txt}, "
                   f"with {eur(float(money))} to spend (sale value comes back).")
        swaps = _transfers(ids, gw_key, float(money))
        if swaps.is_empty():
            st.success("No single swap gains xP with this money. Your squad is already the best "
                       "one-for-one option.", icon=":material/check:")
        else:
            best = swaps.row(0, named=True)
            st.markdown(f"**Best swap:** {best['out_name']} → **{best['in_name']}** "
                        f"(+{best['xp_gain']:.2f} xP, {eur(best['bank_after'])} left)")
            top = float(swaps["xp_gain"].max())
            st.dataframe(
                swaps.select(
                    "position", "out_name", "in_name", "in_team",
                    queries.owner_expr_for("in_owner", "in_price"),
                    "in_cost", "xp_gain", "bank_after",
                ),
                hide_index=True, width="stretch",
                column_config={
                    "position": st.column_config.TextColumn("Pos", width="small"),
                    "out_name": "Sell", "in_name": "Buy", "in_team": "Club",
                    "Owner": st.column_config.TextColumn("Owner"),
                    "in_cost": st.column_config.NumberColumn(
                        "Cost", format="€%.1fM",
                        help="Market value if he is free; his release clause if another "
                             "manager owns him."),
                    "xp_gain": st.column_config.ProgressColumn(
                        "xP gain", format="+%.2f", min_value=0.0, max_value=max(top, 0.01)),
                    "bank_after": st.column_config.NumberColumn("Money after", format="€%.1fM"),
                },
            )

# --- Edit squad ------------------------------------------------------------------
with t_edit:
    st.caption("A saved squad for what-ifs. Pick **Saved squad** at the top to see its lineup "
               "and swaps. Type any part of a name; accents don't matter.")
    # Options are the display strings themselves; a duplicate (same name, club and
    # price) gets its id appended so every label maps back to exactly one player.
    labels: dict[int, str] = {}
    seen: set[str] = set()
    for r in board.select("fpl_id", "web_name", "full_name", "team_name", "price").iter_rows(named=True):
        alias = _search_alias(r["web_name"], r["full_name"])
        text = f"{r['web_name']} · {r['team_name']} · {eur(r['price'])}" + (f" · {alias}" if alias else "")
        if text in seen:
            text = f"{text} · #{r['fpl_id']}"
        seen.add(text)
        labels[r["fpl_id"]] = text
    ids_by_label = {v: k for k, v in labels.items()}
    by_pos = {
        pos: board.filter(pl.col("position") == pos).sort("web_name")["fpl_id"].to_list()
        for pos in squad.POSITIONS
    }
    if real and st.button("Copy my Mister squad here", icon=":material/content_copy:"):
        squad.save_squad(list(real))
        _clear_caches()
        st.session_state[SAVED_FLAG] = True
        st.rerun()
    with st.form("squad_editor", border=True):
        picks: dict[str, list[int]] = {}
        cols = st.columns(2)
        for i, pos in enumerate(squad.POSITIONS):
            options = [labels[p] for p in by_pos[pos]]
            in_pos = set(by_pos[pos])
            default = [labels[p] for p in saved if p in in_pos and p in labels]
            with cols[i % 2]:
                # No per-position cap: the league does not set one.
                chosen = st.multiselect(pos, options, default=default)
                picks[pos] = [ids_by_label[c] for c in chosen]
        if st.form_submit_button("Save squad", type="primary", icon=":material/save:"):
            chosen_ids = [fid for pos in squad.POSITIONS for fid in picks[pos]]
            # With no per-position caps the total is the only limit.
            if len(chosen_ids) > squad.SQUAD_SIZE:
                st.error(
                    f"{len(chosen_ids)} players picked — a squad holds at most "
                    f"{squad.SQUAD_SIZE}. Remove {len(chosen_ids) - squad.SQUAD_SIZE}."
                )
            else:
                squad.save_squad(chosen_ids)
                _clear_caches()
                st.session_state[SAVED_FLAG] = True
                st.rerun()
    st.caption(
        "Any mix of positions; the best XI still needs 1 GK, 3+ DEF, 2+ MID and 1+ FWD. "
        "Squad size (15) and the 3-per-club limit are FPL's — BeManager's aren't documented."
    )
