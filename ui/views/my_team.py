"""My Team: the optimizer (best buys for the real Mister squad), the saved
squad, its best eleven, and the single swaps worth making."""

from __future__ import annotations

import unicodedata

import polars as pl
import streamlit as st

from flive import optimizer, queries, squad

from ui.common import _gameweeks, _league_projections, _players, eur

BANK_KEY = "my_team_bank"   # read by the home page too
SAVED_FLAG = "_my_team_saved"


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


def _clear_caches() -> None:
    _squad_proj.clear()
    _transfers.clear()


CAPTAIN_HELP = (
    "Captain's points are multiplied by his Mister value: under €5M ×3, "
    "€5M–€10M ×2, €10M+ ×1.5. So the pick is the starter with the most extra "
    "points, (multiplier − 1) × xP — often a cheap player, not the top scorer."
)


def _card(row: dict, captain: int | None, vice: int | None) -> None:
    is_cap, is_vice = row["fpl_id"] == captain, row["fpl_id"] == vice
    mark = " (C)" if is_cap else " (V)" if is_vice else ""
    rating = f"{row['rating_mu']:.2f}" if row.get("rating_mu") is not None else "—"
    with st.container(border=True):
        st.markdown(f"**{row['web_name']}{mark}**")
        st.caption(f"{row['team_name']} · {row['xp']:.1f} xP · {rating}")
        if (is_cap or is_vice) and row.get("multiplier") is not None:
            st.caption(f"×{row['multiplier']:g} · +{row['captain_extra']:.1f} as captain")


def _line(rows: list[dict], captain: int | None, vice: int | None, width: int = 5) -> None:
    """One line of the pitch, centred in a five-slot row."""
    n = len(rows)
    pad = (width - n) / 2
    weights = ([pad] if pad > 0 else []) + [1] * n + ([pad] if pad > 0 else [])
    cols = st.columns(weights)
    offset = 1 if pad > 0 else 0
    for i, row in enumerate(rows):
        with cols[i + offset]:
            _card(row, captain, vice)


st.title("My Team")

if st.session_state.pop(SAVED_FLAG, False):
    st.toast("Squad saved.", icon=":material/check:")

board = _players()
saved = squad.load_squad()

if board.is_empty():
    st.info("No player data yet — start the ingest daemon with `uv run flive-ingest`.")
    st.stop()


# --- Optimizer -----------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def _optimize(ids: tuple[int, ...], gws: tuple[int, ...], budget: float, max_buys: int,
              reserve: float, extra: tuple[int, ...]) -> dict:
    return optimizer.optimize(
        list(ids), list(gws), budget, proj=_league_projections(gws), max_buys=max_buys,
        reserve_m=reserve, extra_candidates=list(extra),
    )


def _optimizer_section() -> None:
    st.subheader("Optimizer")
    real = queries.my_mister_squad()
    opt_ids = real or squad.load_squad()
    if not opt_ids:
        st.caption("No Mister squad captured and no saved squad — nothing to optimise.")
        return
    if not real:
        st.caption("No Mister squad in the latest values capture — using the saved squad.")
    upcoming = _gameweeks()
    start = queries.next_deadline_gw()
    ahead = [g for g in upcoming if start is None or g >= start]
    if not ahead:
        st.caption("No upcoming gameweeks to plan for.")
        return

    free = board.filter(pl.col("owner").is_null() & pl.col("price").is_not_null()) \
        if "owner" in board.columns else board.head(0)
    free_labels = {
        f"{r['web_name']} · {r['team_name']} · {eur(r['price'])}": r["fpl_id"]
        for r in free.sort("web_name").iter_rows(named=True)
    }
    c1, c2, c3, c4 = st.columns(4)
    money = c1.number_input("Money €M", -100.0, 1000.0,
                            float(st.session_state.get(BANK_KEY, squad.load_bank())),
                            step=0.1, format="%.1f", key="opt_money",
                            help="Your Mister balance. Remembered between sessions.")
    if float(money) != squad.load_bank():
        squad.save_bank(float(money))
    st.session_state[BANK_KEY] = float(money)
    horizon = c2.number_input("Gameweeks", 1, len(ahead), min(4, len(ahead)), key="opt_horizon",
                              help=f"How many gameweeks to plan for, from GW{ahead[0]}.")
    max_buys = c3.number_input("Max buys", 1, 3, 3, key="opt_buys")
    reserve = c4.number_input("Keep in reserve €M", 0.0, 1000.0, 0.0, step=1.0, format="%.1f",
                              key="opt_reserve")
    market = st.multiselect(
        "Free market players available today", list(free_labels), key="opt_market",
        help="Mister's daily market isn't captured — tick who is on it today. "
             "Players owned by other managers are always considered, at their clause.",
    )
    gws = tuple(ahead[: int(horizon)])
    gw_span = f"GW{gws[0]}" if len(gws) == 1 else f"GW{gws[0]}–{gws[-1]}"
    with st.spinner("Scoring every target…"):
        res = _optimize(tuple(opt_ids), gws, float(money), int(max_buys), float(reserve),
                        tuple(free_labels[m] for m in market))
    if res["base_xi"] is None:
        st.warning("This squad can't field a legal eleven, so there's no baseline to improve on.")
        return

    plan = res["plan"]
    if plan.is_empty():
        st.info(f"No buy adds 0.5+ xP over {gw_span} within €{res['spendable']:.1f}M.")
    else:
        names = " + ".join(plan["web_name"].to_list())
        st.success(
            f"**Buy {names}** → **+{res['final_xp'] - res['base_xp']:.1f} xP** over {gw_span}, "
            f"€{plan['money_left'][-1]:.1f}M left.", icon=":material/trending_up:")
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
    st.caption("Projections; rank order is more reliable than exact numbers. "
               "Squad size and per-club limits aren't enforced — Mister's aren't known.")

    alts = res["alternatives"]
    if not alts.is_empty():
        st.markdown("**Alternatives** — combos that keep more money back")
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

    fxi = res["final_xi"]
    if not plan.is_empty() and fxi is not None:
        starters = fxi["starters"]
        cap = starters.filter(pl.col("fpl_id") == fxi["captain"]).row(0, named=True) \
            if fxi["captain"] is not None else None
        line = ", ".join(
            f"{pos}: " + ", ".join(starters.filter(pl.col("position") == pos)["web_name"].to_list())
            for pos in squad.POSITIONS if starters.filter(pl.col("position") == pos).height
        )
        cap_txt = (f" · captain **{cap['web_name']}** ×{fxi['captain_multiplier']:g} "
                   f"(+{fxi['captain_bonus']:.1f})" if cap else "")
        st.markdown(f"**XI after the plan** · {fxi['formation']} · {fxi['xp']:.1f} xP{cap_txt}")
        st.caption(line)
        sells = res["bench_after"]
        if not sells.is_empty():
            st.caption("Consider selling (out of the XI after the plan): " + ", ".join(
                f"{r['web_name']} ({r['position']}, {r['xp']:.1f} xP)"
                for r in sells.sort("xp").iter_rows(named=True)))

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


_optimizer_section()

# --- Squad editor --------------------------------------------------------------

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

with st.expander("Edit squad", expanded=not saved, icon=":material/edit:"):
    with st.form("squad_editor", border=False):
        picks: dict[str, list[int]] = {}
        cols = st.columns(2)
        for i, pos in enumerate(squad.POSITIONS):
            options = [labels[p] for p in by_pos[pos]]
            in_pos = set(by_pos[pos])
            default = [labels[p] for p in saved if p in in_pos]
            with cols[i % 2]:
                # No per-position cap: the league does not set one.
                chosen = st.multiselect(pos, options, default=default)
                picks[pos] = [ids_by_label[c] for c in chosen]
        bank = st.number_input(
            "Money €M", -100.0, 1000.0, float(st.session_state.get(BANK_KEY, 0.0)),
            step=0.1, format="%.1f",
            help="Your Mister balance, for transfer suggestions. Kept for this "
                 "browser session only — it is not saved with the squad.",
        )
        if st.form_submit_button("Save squad", type="primary"):
            st.session_state[BANK_KEY] = float(bank)
            chosen_ids = [fid for pos in squad.POSITIONS for fid in picks[pos]]
            # With no per-position caps the total is the only limit, so it is
            # checked here rather than left to raise inside save_squad.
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
        "Any mix of positions; the best XI still needs 1 GK, 3+ DEF, 2+ MID "
        "and 1+ FWD. Squad size (15) and the 3-per-club limit are FPL's — "
        "BeManager's aren't documented."
    )

if not saved:
    st.info("No squad saved yet. Pick your fifteen in **Edit squad** above.")
    st.stop()

# --- Gameweeks -----------------------------------------------------------------
gw_options = _gameweeks()
if not gw_options:
    st.info(
        "No fixture list yet. The slow loop writes it on its first tick — "
        "start the ingest daemon with `uv run flive-ingest`."
    )
    st.stop()

gws = st.multiselect(
    "Gameweeks", gw_options,
    default=[g for g in [queries.next_deadline_gw()] if g in gw_options] or gw_options[:1],
    key="my_team_gws",
    help="Pick several to plan a run; a double gameweek counts twice.",
)
if not gws:
    st.info("Pick at least one gameweek.")
    st.stop()
gw_key = tuple(sorted(gws))

if _league_projections(gw_key).is_empty():
    st.warning(
        "Nothing to project yet. Club attack and defence ratings "
        "come from matches already played, so there is nothing to "
        "build on until the season's first gameweek has finished."
    )
    st.stop()

ids = tuple(saved)
proj = _squad_proj(ids, gw_key)
problems = squad.squad_problems(proj)
if problems:
    st.warning("Squad check: " + " · ".join(problems), icon=":material/rule:")

# --- Best XI -------------------------------------------------------------------
try:
    xi = squad.best_xi(proj)
except ValueError:
    xi = None
    st.warning("This squad can't field a legal eleven yet — fill the missing positions.")

if xi is not None:
    starters = xi["starters"]
    names = dict(zip(proj["fpl_id"].to_list(), proj["web_name"].to_list()))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Formation", xi["formation"], border=True)
    m2.metric("XI xP", f"{xi['xp']:.1f}", border=True,
              help="The eleven's xP plus the captain's extra points.")
    cap_mult = xi.get("captain_multiplier")
    m3.metric("Captain", names.get(xi["captain"], "—"),
              f"×{cap_mult:g} · +{xi['captain_bonus']:.1f} xP" if cap_mult else None,
              delta_color="off", border=True, help=CAPTAIN_HELP)
    vice_mult = xi.get("vice_multiplier")
    vice_extra = (starters.filter(pl.col("fpl_id") == xi["vice_captain"])["captain_extra"].item()
                  if xi["vice_captain"] is not None and "captain_extra" in starters.columns else None)
    m4.metric("Vice", names.get(xi["vice_captain"], "—"),
              f"×{vice_mult:g} · +{vice_extra:.1f} xP" if vice_mult and vice_extra is not None else None,
              delta_color="off", border=True, help="Takes the armband if the captain doesn't play.")
    for label, key in (("Captain", "captain_notes"), ("Vice", "vice_notes")):
        for note in xi.get(key) or []:
            st.caption(f":material/warning: {label}: {note}")

    st.subheader("Best XI")
    for pos in squad.POSITIONS:
        rows = starters.filter(pl.col("position") == pos).to_dicts()
        if rows:
            _line(rows, xi["captain"], xi["vice_captain"])

    st.markdown("**Bench**")
    bench = xi["bench"].to_dicts()
    if bench:
        bcols = st.columns(max(len(bench), 4))
        for i, row in enumerate(bench):
            with bcols[i]:
                st.caption(f"{i + 1}. {row['position']}")
                _card(row, None, None)

# --- Transfers -----------------------------------------------------------------
st.subheader("Transfer suggestions")
bank = float(st.session_state.get(BANK_KEY, 0.0))
swaps = _transfers(ids, gw_key, bank)
if swaps.is_empty():
    st.caption(f"No single swap gains xP with €{bank:.1f}M to spend.")
else:
    top = float(swaps["xp_gain"].max())
    st.dataframe(
        swaps.select(
            "position", "out_name", "out_team", "out_price",
            "in_name", "in_team", "in_price", queries.owner_expr_for("in_owner", "in_price"),
            "in_cost", "xp_gain", "bank_after",
        ),
        hide_index=True, width="stretch",
        column_config={
            "position": st.column_config.TextColumn("Pos", width="small"),
            "out_name": "Out", "out_team": "Out club",
            "out_price": st.column_config.NumberColumn("€ out", format="€%.1fM"),
            "in_name": "In", "in_team": "In club",
            "in_price": st.column_config.NumberColumn("€ in", format="€%.1fM"),
            "Owner": st.column_config.TextColumn("In owner"),
            "in_cost": st.column_config.NumberColumn(
                "Cost", format="€%.1fM",
                help="Market value if he is free; his release clause if another "
                     "manager owns him.",
            ),
            "xp_gain": st.column_config.ProgressColumn(
                "xP gain", format="+%.2f", min_value=0.0, max_value=max(top, 0.01),
            ),
            "bank_after": st.column_config.NumberColumn("Money after", format="€%.1fM"),
        },
    )
