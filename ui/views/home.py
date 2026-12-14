"""This Gameweek: what a manager wants to see before the deadline."""

from __future__ import annotations

from datetime import datetime, timezone

import polars as pl
import streamlit as st
from streamlit.errors import StreamlitAPIException

from flive import mister, queries, squad, team_news

from ui.common import _gameweeks, _kickoff_note, _league_projections

MY_TEAM = "ui/views/my_team.py"
BANK_KEY = "my_team_bank"   # set by the My Team page
TOP = 5
SAFE_MINS = 60


@st.cache_data(ttl=300, show_spinner=False)
def _home_squad(ids: tuple[int, ...], gw: int) -> pl.DataFrame:
    return squad.squad_projection(list(ids), [gw], proj=_league_projections((gw,)))


@st.cache_data(ttl=300, show_spinner=False)
def _home_transfers(ids: tuple[int, ...], gw: int, bank: float) -> pl.DataFrame:
    return squad.transfer_suggestions(
        list(ids), [gw], bank, n=3, proj=_league_projections((gw,))
    )


@st.cache_data(ttl=300, show_spinner=False)
def _dream_xi(gw: int) -> dict | None:
    """The best legal eleven and captain from every projected player, by the
    same rules as the user's own XI (Mister positions, captain multiplier)."""
    proj = _league_projections((gw,))
    ids = sorted(proj["fpl_id"].drop_nulls().unique().to_list())
    try:
        return squad.best_xi(squad.squad_projection(ids, [gw], proj=proj))
    except ValueError:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def _captain_options(ids: tuple[int, ...], gw: int) -> pl.DataFrame:
    proj = squad.squad_projection(list(ids), [gw], proj=_league_projections((gw,)))
    opts = squad.captain_options(proj)
    if opts.is_empty():
        return opts
    fx = (
        _league_projections((gw,))
        .group_by("fpl_id")
        .agg(pl.concat_str([pl.col("opponent"), pl.lit(" ("), pl.col("venue"), pl.lit(")")])
             .str.join(", ").alias("fixture"))
    )
    recent = (
        mister.matches().filter(pl.col("gw") < gw).sort("gw")
        .group_by("fpl_id").agg(pl.col("rating").tail(4).alias("recent"))
        .with_columns(pl.col("recent").list.eval(pl.element().round(1).cast(pl.Utf8))
                      .list.join(" · ").alias("recent"))
    )
    return opts.join(fx, on="fpl_id", how="left").join(recent, on="fpl_id", how="left")


def _who(r: dict) -> str:
    return f"**{r['web_name']}** (×{r['multiplier']:g}, +{r['captain_extra']:.1f} xP)"


def captain_section(gw: int) -> None:
    """Who to captain from the squad Mister lists under the user's name."""
    st.subheader(f"Captain · GW{gw}")
    ids = queries.my_mister_squad()
    if not ids:
        st.info(
            f"No Mister squad on file for {queries.MY_MANAGER}. Import a values "
            "capture (`uv run flive-mister-values`) to load it."
        )
        return
    opts = _captain_options(tuple(sorted(ids)), gw)
    pick = squad.captain_pick(opts)
    if pick is None:
        st.info("No projections for your players this gameweek.")
        return
    top = pick["pick"]
    c1, c2 = st.columns([1, 2])
    c1.metric(
        "Captain", top["web_name"], f"×{top['multiplier']:g} · +{top['captain_extra']:.1f} xP",
        delta_color="off", border=True,
        help="Mister's captain multiplier depends on his market value: under €5M ×3, "
             "€5M–€10M ×2, €10M+ ×1.5. Ranked by what the armband adds, "
             "(multiplier − 1) × xP — not by who scores most.",
    )
    lines = []
    if top.get("notes"):
        lines.append(f":material/warning: {top['notes']}.")
    fb = pick.get("fallback")
    if fb is not None:
        if fb.get("_same"):
            lines.append(f"If his value crosses the line, he is still the best pick at ×{fb['multiplier']:g}.")
        else:
            line = f"If it crosses before the deadline, captain {_who(fb)} instead"
            fs = pick.get("fallback_safe")
            if fs is not None:
                line += (f" — or {_who(fs)} if you want a near-certain starter "
                         f"({fb['web_name']} starts {fb['p_start']:.0%} of the time)")
            lines.append(line + ".")
    if pick.get("safe") is not None:
        sf = pick["safe"]
        lines.append(
            f"{top['web_name']} starts {top['p_start']:.0%} of the time; "
            f"{_who(sf)} is the near-certain alternative."
        )
    with c2:
        for line in lines or ["No value caveats — his multiplier is safe until the deadline."]:
            st.markdown(line)
        st.caption("Check his value on Mister just before the deadline: values move overnight.")

    st.dataframe(
        opts.select(
            "web_name", "position", "price", "multiplier", "fixture", "xp",
            "captain_extra",
            *[(pl.col(c) * 100).alias(c) for c in ("p_start", "p_excellent", "p_negative")],
            "recent",
        ),
        hide_index=True, width="stretch",
        column_config={
            "web_name": "Player",
            "position": st.column_config.TextColumn("Pos", width="small"),
            "price": st.column_config.NumberColumn("€M", format="€%.2fM"),
            "multiplier": st.column_config.NumberColumn("×", format="×%.1f"),
            "fixture": "Fixture",
            "xp": st.column_config.NumberColumn("xP", format="%.1f"),
            "captain_extra": st.column_config.ProgressColumn(
                "Captain +", format="+%.1f", min_value=0.0,
                max_value=float(max(opts["captain_extra"].max() or 1.0, 1.0)),
                help="Extra points the armband adds: (multiplier − 1) × xP.",
            ),
            "p_start": st.column_config.NumberColumn("Starts", format="%.0f%%",
                                                     help="Chance he starts, given he plays."),
            "p_excellent": st.column_config.NumberColumn("P(10+)", format="%.0f%%"),
            "p_negative": st.column_config.NumberColumn("P(neg)", format="%.0f%%"),
            "recent": st.column_config.TextColumn("Last ratings", help="Sofascore, oldest first."),
        },
    )


def _link(label: str) -> None:
    # The page has to be registered in st.navigation for page_link to resolve.
    try:
        st.page_link(MY_TEAM, label=label, icon=":material/arrow_forward:")
    except StreamlitAPIException:
        st.caption(f"{label} — open My Team from the sidebar.")


def _top_table(df: pl.DataFrame, value: str, label: str, fmt: str) -> None:
    st.dataframe(
        df.select("web_name", "team_name", "position", value),
        hide_index=True, width="stretch",
        column_config={
            "web_name": "Player", "team_name": "Club",
            "position": st.column_config.TextColumn("Pos", width="small"),
            value: st.column_config.NumberColumn(label, format=fmt),
        },
    )


st.title("This Gameweek")
st.caption(_kickoff_note())

gw_options = _gameweeks()
if not gw_options:
    st.info(
        "No fixture list yet. The slow loop writes it on its first tick — "
        "start the ingest daemon with `uv run flive-ingest`."
    )
    st.stop()
# The page is about the next deadline: the first "upcoming" gameweek can still
# be under way (its later matches not yet played), and its lineup is locked.
gw = queries.next_deadline_gw() or gw_options[0]
proj = _league_projections((gw,))
if proj.is_empty():
    st.warning(
        "Nothing to project yet. Club attack and defence ratings "
        "come from matches already played, so there is nothing to "
        "build on until the season's first gameweek has finished."
    )
    st.stop()

# --- Captain -------------------------------------------------------------------
# The armband is set for the next gameweek nobody has kicked off in yet, which
# can be one past the first "upcoming" gameweek while that one is under way.
captain_section(gw)

# --- Your team -----------------------------------------------------------------
st.subheader(f"Your team · GW{gw}")
# The real Mister squad (latest values capture); the saved My Team squad only
# when no capture lists the user's players.
saved = queries.my_mister_squad() or squad.load_squad()
if not saved:
    st.info("Save your squad to see your best eleven, captain and transfers here.")
    _link("Set up My Team")
else:
    ids = tuple(sorted(saved))
    mine = _home_squad(ids, gw)
    try:
        xi = squad.best_xi(mine)
    except ValueError:
        xi = None
    bank = float(st.session_state.get(BANK_KEY, squad.load_bank()))
    swaps = _home_transfers(ids, gw, bank)

    cols = st.columns(5)
    if xi is None:
        cols[0].metric("XI xP", "—", border=True, help="No legal eleven in this squad yet.")
        cols[1].metric("Captain", "—", border=True)
    else:
        cap = mine.filter(pl.col("fpl_id") == xi["captain"]).row(0, named=True)
        cols[0].metric(f"XI xP · {xi['formation']}", f"{xi['xp']:.1f}", border=True)
        mult = xi.get("captain_multiplier")
        cols[1].metric(
            "Captain", cap["web_name"],
            f"×{mult:g} · +{xi['captain_bonus']:.1f} xP" if mult else f"{cap['xp']:.1f} xP",
            delta_color="off", border=True,
            help="Captain multiplier by Mister value: under €5M ×3, €5M–€10M ×2, "
                 "€10M+ ×1.5. Picked for the most extra points, (multiplier − 1) × xP.",
        )
        for note in xi.get("captain_notes") or []:
            cols[1].caption(f":material/warning: {note}")
    for i in range(3):
        if i < swaps.height:
            s = swaps.row(i, named=True)
            cols[2 + i].metric(
                f"{s['out_name']} → {s['in_name']}", f"+{s['xp_gain']:.1f} xP",
                f"€{s['bank_after']:.1f}M left", delta_color="off", border=True,
            )
        else:
            cols[2 + i].metric(f"Transfer {i + 1}", "—", border=True)
    _link("Open My Team")

# --- Predicted best XI -----------------------------------------------------------
st.subheader(f"Predicted best XI · GW{gw}")
dream = _dream_xi(gw)
if dream is None:
    st.info("No legal eleven can be built from the projections yet.")
else:
    xi_df = dream["starters"]
    cap = xi_df.filter(pl.col("fpl_id") == dream["captain"]).row(0, named=True)
    owned = xi_df.filter(pl.col("owner").is_not_null() & (pl.col("owner") != ""))
    mine_n = xi_df.filter(pl.col("owner") == queries.MY_MANAGER).height
    c = st.columns(4)
    c[0].metric(f"xP · {dream['formation']}", f"{dream['xp']:.1f}", border=True,
                help="Captain bonus included. Ignores budget, clauses and who owns whom.")
    c[1].metric("Captain", cap["web_name"],
                f"×{dream['captain_multiplier']:g} · +{dream['captain_bonus']:.1f} xP",
                delta_color="off", border=True)
    c[2].metric("Already owned", f"{owned.height}/11", border=True,
                help="Players a manager in the league owns (buyable only at their clause).")
    c[3].metric("Yours", f"{mine_n}/11", border=True)
    order = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
    table = xi_df.with_columns(
        pl.col("position").replace_strict(order, default=9).alias("_o"),
        pl.when(pl.col("fpl_id") == dream["captain"])
        .then(pl.col("web_name") + pl.lit(f" (C ×{dream['captain_multiplier']:g})"))
        .otherwise(pl.col("web_name")).alias("player"),
        pl.col("owner").fill_null("").replace("", "free").alias("owner"),
        (pl.col("p_start") * 100).alias("p_start"),
    ).sort(["_o", "xp"], descending=[False, True])
    opp = (_league_projections((gw,)).group_by("fpl_id")
           .agg(pl.concat_str([pl.col("opponent"), pl.lit(" ("), pl.col("venue"), pl.lit(")")])
                .str.join(", ").alias("fixture")))
    table = table.join(opp, on="fpl_id", how="left").sort(["_o", "xp"], descending=[False, True])
    st.dataframe(
        table.select("position", "player", "team_name", "fixture", "owner", "clause_m",
                     "p_start", "xp"),
        hide_index=True, width="stretch", height=35 * (table.height + 1) + 3,
        column_config={
            "position": "Pos", "player": "Player", "team_name": "Club",
            "fixture": "Fixture", "owner": "Owner",
            "clause_m": st.column_config.NumberColumn("Clause", format="€%.1fM"),
            "p_start": st.column_config.ProgressColumn("Starts", format="%.0f%%",
                                                       min_value=0.0, max_value=100.0),
            "xp": st.column_config.NumberColumn("xP", format="%.1f"),
        },
    )

# --- League-wide picks ---------------------------------------------------------
st.subheader(f"Top picks · GW{gw}")
agg = squad.aggregate(proj)
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Most xP**")
    _top_table(agg.sort("xp", descending=True, nulls_last=True).head(TOP),
               "xp", "xP", "%.1f")
with c2:
    st.markdown("**Ceiling**")
    _top_table(agg.sort("p_excellent", descending=True, nulls_last=True).head(TOP),
               "p_excellent", "P(10+)", "percent")
with c3:
    st.markdown("**Safest floor**")
    safe = agg.filter(pl.col("xmins") >= SAFE_MINS).sort(
        ["p_negative", "xp"], descending=[False, True], nulls_last=True
    )
    _top_table(safe.head(TOP), "p_negative", "P(neg)", "percent")

# --- Team news -----------------------------------------------------------------
# Lineup news FPL's injury flags miss (a tactical benching, a late knock). Each
# row overrides a player's chance to be fit and to start for a gameweek range;
# the projections everywhere pick it up (team_news.apply).
with st.expander("Team news overrides", icon=":material/news:"):
    st.caption(
        "Start = P(starts | fit), Fit = P(fit and in the squad); leave one blank "
        "to keep the model's. FPL's own injury flags already apply. Entries for "
        "past gameweeks are dropped on save."
    )
    board = queries.player_board().select("fpl_id", "web_name", "team_name")
    names = {r["fpl_id"]: f"{r['web_name']} ({r['team_name']})" for r in board.iter_rows(named=True)}
    by_label = {v: k for k, v in names.items()}
    news = team_news.frame()
    shown = pl.DataFrame({
        "player": [names.get(i, str(i)) for i in news["fpl_id"].to_list()],
        "gw_from": news["gw_from"], "gw_to": news["gw_to"],
        "start": news["start"], "fit": news["availability"], "note": news["note"],
    }, schema={"player": pl.Utf8, "gw_from": pl.Int32, "gw_to": pl.Int32, "start": pl.Float64,
               "fit": pl.Float64, "note": pl.Utf8})
    edited = st.data_editor(
        shown, num_rows="dynamic", width="stretch", hide_index=True, key="team_news_editor",
        column_config={
            "player": st.column_config.SelectboxColumn("Player", options=sorted(by_label), required=True),
            "gw_from": st.column_config.NumberColumn("From GW", min_value=1, max_value=38, step=1,
                                                     default=gw, required=True),
            "gw_to": st.column_config.NumberColumn("To GW", min_value=1, max_value=38, step=1, default=gw),
            "start": st.column_config.NumberColumn("Start", min_value=0.0, max_value=1.0, step=0.05,
                                                   format="percent"),
            "fit": st.column_config.NumberColumn("Fit", min_value=0.0, max_value=1.0, step=0.05,
                                                 format="percent"),
            "note": st.column_config.TextColumn("Note"),
        },
    )
    if st.button("Save team news", icon=":material/save:"):
        old = {(e["fpl_id"], e["gw_from"], e["gw_to"]): e for e in team_news.load()}
        out = []
        for r in pl.DataFrame(edited).iter_rows(named=True):
            fid = by_label.get(r["player"])
            if fid is None or r["gw_from"] is None or (r["start"] is None and r["fit"] is None):
                continue
            g0 = int(r["gw_from"])
            g1 = int(r["gw_to"]) if r["gw_to"] is not None else g0
            if g1 < gw:
                continue
            prev = old.get((fid, g0, g1), {})
            out.append({"fpl_id": fid, "gw_from": g0, "gw_to": g1, "availability": r["fit"],
                        "start": r["start"], "note": r["note"] or "",
                        "source": prev.get("source", "manual"),
                        "updated_at": prev.get("updated_at") if (prev.get("start"), prev.get("availability"))
                        == (r["start"], r["fit"]) else None})
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for e in out:
            e["updated_at"] = e["updated_at"] or stamp
        team_news.save(out)
        st.cache_data.clear()
        st.rerun()
