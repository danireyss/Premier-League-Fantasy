"""Rivals: every manager's estimated cash, and who can afford your clauses."""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import polars as pl
import streamlit as st

from flive import config, queries, rivals

from ui.common import PALETTE, _market, _theme, ink

money = st.column_config.NumberColumn(format="€%.1fM")


@st.cache_data(ttl=600, show_spinner=False)
def _balances(cash_m: float | None, stamp: str | None, known: str) -> tuple[pl.DataFrame, dict, list, list] | None:
    inputs = rivals.load_inputs()
    if inputs is None:
        return None
    scan, feed, snaps, hist, lineups = inputs
    return rivals.balances(scan, feed, queries.MY_MANAGER, cash_m, snaps, hist, lineups), scan, feed, snaps


st.title("Rivals")
anchor = rivals.load_my_balance()
loaded = _balances(anchor[0] if anchor else None, anchor[1] if anchor else None,
                   json.dumps(rivals.load_known(), sort_keys=True))
if loaded is None:
    st.info(
        "No ownership scan yet. It needs your OK each time (about 530 requests on your "
        "Mister account): run `scripts/mister/scan_owners.js`, then export the feed. "
        "See CLAUDE.md, *Rivals*."
    )
    st.stop()
board, scan, feed, snaps = loaded
if snaps:
    st.caption(
        f"Daily refresh: {len(snaps)} squad snapshot{'s' if len(snaps) != 1 else ''}, tracking clause "
        f"raises exactly since {snaps[0]['captured_at'][:10]}; last {snaps[-1]['captured_at'][:16].replace('T', ' ')} UTC. "
        "Refresh with `scripts/mister/refresh_rivals.js` + `uv run flive-rivals-import` (your OK each time)."
    )
else:
    st.caption("No daily refresh yet: every clause raise is estimated. See CLAUDE.md, *Rivals*.")
k = board["raise_factor"][0]

st.caption(
    "Mister never shows other managers' money, so this rebuilds it from public data: start + "
    "gameweek income (points × rate + €0.3M × place) + phase bonuses + every sale − every buy − "
    "clause ticks. Your own balance history (exact) sets the start, and the factor for clause ticks "
    f"nobody can see any more: real ≈ **{k:.2f}×** visible. "
    "Mister keeps only each player's last 5 transfers, so older ones are estimated from what "
    "is visible (Lost transfers ± band). **Max** = no hidden ticks and lost transfers at the top "
    "of their band. **Start** = €40M − the value (on 3 Aug) of the squad Mister gave each manager, "
    "from players' value histories; yours is exact. Tested blind on a real account, it got the "
    "start squad within about €1M and lost transfers within about €2M. The hidden-tick factor can only be measured "
    "on you, so heavy tick buyers may sit anywhere between Estimate and Max."
)

# --- Table + chart ----------------------------------------------------------------
view = board.select(
    pl.col("manager").alias("Manager"),
    pl.col("cash_est").alias("Estimate"),
    pl.col("cash_high").alias("Max"),
    pl.col("known_at").str.slice(0, 10).alias("Real balance from"),
    pl.col("start").alias("Start"),
    pl.col("squad_value").alias("Squad value"),
    pl.col("earned").alias("Earned"),
    pl.col("bonuses").alias("Bonuses"),
    (pl.col("sales") - pl.col("buys")).alias("Net trading"),
    pl.col("raises_seen").alias("Clause raises seen"),
    pl.col("raises_tracked").alias("Raises tracked"),
    pl.col("lost_m").alias("Lost transfers (est.)"),
    pl.col("lost_band").alias("± lost"),
    pl.col("points").alias("Pts"),
    pl.col("trades").alias("Moves"),
)
left, right = st.columns([3, 2])
with left:
    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={c: money for c in ("Estimate", "Max", "Start", "Squad value", "Earned",
                                          "Bonuses", "Net trading", "Clause raises seen",
                                          "Raises tracked", "Lost transfers (est.)", "± lost")},
    )
with right:
    chart_df = board.select("manager", "cash_est", "cash_high").to_pandas()
    order = chart_df["manager"].tolist()
    blue = PALETTE[_theme()][0]
    base = alt.Chart(chart_df).encode(y=alt.Y("manager:N", sort=order, title=None))
    rng = base.mark_rule(strokeWidth=2, color=blue, opacity=0.45).encode(
        x=alt.X("cash_est:Q", title="Cash €M"), x2="cash_high:Q")
    est = base.mark_point(filled=True, size=90, color=blue, opacity=1).encode(
        x="cash_est:Q", tooltip=["manager", alt.Tooltip("cash_est:Q", format=".1f", title="Estimate"),
                                 alt.Tooltip("cash_high:Q", format=".1f", title="Max")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4], color=ink()).encode(x="x:Q")
    st.altair_chart(rng + est + zero, width="stretch")
    st.caption("Dot = estimate, line runs to the max.")

# --- Who can take your players ---------------------------------------------------------
st.subheader("Who can afford your clauses")
market = _market()
mine = market.filter(pl.col("owner") == queries.MY_MANAGER).filter(pl.col("clause_m").is_not_null())
if mine.is_empty():
    st.caption("No values capture with your squad yet.")
else:
    rivals_ = board.filter(pl.col("manager") != queries.MY_MANAGER)
    rows = []
    for p in mine.sort("clause_m").iter_rows(named=True):
        can = rivals_.filter(pl.col("cash_est") >= p["clause_m"])["manager"].to_list()
        maybe = rivals_.filter((pl.col("cash_est") < p["clause_m"]) & (pl.col("cash_high") >= p["clause_m"]))["manager"].to_list()
        rows.append({"Player": p["web_name"], "Pos": p["position"], "Clause": p["clause_m"],
                     "Can afford": len(can), "Who": ", ".join(can), "Maybe": ", ".join(maybe)})
    st.dataframe(pl.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Clause": money,
                                "Can afford": st.column_config.ProgressColumn(min_value=0, max_value=rivals_.height, format="%d")})
    st.caption(
        "One clause buy per manager per day, none within 24h of a gameweek starting. "
        f"Raising a clause to the {config.CLAUSE_MAX_MULT:.0f}× max costs what you paid for him "
        f"(price ÷ {config.CLAUSE_MAX_MULT - config.CLAUSE_DEFAULT_MULT:g} per +1×)."
    )

# --- One manager's log -------------------------------------------------------------------
st.subheader("Transfer log")
names = board["manager"].to_list()
who = st.selectbox("Manager", names, index=0)
uid = board.filter(pl.col("manager") == who)["uid"][0]
log = rivals.manager_log(scan, uid, feed)
st.dataframe(
    log.rename({"date": "Date", "side": "Side", "type": "How", "slug": "Player",
                "from": "From", "to": "To", "cash_m": "Cash €M"}),
    hide_index=True, width="stretch", height=360,
    column_config={"Cash €M": st.column_config.NumberColumn(format="%+.1f"),
                   "Date": st.column_config.DateColumn(format="D MMM YYYY")},
)
