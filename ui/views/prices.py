"""Mister market values: movement, the dearest players, and the user's own."""

from __future__ import annotations

import polars as pl
import streamlit as st

from flive import queries

from ui.common import _captures, _market

ARROW = {1: "▲", -1: "▼", 0: "–"}
TOP = 10

money = st.column_config.NumberColumn(format="€%.1fM")
moves = st.column_config.NumberColumn(format="%+.2f")


def _table(df: pl.DataFrame, extra: list[pl.Expr], config: dict | None = None) -> None:
    st.dataframe(
        df.select(
            pl.col("web_name").alias("Player"),
            pl.col("team_name").alias("Club"),
            pl.col("position").alias("Pos"),
            pl.col("price").alias("Value"),
            *extra,
        ),
        hide_index=True, width="stretch",
        column_config={"Value": money, **(config or {})},
    )


def _arrow() -> pl.Expr:
    return pl.col("value_trend").replace_strict(ARROW, default="–", return_dtype=pl.Utf8).alias("Trend")


market = _market()
if market.is_empty():
    st.info(
        "No Mister market values yet. Import a capture with "
        "`uv run flive-mister-values <path>`."
    )
    st.stop()

captures = _captures()
when = market["values_captured_at"].max()
st.caption(
    f"Mister market values, last captured {when:%a %d %b %H:%M UTC} · "
    f"{captures} capture{'s' if captures != 1 else ''} · {market.height} players."
)

# --- Movement ------------------------------------------------------------------
st.subheader("Movement")
if captures >= 2:
    moved = market.filter(pl.col("value_change_m").is_not_null())
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Biggest risers**")
        _table(moved.sort("value_change_m", descending=True).head(TOP),
               [pl.col("value_change_m").alias("Change €M")], {"Change €M": moves})
    with c2:
        st.markdown("**Biggest fallers**")
        _table(moved.sort("value_change_m").head(TOP),
               [pl.col("value_change_m").alias("Change €M")], {"Change €M": moves})
else:
    st.caption(
        "One capture so far — import another to see movement. Until then, "
        "Mister's own trend arrows:"
    )
    up = market.filter(pl.col("value_trend") == 1)
    down = market.filter(pl.col("value_trend") == -1)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Rising ▲** · {up.height} players")
        _table(up.head(TOP), [_arrow()])
    with c2:
        st.markdown(f"**Falling ▼** · {down.height} players")
        _table(down.head(TOP), [_arrow()])

# --- Most valuable ---------------------------------------------------------------
st.subheader("Most valuable")
_table(market.head(TOP), [_arrow(), queries.owner_expr()])

# --- Your players ----------------------------------------------------------------
mine = market.filter(pl.col("owner") == queries.MY_MANAGER)
st.subheader("Your players")
if mine.is_empty():
    st.caption(f"No player in the capture is owned by {queries.MY_MANAGER}.")
else:
    st.caption(
        f"{mine.height} players · squad value €{mine['price'].sum():.1f}M · "
        f"clauses total €{mine['clause_m'].fill_null(0).sum():.1f}M."
    )
    extra = [_arrow(), pl.col("clause_m").alias("Clause")]
    if captures >= 2:
        extra.append(pl.col("value_change_m").alias("Change €M"))
    _table(mine, extra, {"Clause": money, "Change €M": moves})
