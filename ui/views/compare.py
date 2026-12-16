"""Two to four players side by side: what they'd score you, cost you, and why."""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

from flive import queries

from ui.common import (
    eur,
    COMPARE_PALETTE,
    MAX_COMPARE,
    METRIC_KEY,
    _compare,
    _gameweeks,
    _league_projections,
    _players,
    _slots,
    _theme,
    ink as _ink,
)
from ui.profiles import MISTER_KEY, _mister_players

# The style chart, grouped by what each number says about a player, with the
# plain-English name a reader sees. Every PROFILE_STATS entry appears once.
STAT_GROUPS: list[tuple[str, list[str]]] = [
    ("Scoring", ["xG", "Threat"]),
    ("Creating", ["xA", "Creativity"]),
    ("Influence", ["Influence", "BPS"]),
    ("Defending", ["Defensive contribution"]),
]
PLAIN = {
    "xG": "Expected goals",
    "Threat": "Threat (shots, box danger)",
    "xA": "Expected assists",
    "Creativity": "Creativity (chances made)",
    "Influence": "Influence (match impact)",
    "BPS": "Bonus points system",
    "Defensive contribution": "Defensive actions",
}
assert {s for _, g in STAT_GROUPS for s in g} == set(queries.PROFILE_STATS)

# Leader highlight in the tables: a soft green cell, bold text.
_LEAD = {"light": "background-color: rgba(27,175,122,0.22); font-weight: 700",
         "dark": "background-color: rgba(25,158,112,0.38); font-weight: 700"}


def _leader_styles(df, lower_better: set[str], key_col: str, skip: set[str] = frozenset()):
    """pandas Styler highlighting the best value in each row (none in `skip`)."""
    theme = _theme()
    players = [c for c in df.columns if c != key_col]

    def row_style(row):
        vals = {c: row[c] for c in players if row[c] is not None and row[c] == row[c]}
        if len(vals) < 2 or row[key_col] in skip:
            return [""] * len(row)
        pick = min if row[key_col] in lower_better else max
        best = pick(vals.values())
        if all(v == best for v in vals.values()):
            return [""] * len(row)
        return ["" if c == key_col or vals.get(c) != best else _LEAD[theme] for c in row.index]

    return df.style.apply(row_style, axis=1)


pool = _players()
if pool.is_empty():
    st.info(
        "No player data yet. The slow loop writes this on its first tick — "
        "start the ingest daemon with `uv run flive-ingest`."
    )
    st.stop()

c1, c2, c3 = st.columns([5.5, 1.6, 1.9])
with c2:
    n_gws = st.number_input("Next gameweeks", 1, 6, 3, key="cmp_ngw",
                            help="How many upcoming gameweeks the expected points cover.")
with c3:
    cmp_basis = st.radio("Style stats", ["Totals", "Per 90"], horizontal=True, key="cmp_basis",
                         help="Whether the style chart and the full table use season "
                              "totals or rates per 90 minutes.")

# The same pool the Players tab ranks against, so a player reads the same
# percentile on both.
pool_min = queries.peer_pool_minutes(pool)
cmp_per90 = cmp_basis == "Per 90"
board = _compare(pool_min, cmp_per90, METRIC_KEY)
options = {
    f"{r['web_name']} · {r['team_name']} ({r['position']})": r["fpl_id"]
    for r in board.iter_rows(named=True)
}
with c1:
    picked = st.multiselect(
        "Players", list(options), max_selections=MAX_COMPARE,
        placeholder="Pick two to four players…",
    )

if len(picked) < 2:
    st.info("Pick at least two players to compare.")
    st.stop()

ids = [options[label] for label in picked]
slots = _slots(ids)
rows = {label: board.filter(pl.col("fpl_id") == options[label]).row(0, named=True)
        for label in picked}
# Short names; the club separates two players who share a web_name.
bare = [label.split(" · ")[0] for label in picked]
short = {label: (f"{name} · {rows[label]['team_name']}" if bare.count(name) > 1 else name)
         for label, name in zip(picked, bare)}
order = [short[label] for label in picked]
theme = _theme()
ink = _ink()
colors = [COMPARE_PALETTE[theme][slots[options[label]]] for label in picked]

# --- league numbers: expected points, Mister form, cost ---------------------
deadline = queries.next_deadline_gw()
gws = [g for g in _gameweeks() if deadline is None or g >= deadline][: int(n_gws)]
proj = _league_projections(tuple(gws)) if gws else pl.DataFrame()
proj = proj.filter(pl.col("fpl_id").is_in(ids)) if not proj.is_empty() else proj
mboard = _mister_players(MISTER_KEY).filter(pl.col("fpl_id").is_in(ids))


def _league(fid: int) -> dict:
    p = proj.filter(pl.col("fpl_id") == fid).sort("gw") if not proj.is_empty() else proj
    m = mboard.filter(pl.col("fpl_id") == fid)
    m = m.row(0, named=True) if m.height else {}
    owner = (p["owner"][0] if p.height else m.get("owner"))
    clause = (p["clause_m"][0] if p.height else m.get("clause_m"))
    value = (p["price"][0] if p.height else m.get("price"))
    cost = clause if owner and clause is not None else value
    fixtures = ", ".join(f"{o[:3].upper()} ({v})" for o, v in zip(p["opponent"], p["venue"])) if p.height else "—"
    return {
        "xp": float(p["xp"].sum()) if p.height else None,
        "p_start": float(p["p_start"].mean()) if p.height else None,
        "ppg": m.get("ppg"), "rating": m.get("rating"), "matches": m.get("matches"),
        "owner": owner, "cost": cost, "value": value, "fixtures": fixtures,
    }


league = {label: _league(options[label]) for label in picked}
gw_txt = (f"GW{gws[0]}" if len(gws) == 1 else f"GW{gws[0]}–{gws[-1]}") if gws else "upcoming"

# --- cards -------------------------------------------------------------------
cards = st.columns(len(picked))
for col, label, colour in zip(cards, picked, colors):
    r, L = rows[label], league[label]
    owner = L["owner"]
    who = "Yours" if owner == queries.MY_MANAGER else (owner or "Free agent")
    cost_lbl = "clause" if owner else "value"
    with col, st.container(border=True):
        st.markdown(
            f"<div style='border-left:6px solid {colour};padding-left:10px'>"
            f"<div style='font-size:1.25rem;font-weight:700'>{r['web_name']}</div>"
            f"<div style='opacity:.75'>{r['team_name']} · {r['position']}</div></div>",
            unsafe_allow_html=True,
        )
        st.metric(f"Expected points, {gw_txt}", "—" if L["xp"] is None else f"{L['xp']:.1f}")
        st.caption(f"**Owner:** {who} · **Cost:** {eur(L['cost'])} ({cost_lbl})  \n"
                   f"**Next:** {L['fixtures']}")

# --- at a glance ---------------------------------------------------------------
st.subheader("At a glance")
glance_rows = [
    (f"Expected points ({gw_txt})", "xp", "{:.1f}"),
    ("Mister points per match", "ppg", "{:.1f}"),
    ("Average Sofascore rating", "rating", "{:.2f}"),
    ("Chance to start", "p_start", "{:.0%}"),
    ("Matches played", "matches", "{:.0f}"),
    ("Cost to buy (€M)", "cost", "{:.1f}"),
]
glance = {"Metric": [m for m, _, _ in glance_rows]}
for label in picked:
    glance[short[label]] = [league[label][k] for _, k, _ in glance_rows]
gdf = pl.DataFrame(glance, strict=False).to_pandas()
styler = _leader_styles(gdf, {"Cost to buy (€M)"}, "Metric")
for i, (_, _, f) in enumerate(glance_rows):
    styler = styler.format(f, subset=(gdf.index[i], order), na_rep="—")
st.dataframe(styler, hide_index=True, width="stretch")

xps = {short[label]: league[label]["xp"] for label in picked if league[label]["xp"] is not None}
if len(xps) >= 2:
    ranked = sorted(xps.items(), key=lambda kv: -kv[1])
    (top, top_xp), (second, second_xp) = ranked[0], ranked[1]
    st.markdown(
        f"**{top}** is expected to score the most over {gw_txt}: "
        f"**{top_xp:.1f}** points, {top_xp - second_xp:.1f} more than {second}."
    )
st.caption("Green marks the best in each row (cheapest for cost). Expected points "
           "use the league's scoring: Sofascore rating band plus goal bonus.")

# --- playing style -------------------------------------------------------------
st.subheader("Playing style")
plot = pl.DataFrame(
    [
        {
            "group": group, "stat": PLAIN[stat], "player": short[label],
            "pct": rows[label][f"p_{queries.COMPARE_STATS[stat][0]}"],
            "value": rows[label][f"v_{queries.COMPARE_STATS[stat][0]}"],
        }
        for group, stats in STAT_GROUPS for stat in stats for label in picked
    ],
    schema={"group": pl.Utf8, "stat": pl.Utf8, "player": pl.Utf8,
            "pct": pl.Float64, "value": pl.Float64},
).drop_nulls("pct")

thin = [short[label] for label in picked if rows[label]["minutes"] < pool_min]
if plot.is_empty():
    st.caption(f"None of these players has the {pool_min} minutes needed for a "
               "ranking. See the full numbers below.")
else:
    pdf = plot.to_pandas()
    # One chart, not a facet (faceted charts can't stretch to the page width):
    # each group gets an empty header row on the y axis, drawn in bold.
    domain = []
    for group, stats in STAT_GROUPS:
        domain += [group.upper(), *[PLAIN[x] for x in stats]]
    headers = [g.upper() for g, _ in STAT_GROUPS]
    bold = "indexof(" + str(headers).replace("'", '"') + ", datum.value) >= 0 ? 'bold' : 'normal'"
    ax = dict(grid=True, gridOpacity=0.15, gridColor=ink, values=[0, 25, 50, 75, 100],
              domain=False, ticks=False, labelColor=ink, titleColor=ink,
              labelFontSize=11, titleFontSize=12)
    y = alt.Y("stat:N", scale=alt.Scale(domain=domain), title=None,
              axis=alt.Axis(domain=False, ticks=False, labelColor=ink, labelFontSize=12,
                            labelPadding=10, labelLimit=240,
                            labelFontWeight=alt.ExprRef(bold)))
    x = alt.X("pct:Q", scale=alt.Scale(domain=[0, 100]),
              title="Percentile vs players in the same position (50 = average)",
              axis=alt.Axis(**ax))
    line = (alt.Chart(pdf).mark_rule(strokeWidth=2, opacity=0.25, color=ink)
            .encode(y=y, x=alt.X("min(pct):Q", scale=alt.Scale(domain=[0, 100])),
                    x2=alt.X2("max(pct):Q")))
    mid = alt.Chart(pdf).mark_rule(strokeDash=[4, 4], opacity=0.4, color=ink).encode(
        x=alt.datum(50))
    dots = alt.Chart(pdf).mark_circle(size=220, opacity=0.95).encode(
        y=y, x=x,
        color=alt.Color("player:N", title=None, sort=order,
                        scale=alt.Scale(domain=order, range=colors),
                        legend=alt.Legend(orient="top", labelColor=ink, labelFontSize=12,
                                          symbolSize=180)),
        tooltip=[alt.Tooltip("player:N", title="Player"),
                 alt.Tooltip("stat:N", title="Metric"),
                 alt.Tooltip("value:Q", title="Per 90" if cmp_per90 else "Season total",
                             format=".2f"),
                 alt.Tooltip("pct:Q", title="Percentile", format=".0f")],
    )
    chart = (
        alt.layer(mid, line, dots)
        .properties(height=alt.Step(30))
        .configure_view(strokeOpacity=0)
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Each dot is a player; further right is better than more players in his "
        f"position ({pool_min}+ minutes"
        + (", per 90" if cmp_per90 else "")
        + "). The dashed line is the positional average. Hover a dot for the raw number."
        + (f" Not enough minutes to rank: {', '.join(thin)}." if thin else "")
    )

# --- all the numbers -----------------------------------------------------------
with st.expander("All the numbers (FPL season stats)"):
    table = {"Metric": [], **{short[label]: [] for label in picked}}
    for stat, (column, scalable) in queries.COMPARE_STATS.items():
        table["Metric"].append(stat + (" /90" if cmp_per90 and scalable else ""))
        for label in picked:
            table[short[label]].append(rows[label][f"v_{column}"])
    tdf = pl.DataFrame(table, strict=False).with_columns(pl.col(pl.Float64).round(2)).to_pandas()
    st.dataframe(
        _leader_styles(tdf, set(), "Metric", skip={"Owned %"}).format(precision=2, na_rep="—"),
        hide_index=True, width="stretch",
    )
    st.caption("Green marks the highest value in each row (not for ownership).")
