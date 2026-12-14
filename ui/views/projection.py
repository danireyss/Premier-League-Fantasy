"""Expected points under BeManager scoring."""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

from flive import league, queries, squad

from ui.drilldown import selected_player, show_player
from ui.common import (
    LEAGUE_RANKS,
    LEAGUE_RANK_COL,
    LEAGUE_STACK,
    LEAGUE_STACK_ORDER,
    _calibration,
    _excluded_note,
    _gameweeks,
    _league_projections,
    _name_match,
    _observed_ratings,
    _players,
    _theme,
    ink as _ink,
    surface as _surface,
)

_ACC_NAMES = {"model": "This model", "own_mean_k4": "His own average",
              "league_mean": "League average"}


@st.cache_data(ttl=3600, show_spinner="Scoring the model…")
def _accuracy() -> pl.DataFrame:
    """Walk-forward accuracy of the model and both reference models, on the
    rows all three predicted. Cached for an hour: it runs the backtest."""
    from flive import backtest

    try:
        out = backtest.compare()
    except Exception:  # no truth yet, or a store mid-write
        return pl.DataFrame()
    rows = [
        {"Model": _ACC_NAMES.get(name, name), "Rows": s["overall"].get("n", 0),
         "MAE": s["overall"].get("mae"), "Log-lik": s["overall"].get("ll")}
        for name, s in out.items()
    ]
    df = pl.DataFrame(rows)
    return df if df["Rows"].max() else pl.DataFrame()


gw_options = _gameweeks()
if not gw_options:
    st.info(
        "No fixture list yet. The slow loop writes it on its first tick — "
        "start the ingest daemon with `uv run flive-ingest`."
    )
else:
    st.caption(
        "Expected points under BeManager scoring: the Sofascore match rating "
        "converted through the league's band table, with the goal bonus on top."
    )

    obs = _observed_ratings()
    rated = int(obs["obs_n"].sum()) if not obs.is_empty() else 0
    if rated == 0:
        st.info(
            "No league ratings recorded yet, so every player sits at his "
            "position's default level. Import a Mister export or record "
            "returns below to fit the model.",
        )
    else:
        st.success(
            f"Fitted on {rated:,} recorded Sofascore ratings across "
            f"{obs.height:,} players.",
            icon="✅",
        )

    with st.expander("How to read this"):
        st.markdown(
            "Each rating is a mix of two outcomes: the player starts, or comes "
            "on. It is built from his position's usual level for each, the "
            "fixture, and his own record. The points come from averaging over "
            "the likely ratings, because bands are only 0.2 wide."
        )
        st.markdown(
            "**Player weight** is how far his own record moves him from his "
            "position's level. Single ratings are noisy, so it builds slowly. "
            "A midfielder needs dozens of matches to pass 50%."
        )
        acc = _accuracy()
        if acc.is_empty():
            st.caption("Model accuracy appears once two gameweeks of ratings are recorded.")
        else:
            st.markdown("**Model accuracy**")
            st.dataframe(
                acc, hide_index=True, width="stretch",
                column_config={
                    "MAE": st.column_config.NumberColumn(
                        "MAE", format="%.3f",
                        help="Mean absolute error of the rating, lower is better."),
                    "Log-lik": st.column_config.NumberColumn(
                        "Log-lik", format="%.3f",
                        help="How likely the model found the actual rating; "
                             "higher is better, and it penalises a "
                             "spread that is too narrow or too wide."),
                },
            )
            st.caption(
                f"Each gameweek predicted from earlier ones only, over "
                f"{int(acc['Rows'][0]):,} player-matches."
            )

    g1, g2, g3 = st.columns([2.2, 2, 2.4])
    with g1:
        gws = st.multiselect(
            "Gameweeks", gw_options, default=gw_options[:1],
            help=(
                "Pick several to project a run. Totals sum every fixture a "
                "club has in the range, so a double gameweek counts twice "
                "and a blank counts as nothing."
            ),
        )
    with g2:
        pos_pick = st.multiselect(
            "Position", ["GKP", "DEF", "MID", "FWD"],
            default=["GKP", "DEF", "MID", "FWD"],
        )
    with g3:
        team_pick = st.multiselect(
            "Team",
            sorted(_players()["team_name"].drop_nulls().unique().to_list()),
            key="proj_teams", help="Empty means every club.",
        )

    g4, g5, g6 = st.columns([2.2, 2, 2.4])
    with g4:
        max_price = st.number_input(
            "Max cost €M", min_value=0.0, value=None, step=5.0,
            placeholder="No limit",
            help="His release clause if anyone owns him (you included), his "
                 "market value if he is a free agent. Leave it empty for no "
                 "limit; any cap drops players Mister does not list.",
        )
    with g5:
        min_mins = st.number_input(
            "Min minutes played", 0, 3000, 90, step=90,
            help="Season minutes so far. Every rate divides by these, so a "
                 "low bar lets in players whose numbers rest on a cameo.",
        )
    with g6:
        name_search = st.text_input(
            "Search player", placeholder="surname…", key="proj_search"
        )

    rank_by = st.radio(
        "Rank by", LEAGUE_RANKS, horizontal=True, key="proj_rank",
        help=(
            "Ceiling is the chance of a 10+ return, floor the chance of a "
            "negative one. The band table pays down to −4, so a floor is a "
            "real cost and not just missed upside."
        ),
    )

    if not gws:
        st.info("Pick at least one gameweek.")
    else:
        proj = _league_projections(tuple(sorted(gws)))
        if proj.is_empty():
            st.warning(
                "Nothing to project yet. Club attack and defence ratings "
                "come from matches already played, so there is nothing to "
                "build on until the season's first gameweek has finished."
            )
        else:
            # Cost: any owned player (yours included) is priced at his release
            # clause; only a free agent at his market value.
            proj = proj.with_columns(
                pl.when(pl.col("owner").is_not_null() & pl.col("clause_m").is_not_null())
                .then(pl.col("clause_m"))
                .otherwise(pl.col("price"))
                .alias("buy_cost")
            )
            named = proj.filter(_name_match(name_search)) if name_search else proj
            view = named.filter(
                (pl.col("minutes") >= min_mins)
                & (
                    pl.lit(True) if max_price is None
                    else (pl.col("buy_cost") <= max_price).fill_null(False)
                )
                & (pl.col("xmins") > 0)
            )
            if pos_pick:
                view = view.filter(pl.col("position").is_in(pos_pick))
            if team_pick:
                view = view.filter(pl.col("team_name").is_in(team_pick))

            if view.is_empty():
                if name_search and not named.is_empty():
                    st.warning(
                        _excluded_note(named, min_mins,
                                       float("inf") if max_price is None else max_price,
                                       pos_pick, team_pick,
                                       cap=float("inf"), cost_col="buy_cost",
                                       cost_word="costs ")
                    )
                elif name_search:
                    st.warning(f"No player's name contains “{name_search.strip()}”.")
                else:
                    st.warning("No players match those filters.")
            else:
                part_cols = list(league.POINT_COMPONENTS)
                totals = (
                    view.group_by("fpl_id")
                    .agg(
                        pl.col("web_name").first(),
                        pl.col("team_name").first(),
                        pl.col("position").first(),
                        pl.col("price").first(),
                        pl.col("buy_cost").first(),
                        pl.col("owner").first(),
                        pl.col("minutes").first(),
                        pl.col("xmins").mean().alias("xmins"),
                        pl.col("selected_by_pct").first(),
                        pl.len().alias("fixtures"),
                        # A rating is per match, so it averages across a
                        # run; the points it produces sum.
                        pl.col("rating_mu").mean().alias("rating_mu"),
                        pl.col("obs_n").first(),
                        pl.col("obs_weight").first(),
                        # Chance of at least one such return in the range,
                        # which is neither the sum nor the mean.
                        (1.0 - (1.0 - pl.col("p_excellent")).product()).alias("p_excellent"),
                        (1.0 - (1.0 - pl.col("p_negative")).product()).alias("p_negative"),
                        pl.concat_str(
                            [pl.col("opponent"), pl.col("venue")], separator=" ("
                        ).add(")").str.join(", ").alias("opponents"),
                        *[pl.col(c).sum() for c in part_cols],
                        pl.col("xp").sum().alias("xp"),
                    )
                    .with_columns(
                        (pl.col("xp") / pl.col("price")).alias("xp_per_m"),
                        # What the armband adds: the multiplier depends on
                        # his Mister value (squad.captain_multiplier).
                        ((squad.captain_multiplier_expr("price") - 1.0) * pl.col("xp"))
                        .alias("captain_plus"),
                    )
                    .sort(LEAGUE_RANK_COL[rank_by],
                          descending=rank_by != "Floor", nulls_last=True)
                )

                top_n = min(15, totals.height)
                top = totals.head(top_n)
                theme = _theme()
                ink, ring = _ink(), _surface()

                stacked = (
                    top.select("web_name", *part_cols)
                    .unpivot(index="web_name", variable_name="part", value_name="pts")
                    .with_columns(
                        pl.col("part")
                        .replace_strict(league.POINT_COMPONENTS, return_dtype=pl.Utf8)
                        .alias("segment")
                    )
                    .filter(pl.col("pts").abs() > 0.005)
                    .with_columns(
                        pl.col("segment").replace_strict(
                            {n: i for i, n in enumerate(LEAGUE_STACK_ORDER)},
                            return_dtype=pl.Int32,
                        ).alias("rank")
                    )
                )
                order = top["web_name"].to_list()
                colors = [LEAGUE_STACK[theme][s] for s in LEAGUE_STACK_ORDER]
                ax = dict(
                    grid=True, gridOpacity=0.18, gridColor=ink, tickCount=6,
                    domain=False, ticks=False, labelColor=ink, titleColor=ink,
                    labelFontSize=11, titleFontSize=12, titlePadding=8,
                )
                bars = (
                    alt.Chart(stacked.to_pandas())
                    .mark_bar(cornerRadiusEnd=4, height=16, stroke=ring, strokeWidth=1)
                    .encode(
                        y=alt.Y(
                            "web_name:N", sort=order, title=None,
                            axis=alt.Axis(
                                domain=False, ticks=False, labelColor=ink,
                                labelFontSize=11, labelPadding=8, labelLimit=160,
                                # Vega thins dense tick labels by default,
                                # which drops every other player's name.
                                labelOverlap=False,
                            ),
                        ),
                        x=alt.X("pts:Q", title="Expected points", axis=alt.Axis(**ax)),
                        color=alt.Color(
                            "segment:N", sort=LEAGUE_STACK_ORDER,
                            scale=alt.Scale(domain=LEAGUE_STACK_ORDER, range=colors),
                            legend=alt.Legend(
                                title=None, orient="top", direction="horizontal",
                                labelColor=ink, labelFontSize=11, symbolType="square",
                            ),
                        ),
                        order=alt.Order("rank:Q", sort="ascending"),
                        tooltip=[
                            alt.Tooltip("web_name:N", title="Player"),
                            alt.Tooltip("segment:N", title="Component"),
                            alt.Tooltip("pts:Q", title="Points", format=".2f"),
                        ],
                    )
                    .properties(height=max(200, 26 * top_n))
                )
                st.altair_chart(bars, width="stretch")
                st.caption(
                    f"Top {top_n} by {rank_by.lower()}, split into what the rating "
                    "pays and the bonuses. A quiet 6.5 is worth 2 points."
                )

                st.caption("Select a row to open the player's rating breakdown.")
                event = st.dataframe(
                    totals.select(
                        pl.col("web_name").alias("Player"),
                        pl.col("team_name").alias("Club"),
                        pl.col("position").alias("Pos"),
                        pl.col("price").alias("€M"),
                        pl.col("buy_cost").alias("Cost"),
                        queries.owner_expr(),
                        pl.col("opponents").alias("Fixtures"),
                        pl.col("xmins").round(0).alias("xMins"),
                        pl.col("rating_mu").round(2).alias("Rating"),
                        (pl.col("obs_weight").fill_null(0.0) * 100).alias("Player weight"),
                        pl.col("obs_n").alias("Rated"),
                        (pl.col("p_excellent") * 100).alias("P(10+)"),
                        (pl.col("p_negative") * 100).alias("P(neg)"),
                        pl.col("pts_rating").round(2).alias("Rating pts"),
                        pl.col("pts_goal_bonus").round(2).alias("Goal bonus"),
                        pl.col("xp").round(2).alias("xP"),
                        pl.col("xp_per_m").round(2).alias("xP per €M"),
                        pl.col("captain_plus").round(2).alias("Captain +"),
                    ),
                    hide_index=True, width="stretch",
                    on_select="rerun", selection_mode="single-row", key="proj_table",
                    column_config={
                        "€M": st.column_config.NumberColumn(
                            "€M", format="€%.1fM",
                            help="Mister market value. Blank: Mister does not "
                                 "list him (Owner —).",
                        ),
                        "Cost": st.column_config.NumberColumn(
                            "Cost", format="€%.1fM",
                            help="Release clause if anyone owns him (you "
                                 "included); market value if he is a free agent.",
                        ),
                        "Owner": st.column_config.TextColumn(
                            "Owner", help="League manager who owns him; Free "
                                          "if unowned, — if not on Mister.",
                        ),
                        "Captain +": st.column_config.NumberColumn(
                            "Captain +", format="%.2f",
                            help="Extra points if captained, (multiplier − 1) × xP "
                                 "over the selected gameweeks. Multiplier by Mister "
                                 "value: under €5M ×3, €5M–€10M ×2, €10M+ ×1.5 "
                                 "(no value: ×1.5).",
                        ),
                        "xP per €M": st.column_config.NumberColumn(
                            "xP per €M", format="%.2f",
                            help="Expected points per million of Mister value.",
                        ),
                        "Player weight": st.column_config.ProgressColumn(
                            "Player weight", format="%.0f%%", min_value=0.0,
                            max_value=100.0,
                            help="How much of the rating comes from his own "
                                 "record. The rest is his position's level.",
                        ),
                        "Rated": st.column_config.NumberColumn(
                            "Rated", help="Ratings recorded for this player.",
                        ),
                        "P(10+)": st.column_config.ProgressColumn(
                            "P(10+)", format="%.0f%%", min_value=0.0, max_value=100.0,
                            help="Chance of an excellent return in the range.",
                        ),
                        "P(neg)": st.column_config.ProgressColumn(
                            "P(neg)", format="%.0f%%", min_value=0.0, max_value=100.0,
                            help="Chance of a negative return. The table pays "
                                 "down to −4, so this is a real cost.",
                        ),
                    },
                )
                # `totals` is the frame the table was selected from, row for
                # row, so a selected position maps straight back to a player.
                if (pid := selected_player(event, totals, key="proj_drill")) is not None:
                    show_player(pid, sorted(gws))

    def _apply_import(frame) -> None:
        """Run an import, clear what it invalidates, and keep the summary for
        the rerun that shows it."""
        try:
            summary = league.import_returns(frame, board=_players())
        except ValueError as err:
            st.error(str(err))
            return
        st.session_state["rec_summary"] = summary
        if summary["imported"]:
            _observed_ratings.clear()
            _league_projections.clear()
            _calibration.clear()
            _accuracy.clear()
            st.rerun()

    def _show_summary(summary: dict) -> None:
        st.success(
            f"Imported {summary['imported']} · {summary['exact']} exact · "
            f"{summary['converted']} from points · "
            f"{len(summary['inconsistent'])} inconsistent · "
            f"{len(summary['unmatched'])} unmatched · "
            f"{len(summary['missing_stats'])} without stats"
        )
        problems = {
            "Points that fit no band": summary["inconsistent"],
            "Rating and points disagree": summary["disagree"],
            "No goals/assists on file (stored without a rating)": summary["missing_stats"],
            "Fractional points (stored without points)": summary.get("fractional_points", []),
        }
        if summary["unmatched"] or any(problems.values()):
            with st.expander("Rows to check"):
                if summary["unmatched"]:
                    st.write("**No player matched:** " + ", ".join(summary["unmatched"]))
                for label, rows in problems.items():
                    if rows:
                        st.write(f"**{label}**")
                        st.dataframe(pl.DataFrame(rows), hide_index=True, width="stretch")

    with st.expander("Record what players actually returned", expanded=rated == 0):
        # The one thing the FPL feed cannot supply, and the only route from an
        # ordering to a number.
        st.caption(
            "Ratings update a projection straight away; points-only rows are "
            "converted to a rating band. Import columns: gw, player, rating, points."
        )
        up_col, paste_col = st.columns(2)
        upload = up_col.file_uploader("CSV file", type=["csv", "tsv", "txt"], key="rec_upload")
        pasted = paste_col.text_area("Or paste CSV / TSV", height=120, key="rec_paste")
        if st.button("Import", key="rec_import"):
            text = upload.getvalue().decode("utf-8-sig") if upload is not None else pasted
            try:
                table = league.parse_table(text or "")
            except Exception as err:  # malformed CSV
                st.error(f"Couldn't read that table: {err}")
                table = pl.DataFrame()
            if table.is_empty():
                st.info("Nothing to import — upload a file or paste a table.")
            else:
                _apply_import(table)
        if (summary := st.session_state.get("rec_summary")) is not None:
            _show_summary(summary)

        last_done = max(1, min(gw_options) - 1)
        rec_gw = st.number_input("Gameweek", 1, 38, last_done, step=1, key="rec_gw")
        blank = pl.DataFrame(
            {"player": ["", "", ""], "rating": [None] * 3, "points": [None] * 3},
            schema={"player": pl.Utf8, "rating": pl.Float64, "points": pl.Int32},
        )
        edited = st.data_editor(
            blank, num_rows="dynamic", hide_index=True, width="stretch",
            key="rec_editor",
            column_config={
                "player": st.column_config.TextColumn(
                    "Player", help="Surname as it appears on the Players tab."
                ),
                "rating": st.column_config.NumberColumn(
                    "Sofascore", min_value=3.0, max_value=10.0, step=0.1,
                    format="%.1f", help="The scale runs 3.0 to 10.0.",
                ),
                "points": st.column_config.NumberColumn(
                    "Points", min_value=-4, max_value=40
                ),
            },
        )
        if st.button("Save returns", key="rec_save"):
            frame = edited if isinstance(edited, pl.DataFrame) else pl.from_pandas(edited)
            frame = frame.with_columns(pl.lit(int(rec_gw)).alias("gw"))
            st.session_state.pop("rec_summary", None)
            _apply_import(frame)  # reruns if anything was saved
            if (summary := st.session_state.get("rec_summary")) and summary["unmatched"]:
                _show_summary(summary)
            else:
                st.info("Nothing saved — fill in a player and a rating or points.")

        recorded = _calibration()
        if not recorded.is_empty():
            st.dataframe(recorded, hide_index=True, width="stretch")
