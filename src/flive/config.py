"""Configuration. Everything tunable lives here."""

from __future__ import annotations

import os
from pathlib import Path


def _load_dotenv(path: Path = Path(__file__).resolve().parents[2] / ".env") -> None:
    """Read KEY=VALUE lines from the repo's gitignored .env into os.environ.

    Only for keys not already set, so a real environment variable (Docker,
    the shell) always wins. No dependency: the format is one assignment per
    line, `#` comments, optional quotes.
    """
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv()

# --- Storage -----------------------------------------------------------------
DATA_DIR = Path(os.getenv("FLIVE_DATA_DIR", "./data")).resolve()

# --- You -----------------------------------------------------------------------
# Your manager name on Mister, from FLIVE_MANAGER (set it in .env, which is
# gitignored, so it never lands in the repo). A player whose Mister `owner` is
# this name is in your squad. Empty means no squad is recognised as yours.
MY_MANAGER = os.getenv("FLIVE_MANAGER", "")

# --- FPL ---------------------------------------------------------------------
# The only provider. Undocumented and unsupported, but free, keyed to a single
# player id, and — since Opta data landed in it — carrying xG, xA and the
# defensive numbers that used to require a paid feed.
FPL_BASE = "https://fantasy.premierleague.com/api"
# FPL rejects the default httpx/requests user agent intermittently. Set a real one.
FPL_HEADERS = {
    "User-Agent": os.getenv(
        "FLIVE_USER_AGENT",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    ),
    "Accept": "application/json",
}

# --- Loop cadences (seconds) -------------------------------------------------
LIVE_INTERVAL = 60  # gameweek points, xG and match state while matches are on
SLOW_INTERVAL = 6 * 3600  # prices, ownership, injuries
IDLE_INTERVAL = 300  # how often to re-check for kickoffs when nothing is live

# Buffer ticks in memory and flush periodically. Writing a parquet file every
# tick produces thousands of tiny files a day and makes scans crawl.
FLUSH_EVERY = 60  # seconds

# --- Live stat fields --------------------------------------------------------
# FPL returns the numeric-looking ones as strings; parse.py coerces them.
FLOAT_STATS = {
    "expected_goals": "xg",
    "expected_assists": "xa",
    "expected_goal_involvements": "xgi",
    "expected_goals_conceded": "xgc",
    "influence": "influence",
    "creativity": "creativity",
    "threat": "threat",
    "ict_index": "ict_index",
}

INT_STATS = {
    "minutes": "minutes",
    "total_points": "total_points",
    "bonus": "bonus",
    "bps": "bps",
    "goals_scored": "goals_scored",
    "assists": "assists",
    "clean_sheets": "clean_sheets",
    "goals_conceded": "goals_conceded",
    "own_goals": "own_goals",
    "saves": "saves",
    "yellow_cards": "yellow_cards",
    "red_cards": "red_cards",
    "tackles": "tackles",
    "recoveries": "recoveries",
    "clearances_blocks_interceptions": "cbi",
    "defensive_contribution": "defensive_contribution",
    "starts": "starts",
}


# --- Projection model --------------------------------------------------------
# FPL's 2025/26 scoring. Points per goal and per clean sheet depend on position;
# everything else is flat.
GOAL_POINTS = {"GKP": 6, "DEF": 6, "MID": 5, "FWD": 4}
CLEAN_SHEET_POINTS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}
ASSIST_POINTS = 3
SAVES_PER_POINT = 3  # a goalkeeper scores 1 point per 3 saves
CONCEDED_PER_MINUS = 2  # GKP and DEF lose 1 point per 2 goals conceded
DEFCON_POINTS = 2
# Defensive contributions needed in a match to earn those 2 points. Defenders
# count clearances, blocks, interceptions and tackles; everyone else also
# counts ball recoveries, and needs two more of them.
DEFCON_THRESHOLD = {"DEF": 10, "MID": 12, "FWD": 12}

# Home advantage, applied to the attacking side's expected goals. The Premier
# League's long-run home scoring edge is roughly ten percent either way. FPL's
# own difficulty rating is already venue-aware, so this is deliberately the
# only place venue is modelled — applying both would count it twice.
HOME_ATTACK = 1.10
AWAY_ATTACK = 0.90

# Club attack and defence ratings are league-relative and derived from a handful
# of matches early on, where one thrashing swings a rating wildly. Shrink each
# toward the league average as though the club had also played PRIOR_MATCHES
# average games. At 3 played and 5 prior, a rating keeps 3/8 of its observed
# distance from average — heavy, and correct, at that sample size.
PRIOR_MATCHES = 5.0

# Club ratings from per-match team totals (player_matches), not from players'
# season totals. Each match's attack is (1 - w) x the club's xG + w x its goals,
# its defence the same for the opponent; matches are weighted 0.5 ** (age /
# CLUB_HALF_LIFE) by how many club matches ago they were, and the weight sum is
# what PRIOR_MATCHES shrinks. Per-match totals also file a mid-season mover's
# old chances under his old club, which season totals by current club did not.
# Walk-forward on GW4-14 fixtures (220 club-matches, ratings from earlier GWs):
#   old (season totals, prior 5)  MAE xG 0.602  goal LL -1.4825  corr xGD 0.403  corr GD 0.319
#   matches, half 12, goals 0.35  MAE xG 0.591  goal LL -1.4777  corr xGD 0.425  corr GD 0.341
#   (FPL's own FDR: corr xGD 0.347, corr GD 0.309)
# Neighbouring settings (half 8/12/none, goals 0.25-0.5, prior 5/8) all land
# within 0.003 LL of this, so it is not a lucky point. Falls back to season
# totals when no settled match history exists. Set False to restore the old.
# Rating model, flive-backtest GW2-15 (3,687 rows), before -> after (2026-12-14):
#   overall LL -3.274 -> -3.273, MAE 0.475 -> 0.475; DEF LL -3.261 -> -3.260,
#   MID -3.215 -> -3.213, FWD -3.286 -> -3.286, GKP unchanged. Neutral to
#   slightly better there; the gain is in the fixture ticker's scorelines.
CLUB_RATINGS_FROM_MATCHES = True
CLUB_HALF_LIFE = 12.0
CLUB_GOALS_WEIGHT = 0.35

# Minutes model. A named starter almost always reaches the 60 minutes that pay
# the second appearance point, but not quite always — substitutions, injuries
# and red cards take a share. And a player averaging a full BENCH_CERTAIN
# minutes per match is treated as certain to get on the pitch at all.
START_REACHES_60 = 0.88
BENCH_CERTAIN = 20.0

# Team news (`team_news.py`): a researched or hand-entered P(starts | fit)
# sets a player's minutes when available to start x START + (1 - start) x
# BENCH. [PRIOR] a starter averages ~84', a fit player left on the bench ~20'
# (comes on or not). Applied to app projections only: the backtest turns it
# off (TEAM_NEWS = False), since past gameweeks have no recorded news.
TEAM_NEWS = True
TEAM_NEWS_START_MINUTES = 84.0
TEAM_NEWS_BENCH_MINUTES = 20.0

# Recency in the minutes model. Season averages lag a role change badly: a
# defender who sat out nine matches then played 90' twice still averages 16
# minutes a club match. So minutes and starts are averaged over the club's
# earlier matches with weight 0.5 ** (k / MINUTES_HALF_LIFE), k = 0 for the
# most recent, a missed match counting as 0. MINUTES_RECENCY_WEIGHT blends that
# with the plain season average (1.0 = recency only); a player with no match
# history keeps the season figures. Read from `config` at call time, so
# `backtest.overrides` can patch them.
# [DATA] Walk-forward GW3-12, every player whose club played and who had
# appeared before (3,827 rows, a no-show scored 0 minutes / 0 points):
#   half-life   minutes MAE  P(play) Brier  P(60) Brier  xP MAE (all rows)
#   season          20.9        0.209          0.163         2.52
#   1               17.5        0.178          0.147         2.39
#   2               18.8        0.190          0.149         2.44
#   3               19.4        0.196          0.152         2.47
# The rating backtest (`flive-backtest`) only scores players who did play, so
# it cannot see most of that: on the rows both versions predict it is level
# (H=2 LL -3.2808 vs -3.2809, MAE 0.4793 vs 0.4794), and the headline moves
# only with the row set (H=2: LL -3.279 vs -3.278 on 2,702 rows vs 2,705;
# H=1: -3.283 on 2,665, the dropped rows being easy cameos). H=2 is the
# compromise; H=1 is better for minutes and xP if the headline can give.
# Blending with the season average (weight 0.5-0.8) was worse than either.
MINUTES_HALF_LIFE = 2.0
MINUTES_RECENCY_WEIGHT = 1.0

# P(he gets a rating at all) by P(start). The rating model's start/cameo
# mixture assumes a fit player always gets on, and xP used to weight rating
# points by fitness alone (p_play, ~1.0 for most players). In fact a player
# predicted to start 85% of the time got a rating only 83% of the time, and a
# 50% starter only 72%: unused subs and late drops score 0. Knots are
# (mean p_start, share rated) per p_start bin, made non-decreasing; xP's rating
# points are multiplied by interp(p_start) x p_play. Set to None to switch off.
# [DATA] 2026-12-20, model output GW6-15 (every player with xP > 0.5 whose
# club played, a no-show scored 0):
#   fitted on GW6-10, scored on GW11-15 (1,741 rows)
#                       bias     MAE    rank corr   top-60/GW pred vs actual
#   before (p_play)    +0.53    2.85     0.248          5.76 vs 5.13
#   after (these)      -0.21    2.70     0.268          5.26 vs 5.14
# The knots below are refitted on GW6-15. The rating backtest is unchanged,
# because it scores only players who did play.
RATED_GIVEN_START = (
    (0.026, 0.149, 0.254, 0.35, 0.449, 0.548, 0.651, 0.751, 0.85, 0.925, 0.964),
    (0.717, 0.717, 0.717, 0.717, 0.717, 0.717, 0.724, 0.787, 0.828, 0.901, 0.96),
)

# FPL's availability flags. 'a' is fit; the rest are degrees of doubt, and
# chance_of_playing_next_round overrides these whenever FPL publishes one.
STATUS_AVAILABILITY = {
    "a": 1.0,   # available
    "d": 0.75,  # doubtful
    "i": 0.0,   # injured
    "s": 0.0,   # suspended
    "u": 0.0,   # unavailable
    "n": 0.0,   # not in the squad
}


# --- Captaincy (Mister league) -------------------------------------------------
# [DATA: user-confirmed 2026-11-28] The captain's points are multiplied, and
# the multiplier depends on his Mister market value (`player_board()["price"]`,
# €M): under €5M x3, €5M up to (not including) €10M x2, €10M and up x1.5. As
# (upper bound exclusive, multiplier), checked in order. A captain with no
# Mister value is assumed to get the lowest multiplier and flagged.
CAPTAIN_MULTIPLIER_TIERS: list[tuple[float, float]] = [
    (5.0, 3.0),
    (10.0, 2.0),
    (float("inf"), 1.5),
]
# A captain this close (€M) to a tier boundary, with his value moving toward
# it, may change multiplier before the deadline.
CAPTAIN_NEAR_THRESHOLD_M = 0.25
# [DATA: user-confirmed 2026-11-28] Money: €350k per league point scored, plus
# a bonus every four gameweeks (amount unknown). Informational only — nothing
# models it yet.
MONEY_PER_POINT_M = 0.35

# [DOC: league Economy Plan PDF, data/imports/league/] The season's money.
# Checked against the Mister feed: the Phase 3 per-point rate, the phase bonus
# (18M..9M) and the GW13 admin change (450k/pt) all match it to the euro.
ECONOMY_START_M = 40.0
# (first GW, last GW, € per point, phase-end bonus by final phase rank 1..10).
ECONOMY_PHASES = [
    (1, 4, 0.150, [10, 9, 9, 8, 8, 7, 7, 6, 6, 5]),
    (5, 8, 0.250, [14, 13, 12, 12, 11, 10, 9, 9, 8, 7]),
    (9, 12, 0.350, [18, 17, 16, 15, 14, 13, 12, 11, 10, 9]),
    (13, 16, 0.450, [24, 23, 21, 20, 19, 17, 16, 15, 13, 12]),
    (17, 20, 0.550, [30, 28, 27, 25, 23, 22, 20, 18, 17, 15]),
    (21, 24, 0.650, [36, 34, 32, 30, 28, 26, 24, 22, 20, 18]),
    (25, 28, 0.750, [42, 40, 37, 35, 33, 30, 28, 26, 23, 21]),
    (29, 32, 0.875, [50, 47, 44, 42, 39, 36, 33, 31, 28, 25]),
    (33, 38, 1.000, [60, 57, 53, 50, 47, 43, 40, 37, 33, 30]),
]
# Per-GW flat bonus by that gameweek's rank 1..10 (€M), inverted: 10th earns
# most. [DATA: the user's Mister balance history, 2026-12-01] GW1-12 paid
# exactly 0.3M x rank (11 of 12 "Jornada" rows to the euro), not the plan's
# tables; GW13 on 0.8M + 0.3M x (rank-1) (admin card). Phases 5+ are the
# plan's tables [ASSUMPTION] until observed.
_LINEAR = [.3, .6, .9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0]
ECONOMY_FLAT_BONUS = {
    1: _LINEAR,
    2: _LINEAR,
    3: _LINEAR,
    4: [.8, 1.1, 1.4, 1.7, 2.0, 2.3, 2.6, 2.9, 3.2, 3.5],
    5: [.5, 1, 1.5, 2, 2.5, 2.5, 3, 3.5, 4, 4.5],
    6: [.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5],
    7: [.5, 1, 1.5, 2.5, 3, 3.5, 4, 5, 5.5, 6],
    8: [.5, 1, 2, 2.5, 3.5, 4, 5, 5.5, 6.5, 7],
    9: [1, 2, 2.5, 3.5, 4, 5, 5.5, 6.5, 7, 8],
}
# [DATA: balance history + squads, 2026-12-01] The clause base ("floor") is
# max(price paid, CURRENT market value, €0.667M), and a tick costs floor/5 at
# the moment it is bought. Lowering a clause refunds half a tick (no feed card).
# Every purchase gets an automatic 24h shield.
# [DOC + user, 2026-12-01] Clause: default 1.5x the purchase price P. Up to 5
# "ticks", each +0.5P of clause for P/5, so 4x at most and P in total (price /
# 2.5 per +1x). Mister's clause.default field is the tick count. Ticks drop
# away over time (feed "clauses_drops" cards: Araujo 3x->2.5x, Costinha
# 4x->1.5x), so a held multiplier understates what was paid. One clause buy per
# manager per day, none within 24h of a gameweek starting.
CLAUSE_DEFAULT_MULT = 1.5
CLAUSE_MAX_MULT = 4.0
CLAUSE_TICK_MULT = 0.5

# --- BeManager scoring -------------------------------------------------------
# The league this app is actually played in does not score events the way FPL
# does. It converts the Sofascore match rating through a fixed band table and
# pays a goal bonus on top.
#
# Constants below are marked [DOC] where Sofascore publishes the value, and
# [PRIOR] where it does not and the number here is a guess. Sofascore's rating
# is a machine-learning model that weights every action by context and impact —
# their own example is a progressive pass against a backwards one — so a fixed
# per-action tariff cannot reproduce it even in principle. Everything marked
# [PRIOR] is therefore a cold-start placeholder, and `league.fit` replaces the
# whole structural estimate with a player's own recorded ratings as they
# accumulate. Read a projection built only on priors as an ordering, not a
# number.
#
# Source: https://corporate.sofascore.com/about/rating

# Rating band -> points, from the league's own table. Written as (exclusive
# upper bound, points). Bounds sit 0.05 below each published edge because
# ratings are quoted to one decimal, so a published "7.0 - 7.1" band covers
# [6.95, 7.15) on a continuous scale.
RATING_BANDS: list[tuple[float, int]] = [
    (4.95, -4),   # 0.0 - 4.9
    (5.35, -3),   # 5.0 - 5.3
    (5.75, -2),   # 5.4 - 5.7
    (5.95, -1),   # 5.8 - 5.9
    (6.15, 0),    # 6.0 - 6.1
    (6.35, 1),    # 6.2 - 6.3
    (6.55, 2),    # 6.4 - 6.5
    (6.75, 3),    # 6.6 - 6.7
    (6.95, 4),    # 6.8 - 6.9
    (7.15, 5),    # 7.0 - 7.1
    (7.35, 6),    # 7.2 - 7.3
    (7.55, 7),    # 7.4 - 7.5
    (7.75, 8),    # 7.6 - 7.7
    (7.95, 9),    # 7.8 - 7.9
    (8.55, 10),   # 8.0 - 8.5
    (9.25, 11),   # 8.6 - 9.2
]
TOP_BAND_POINTS = 12  # 9.3 - 10.0

# [DOC] Every player starts here and moves from it. Note what this implies for
# the band table above: an uneventful game is 6.5, which is 2 points, and the
# bottom two bands need a rating at or below 5.3 — an actively bad shift, not a
# quiet one.
RATING_START = 6.5
# [DOC] The scale's own limits. Nothing reaches 0, so the -4 band is far
# narrower in practice than it looks.
RATING_FLOOR = 3.0
RATING_CEILING = 10.0
# [DOC] "10 minutes of play is needed to generate the first ratings." Below
# this a player has no rating at all rather than a poor one.
MIN_RATED_MINUTES = 10

# Points paid per goal on top of the rating conversion. The warning the earlier
# value carried — that four Haaland matches could not separate this from the
# rating lift a goal also produces — turned out to be the whole story: at 4.0,
# alongside RATING_PER_GOAL lifting the rating by 0.80 (worth roughly four more
# points through the band table), the model paid about eight points for a goal.
# Regressing twenty-three recorded league averages on goals per game puts the
# real marginal figure near 1.6, rating lift included. Halving this to 2.0 cut
# attacker error from 2.02 to 1.54 and is the single largest correction the
# recorded returns have forced.
#
# [DATA] Superseded by the league's own returns. 3,410 Mister player-matches
# (GW1–12) each carry the rating, the band points it paid and the total, and
# every one of them fits:
#
#   points = band(rating) + goal bonus x goals + red-card penalty
#
# with the goal bonus set by the position Mister lists the player at *that
# round* (DEF 5, MID 4, FWD 3) and no assist bonus at all — 160 assists, not
# one point paid for any of them. The old flat 2.0 / 1.5 undervalued every
# goal and paid for assists the league never pays for.
GOAL_BONUS_BY_POSITION: dict[str, float] = {
    "GKP": 5.0,   # never observed (no keeper scored); assumed equal to DEF
    "DEF": 5.0,
    "MID": 4.0,
    "FWD": 3.0,
}
# Where a position is unknown. MID's value sits between the other two.
GOAL_BONUS = GOAL_BONUS_BY_POSITION["MID"]
ASSIST_BONUS = 0.0
# [DATA] A red card costs points outright: -6 in 12 cases, -3 in 9, and the
# FPL feed's yellow-card count does not separate the two. The expected cost is
# the observed mean until the rule behind the split is known.
RED_CARD_PENALTY = -4.7

# [PRIOR] Rating movement per expected event. Sofascore names sixteen key
# factors but publishes no weights, and its real ones are context-dependent
# rather than fixed. `league.FACTORS` maps all sixteen to what this feed can
# supply; the summary is that of 109 element fields in bootstrap-static, six
# factors have a direct counter, two have only a proxy, three are bundled
# inside a summed column that cannot be pulled apart, and five have no counter
# of any kind.
#
# The five with nothing — penalties won, penalties conceded, errors leading to
# goals, unsuccessful dribbles and lost challenges — are four negatives and one
# positive, which is why the model is structurally optimistic. Three of the
# bundled three are high-value *specific* actions (a clearance off the line, a
# last-man tackle, a diving save) that arrive here as ordinary clearances,
# tackles and saves, so exactly the context Sofascore weights heaviest is the
# context this feed flattens.
RATING_PER_GOAL = 0.80
RATING_PER_ASSIST = 0.52
RATING_PER_BIG_CHANCE = 0.22    # creativity stands in; FPL has no big-chance count
RATING_PER_DEF_ACTION = 0.019   # tackles + recoveries + clearances/blocks/int.
RATING_PER_SAVE = 0.055
# A penalty save is a named factor of its own and a far bigger moment than a
# routine stop, so it is weighted separately rather than as one more save.
RATING_PER_PEN_SAVE = 0.85
RATING_CLEAN_SHEET = 0.22
# [PRIOR] What a keeper is worth for simply completing a competent match,
# above the 6.5 everyone starts from. Sofascore rates keepers on a visibly
# higher and narrower scale than outfielders: across six recorded returns the
# implied ratings run 7.26 to 7.68, a band 0.42 wide, where the recorded
# defenders span 6.34 to 7.73. A keeper who is not beaten badly does not drift
# below 7, and the component terms alone cannot produce that floor — they left
# every keeper near RATING_START and the whole position projecting at 1 to 3
# points against a real 6 to 8.
RATING_KEEPER_BASE = 0.72
RATING_PER_CONCEDED = -0.105
# Not one of Sofascore's sixteen named factors, but a booking plainly bears on
# a performance and their list is of "key" factors rather than of everything.
# Kept, and flagged here because it is the one term with no documentary basis.
RATING_PER_YELLOW = -0.26
RATING_PER_RED = -1.25
RATING_PER_OWN_GOAL = -0.90
RATING_PER_PEN_MISS = -0.70
# Big chances missed are an explicit negative and xG minus goals is the only
# handle the feed offers. The original -0.33 was sized from Sofascore docking
# roughly a third of a point for one, a big chance running about 0.35 xG, and
# perhaps 40% of a striker's shortfall being flagged — which assumed only the
# flagged chances cost anything. Against the recorded returns that is far too
# gentle: the two worst-projected players in the sample, Mbeumo and Barry, are
# also its two largest xG underperformers, and error correlates with xG minus
# goals at -0.64 among attackers. Error is flat across -1.0 to -3.0 and turns
# over at -2.0; this sits mid-range rather than at the fitted optimum, because
# twenty-three season averages cannot justify the precision.
RATING_PER_XG_MISS = -1.5

# [PRIOR] Rating movement per point of Influence per 90 above the positional
# median. Influence is Opta's own match-impact index, and it is the one field
# in this feed built from the same event stream Sofascore rates from rather
# than from the flattened aggregates everything else here reconstructs. It is
# measured against a positional baseline because its scale differs by position
# — a keeper's saves and a defender's clearances both feed it, at different
# rates — so what carries signal is the distance from a typical player in the
# same role, not the raw figure.
#
# It necessarily double-counts: a goal lifts Influence and is already paid by
# RATING_PER_GOAL. The weight below is therefore deliberately smaller than the
# gap it was fitted to close, and it is the first constant that recorded
# ratings should be allowed to overrule.
# The weight is per position because the double-counting is not uniform. For a
# forward, Influence is largely a restatement of the goals and assists
# RATING_PER_GOAL already pays, so a large weight counts the same events twice.
# For a defender or a keeper the component terms are close to blind — this feed
# carries no duels, no pass data, and flattens a clearance off the line into an
# ordinary clearance — so Influence is carrying information nothing else here
# supplies. Fitted against the thirteen returns recorded from the league table:
# def/gk error falls from 3.70 to 1.71 as the weight rises, while mid/fwd error
# rises from 2.46 to 3.99, and these values sit either side of that crossover.
# Most a player's Influence may move his rating in either direction. The term
# is linear in a distance from the median, and the tail of that distribution
# runs far enough that an unclipped version projected regular starters onto
# negative season averages — a rating near 5.3 every week, which the band table
# permits and football does not. The cap binds only in the tails.
RATING_INFLUENCE_CAP = 0.85
# GKP is far below DEF because the position's real spread is tiny — six
# recorded keepers span 6.0 to 7.8 points — while Influence separates them
# widely (a City keeper who faces nothing scores low on it, a busy one high).
# At the defender weight it manufactured a spread three times the real one and
# ranked Donnarumma last in the league; the work is done by the baseline above.
RATING_PER_INFLUENCE: dict[str, float] = {
    "GKP": 0.020,
    "DEF": 0.100,
    "MID": 0.035,
    "FWD": 0.035,
}
# Minutes a player needs before contributing to the positional baseline, so a
# handful of cameos cannot drag the median.
INFLUENCE_MIN_MINUTES = 270.0

# No term for the match result in the *structural* estimate above. The fitted
# model below does carry fixture context — expected goals for and against and
# the venue — because the recorded ratings show it matters (RATING_CONTEXT).

# [PRIOR] Spread of a rating around its expectation, used to integrate the
# band table rather than look up a point estimate.
# [DATA] Superseded under RATING_MODEL = "fitted" by spreads fitted per
# position and role (rating_model); kept for the "structural" fallback and for
# `insight.rating_sigma`. Against the ratings these were too narrow and
# symmetric: P(10+) forecast 3.5% against 6.4% observed, P(negative) 6.8%
# against 3.9%.
RATING_SIGMA_BASE = 0.30
RATING_SIGMA_MINUTES = 0.27

# How fast a player's own recorded ratings displace the structural estimate
# above. At 4, a player with four recorded ratings is weighted half his own
# history and half the model. This is the mechanism that makes the priors
# temporary rather than permanent.
# [DATA] Superseded under RATING_MODEL = "fitted": shrinking a player's raw
# mean at a fixed 4 toward the structural estimate scored worse than shrinking
# it toward the league mean (MAE 0.514 vs 0.482, LL -3.516 vs -3.317, 2,705
# walk-forward rows). The fitted model shrinks the player's *residual* with an
# empirical-Bayes strength per position instead (RATING_K_BOUNDS).
OBSERVED_PRIOR_MATCHES = 4.0
# Recorded rows needed before `league.fit` will report fitted weights at all.
FIT_MIN_ROWS = 120

# ---------------------------------------------------------------------------
# Fitted rating model (`rating_model.py`)
# ---------------------------------------------------------------------------
# [DATA] Every number below is from `uv run flive-backtest`: walk-forward over
# GW2–12 of 2025/26, 2,705 predicted player-matches with an exact Sofascore
# rating, each predicted from gw < g only. LL is the mean log-probability of
# the rating's 0.1-wide rounding window; higher is better. The two reference
# models it prints alongside, on the same rows:
#
#                       LL      MAE    RMSE   Brier10+  Brier-neg
#   league mean       -3.331   0.490  0.673   0.0608    0.0391
#   own mean, k=4     -3.317   0.482  0.665   0.0598    0.0407
#   structural blend  -3.516   0.514  0.706   0.0623    0.0441   (the old model)
#   fitted            -3.278   0.477  0.660   0.0592    0.0374
#
# Against own-mean-k4, paired over the same rows: LL +0.039 +/- 0.010, MAE
# -0.0055 +/- 0.0024. Better on LL in every position and on MAE in every
# outfield one; keepers' MAE is level (0.741 vs 0.737 +/- 0.012) — no
# pre-match information here predicts a keeper's rating better than a
# constant, and the best constant in hindsight scores 0.731.

# "fitted" (this model) or "structural" (the old blend, for comparison).
RATING_MODEL = "fitted"

# A rated match of at least this many minutes is a start, anything shorter a
# cameo — the split the backtest scores by. [DATA] The two are different
# distributions: starters average 6.9-7.0 with SD 0.64-0.93, cameos 6.6 with
# SD 0.38-0.54. Modelling the rating as a start/cameo mixture, P(start) from
# the player's history, was the largest single gain: LL -3.317 -> -3.289 and
# MAE 0.482 -> 0.478 over own-mean-k4, cameo MAE 0.353 -> 0.336.
RATING_STARTER_MINUTES = 60

# Pseudo-rows pulling each position-role base level toward the role's
# league-wide mean; matters only for sparse cells (keeper cameos: two rows).
# [DATA] Flat from 3 to 30 (LL within 0.0006).
RATING_BASE_PRIOR_ROWS = 10.0

# Half-life, in gameweeks, of the weight an earlier rating carries in the
# player's effect. [DATA] Flat: 4, 8, 16 and no decay all score LL -3.278 to
# -3.279. There is no evidence for recency in twelve gameweeks; 8 is a mild
# hedge against role and form changes that a longer season may show.
RATING_EFFECT_HALF_LIFE = 8.0
# Half-life for the start share behind P(start), and the pseudo-matches of the
# minutes model's P(60 | plays) it is shrunk toward. [DATA] Flat (half-life 2
# to 8, prior 0.5 to 5 all within LL 0.005); recency matters more here in
# principle, since a dropped player's next match is a cameo.
RATING_START_HALF_LIFE = 4.0
RATING_START_PRIOR_MATCHES = 2.0

# Range searched for the empirical-Bayes shrinkage k = within-player variance
# / between-player variance, estimated per position by marginal likelihood.
# [DATA] At the GW13 cutoff: DEF 11, FWD 9, keepers 26, MID 74 — a midfielder
# needs some 74 rated matches before his own record outweighs his position,
# a forward nine. Ratings are mostly match noise: even each player's in-sample
# full-season mean only reaches MAE 0.442. Method of moments, tried first, put
# the between-player variance at or below zero everywhere (k pinned at the
# bound); its fit scored LL -3.294 vs -3.290 for marginal likelihood.
RATING_K_BOUNDS = (1.0, 400.0)

# Multiplier on the fitted spreads. The spreads are the RMS of forward
# residuals (each rating against the effect estimated from still-earlier
# ones), which is the honest figure; mean z^2 still ran 1.13 on the backtest
# because of a heavy tail. [DATA] LL by scale: 1.00 -3.2810, 1.05 -3.2779,
# 1.10 -3.2791, 1.15 -3.2831.
RATING_SIGMA_SCALE = 1.05

# Band points and the 10+/negative probabilities integrate the start/cameo
# mixture, each component with the empirical shape of its position-role's
# forward residuals (RATING_SHAPE_QUANTILES quantiles, each smoothed by a
# kernel RATING_SHAPE_KERNEL sigmas wide; below RATING_SHAPE_MIN_ROWS
# residuals a cell borrows its role's pooled shape). rating_mu/rating_sigma
# stay the mixture's moments. [DATA] Ratings are right-skewed (skew +0.57), so
# a normal under-forecasts the 10+ tail and over-forecasts the negative one.
# Calibration, forecast vs observed: P(10+) 5.3% vs 6.4% as a single normal,
# 6.3% vs 6.4% with the shape; P(negative) 6.5% -> 5.1% vs 3.9%. Brier 10+
# 0.0594 -> 0.0592, negative 0.0391 -> 0.0374. LL and MAE are unaffected by
# construction.
RATING_MIXTURE_POINTS = True
RATING_EMPIRICAL_SHAPE = True
RATING_SHAPE_QUANTILES = 200
RATING_SHAPE_KERNEL = 0.15
RATING_SHAPE_MIN_ROWS = 100

# Fixture context: a per-position ridge of the residual on the fixture's
# expected goals for and against and a home flag, each earlier match priced
# with team ratings as they stood before it. The penalty is picked by
# leave-one-out from RATING_CONTEXT_GRID x rows, floored at RATING_CONTEXT_RIDGE
# pseudo-rows; positions with fewer than RATING_CONTEXT_MIN_ROWS rows get none.
# [DATA] Residuals correlate -0.15 with the opponent's expected goals and
# +0.09 to +0.13 with playing at home. Adding it: LL -3.289 -> -3.281, RMSE
# 0.664 -> 0.660, MID MAE 0.443 -> 0.440; it settles the question the comment
# above left open. Fitted at GW13, per expected goal: DEF +0.10 for / -0.20
# against, MID +0.11 / -0.22, FWD +0.13 / -0.05; home +0.02 to +0.05 beyond
# what the venue already does to the xG. LOO alone (floor 0) chose too light a
# penalty — DEF MAE 0.472 vs 0.470. For keepers it was noise (MAE 0.742 vs
# 0.741), hence the row minimum, which no keeper cell reaches yet.
RATING_CONTEXT = True
RATING_CONTEXT_RIDGE = 300.0

# Touch volume: a player's earlier touches per minute (Sofascore `touches`,
# relative to his position's rate, shrunk by RATING_TOUCH_PRIOR_MINUTES of
# league-average play, log ratio) moves the centre his effect is shrunk to:
# effect = beta[pos] * touch_z + obs_weight * (residual left after it). Each
# training row uses only the player's touches *before* its gameweek, since a
# match's own touches explain its rating after the fact. Ridge per position
# with the context term's floor and row minimum.
# [DATA] 2026-12-04 style study (scratchpad REPORT_style_player): residual vs
# touch rate +0.074 +/- 0.039 per SD for starters, the only player-style main
# effect that held; matchups (crosses, dribbles, aerials) were noise. Backtest
# GW2-12 (2,892 rows) before -> after: LL -3.283 -> -3.281, MAE 0.479 ->
# 0.476, band MAE 2.25 -> 2.24; MID MAE 0.439 -> 0.434, DEF 0.475 -> 0.474,
# FWD 0.482 -> 0.484 (slope negative, -0.24), GKP unchanged (no term);
# starters MAE 0.523 -> 0.520, cameos LL -3.024 -> -3.027. Better in GW4-10,
# level in GW11-12. Slopes at GW14: DEF +0.63, MID +0.39 per unit touch_z
# (Van Hecke +0.25 rating, the top).
RATING_TOUCH = True
RATING_TOUCH_PRIOR_MINUTES = 270.0
RATING_CONTEXT_MIN_ROWS = 300
RATING_CONTEXT_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

# [DATA] Tried and dropped, each scored against the model above:
#   * Sofascore stat rates as the prior for a player's effect — a per-position
#     ridge of players' mean residuals on 18 per-90 rates from Mister (key
#     passes, touches, duels, xG, xA, big chances, saves, goals prevented...).
#     At ridge 30: LL -3.2846 vs -3.2810, MAE 0.4789 vs 0.4767; at ridge 300,
#     LL +0.0017, within noise (paired SE 0.0033). The same rates as direct
#     ridge features, and a per-stat decomposition of each rating with its
#     own shrinkage, were worse still (MAE 0.484-0.493). Ratings are explained
#     in-match by the stat line (R^2 0.82 for MID) but next week's stat line is
#     not predictable enough from the last few to add anything to the
#     player's mean.
#   * A prior on the effect from how often the player starts: LL -3.2836 vs
#     -3.2810.
#   * Moving the location toward the median (MAE favours a median, ratings
#     being skewed): MAE 0.4767 -> 0.4734 but LL -3.281 -> -3.286 and bias
#     -0.034 -> -0.072. Kept at the mean, which LL and xP both want.
#   * Scaling a cameo's effect (0.5, 0.7): within 0.001 LL.
#   * Fixture context for keepers (2026-12-06): the context ridge on GKP rows
#     from 60 rows, ridge floor 300 / 60 / 10. Backtest GW2-12, GKP (215 rows):
#     LL -3.700 -> -3.701 / -3.702 / -3.703, MAE 0.742 -> 0.742 / 0.745 /
#     0.745, points MAE 3.351 -> 3.353 / 3.362; overall unchanged. LOO picks the
#     heaviest penalty and the GW14 fit is ~0 (-0.002 rating per opponent xG):
#     a weak attack means a likelier clean sheet but fewer saves, and the two
#     cancel. GKP vs the weakest third of attacks averaged 5.05 pts vs 3.60
#     against the strongest, but by those teams' full-season goals (hindsight).
#   * FPL threat per minute as a player-effect term (2026-12-07), built like
#     touch volume (log ratio vs position, shrunk 270'). Backtest GW2-14 (3,443
#     rows): instead of touches, LL -3.270 -> -3.272, MAE 0.472 -> 0.474 (MID
#     0.428 -> 0.433; FWD 0.480 -> 0.478); alongside touches, LL -3.270 and
#     MAE 0.472 unchanged (slopes at GW14: DEF +0.02, MID +0.03, FWD +0.16).
#     Touches already carry it. For the goal bonus (walk-forward Poisson NLL
#     of goals, GW4-14, 2,686 outfield rows): threat/90 shrunk 270' beats the
#     raw season xG/90 the model uses by 0.016 +/- 0.009 per row, but xG/90
#     shrunk the same way does as well or better (0.020 +/- 0.008); the gain
#     is the shrinkage, not threat. Shrinking xg_per_90 toward the position's
#     minutes-weighted rate in xP (backtest GW2-14, same 3,443 rows), points
#     MAE 2.6390 -> 2.6383 (270') / 2.6400 (540'), diff -0.0007 +/- 0.0047:
#     DEF 2.482 -> 2.466 (-0.016 +/- 0.006), MID 2.515 -> 2.520, FWD 3.248 ->
#     3.272 (+0.023 +/- 0.023). Ratings untouched. Not adopted: no overall
#     gain, and a DEF-only shrink would be picking the one position that won.
#   * The structural estimate for players with no earlier rating: untestable —
#     every predicted row in GW2–12 has one — so such a player gets his
#     position-role base, with the between-player variance added to sigma.
