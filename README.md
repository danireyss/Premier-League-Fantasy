# flive

A Streamlit + Polars toolkit for winning a **Mister** fantasy league
(mister.mundodeportivo.com) in the Premier League.

Mister doesn't score like FPL. A player's points come from his **Sofascore
match rating**, converted through a band table, plus a goal bonus by position.
So this app forecasts *ratings*, not FPL events, and turns them into expected
points under the league's own rules. It also helps with the money side:
captain choice, buys within budget, and what rivals can afford.

Player stats come from the public FPL API, which needs no key. Ratings, points,
values, owners and clauses come from your own logged-in Mister account, through
small browser scripts (see [Mister data](#mister-data)).

## Scoring model

```
points = band(Sofascore rating) + goal bonus × goals + red-card penalty
```

| Rating | Points | Rating | Points |
|---|---|---|---|
| 9.3–10 | 12 | 6.8–6.9 | 4 |
| 8.6–9.2 | 11 | 6.6–6.7 | 3 |
| 8.0–8.5 | 10 | 6.4–6.5 | 2 |
| 7.8–7.9 | 9 | 6.2–6.3 | 1 |
| 7.6–7.7 | 8 | 6.0–6.1 | 0 |
| 7.4–7.5 | 7 | 5.8–5.9 | −1 |
| 7.2–7.3 | 6 | 5.4–5.7 | −2 |
| 7.0–7.1 | 5 | 5.0–5.3 | −3 |
| | | 0–4.9 | −4 |

- **Goal bonus:** DEF +5, MID +4, FWD +3. It uses the position *Mister* lists the player at.
- **Assists:** no bonus.
- **Captain:** multiplied by his market value: under €5M ×3, €5M–€10M ×2, €10M and over ×1.5. The best captain is often a cheap player, not the top scorer.

The band table was checked exactly against several thousand real Mister
player-matches. Rules that aren't confirmed are marked `[ASSUMPTION]` in
`src/flive/config.py`.

**The rating model** (`rating_model.py`) is fitted, not hand-tuned:
- **Base level:** by position and role (starter or cameo).
- **Player effect:** shrunk toward the average with empirical Bayes, and nudged by touch volume.
- **Start or cameo:** a mixture weighted by the chance he starts.
- **Fixture context:** expected goals for and against, and home or away.
- **Output:** a full distribution over the bands, so the app reports a ceiling (P(10+)) and a floor (P(negative)) as well as the expected points.

Every change is measured with a walk-forward backtest (`flive-backtest`)
against simple reference models.

## Pages

| Page | What it's for |
|---|---|
| **This Gameweek** | Captain advice for your real squad, your projected XI, the predicted best XI across the league, top picks, team-news overrides |
| **My Team** | Your best XI on a pitch, an optimizer (best buys within your money), one-for-one swaps, a squad editor for what-ifs |
| **Projection** | Expected points for upcoming gameweeks; filter by position, club, minutes and cost (clause if owned, value if free) |
| **Players** | Season stats from Mister's Sofascore lines, xG/xA scatter, positional profiles (rank on any one or two sides), cost filter |
| **Compare** | Two to four players: expected points, cost, owner and fixtures, a playing-style chart, the full stat table |
| **Fixtures** | Difficulty ticker from club attack and defence ratings built from match-by-match xG |
| **Prices** | Value and ownership movers |
| **Rivals** | Estimated cash for every manager, who can afford whose clause, transfer logs |
| **Matches / Fantasy** | Live scores, xG timelines and live gameweek scoring |

## Getting started

```sh
uv sync
cp .env.example .env          # set FLIVE_MANAGER to your Mister manager name
uv run flive-ingest           # FPL ingest daemon; keep it running
uv run streamlit run app.py --server.address localhost
```

Or both at once: `docker compose up`.

Data lives in `./data` (gitignored); set `FLIVE_DATA_DIR` to move it. The app
only reads, so start the ingest first.

### Commands

| Command | Does |
|---|---|
| `flive-ingest` | FPL live and slow loops into the parquet store |
| `flive-backfill` | FPL per-match history for settled gameweeks |
| `flive-compact` | Compact the append-only store (daily) |
| `flive-mister-import <json>` | Import Mister ratings and Sofascore stat lines |
| `flive-mister-values <psv>` | Import Mister values, owners and clauses |
| `flive-rivals-import <json>` | Import the league feed, squads and your balance |
| `flive-rivals-anchor <manager> <€M>` | Pin a rival's known balance |
| `flive-team-news <json>` | Set lineup or injury overrides |
| `flive-backtest [--set K=V]` | Walk-forward accuracy against reference models |

Run them with `uv run`. Tests: `uv run --with pytest pytest tests -q`.
Headless check of every page: `uv run python scripts/smoke_check.py`.

## Mister data

Mister has no public API, so `scripts/mister/` holds small scripts you run in
your own logged-in browser tab on mister.mundodeportivo.com:

| Script | Collects |
|---|---|
| `capture_values.js` | Every player's value, trend, owner and clause (Search page) |
| `refresh_rivals.js` | League feed, every manager's squad and lineups, your balance |
| `scrape_ratings.js` | Per-match Sofascore ratings and stat lines (resumable) |
| `scan_owners.js` | Full ownership and value history (slow; rarely needed) |

Each one posts its result to `scripts/mister/receiver.py`: a one-shot server
on 127.0.0.1 that accepts only the Mister origin and writes one file. Then you
import that file with the matching command above.

The scripts only make the requests the site's own pages make. Run them sparingly:
it's load on your account. If you're in more than one league, Mister serves
whichever one is active, so check it before capturing.

## Layout

```
app.py              navigation and shared sidebar
ui/views/           one file per page
ui/common.py        cached reads, palettes, formatting
src/flive/          ingest, store, models, queries, optimizer, rivals
scripts/            smoke check, Mister browser scripts
tests/              pytest (never touches ./data)
```

[NOTES.md](NOTES.md) has older design notes on the ingest and the store.
