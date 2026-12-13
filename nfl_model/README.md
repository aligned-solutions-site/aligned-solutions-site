# NFL Betting Model — plain-English guide

A weekly model for NFL game sides/totals and player props. It **refuses to call anything a bet unless the
backtest proves an edge**. Right now it does not: see "Current verdict" below.

## What you need (one time, ~10 minutes)

1. Install Python 3.11 or newer (python.org). On Windows, tick "Add Python to PATH".
2. Open a terminal in this `nfl_model` folder and run:
   ```
   pip install -r requirements.txt
   ```
3. Get a free key at https://the-odds-api.com, then copy `.env.example` to `.env` and paste the key in.
   Prices come from **FanDuel and Fanatics** (set in `.env` as `ODDS_BOOKMAKERS=fanduel,fanatics`; first one = main book).
   Without a key the model still runs on nflverse's lines, but it can't price props or slips.
4. Optional, one time: download real game-day rain/snow for past games so the model can learn its effect:
   ```
   python run_backtest.py --backfill-weather
   ```

## Every week (2 commands)

| When | Command | What it does |
|---|---|---|
| Once now, then each offseason | `python run_backtest.py` | Walk-forward test 2019-2025, all 4 gates, writes `output/backtest_report.html` (~10 min) |
| Tuesday-Thursday | `python run_weekly.py` | Prices next week's games and props, writes `output/week_YYYY_WW.html` |
| Sunday morning (optional) | `python run_weekly.py` | A second snapshot close to kickoff, so prop closing-line value can be measured |
| Monday/Tuesday | `python run_weekly.py --grade` | Grades last week's logged picks and measures real closing-line value |

Open the `.html` file in any browser. Free Odds API tier = 500 credits/month. One full run uses about 115
(3 for game lines + 7 prop markets per game), so you get about 4 full runs a month.

## What each piece does

- **Data** (`nflmodel/data.py`): play-by-play, schedules with closing lines and odds, player stats, injuries,
  snap counts, rosters, depth charts from nflverse. Saved in `cache/` so later runs are fast.
- **Team ratings** (`ratings.py`): opponent-adjusted EPA/play and success rate, offense and defense, pass and
  rush, recent games count more, last season counts early in the year. Only past games are used.
- **QB adjustment**: each starter's career EPA per dropback, blended with a backup-level prior (250 dropbacks).
  Compared to the QBs the team's rating was built on, so a returning starter gets credit and a backup is docked.
  If the listed starter is Out/Doubtful, the next QB on the depth chart is used.
- **Other inputs**: home field, rest, travel distance and time zones, dome/turf, wind over 15 mph, cold,
  precipitation (once backfilled), and missing snap share at OL, top-2 WR, edge rusher and CB.
- **Model 1** (`game_model.py`): predicts home margin and total, then blends with the market:
  `final = w × model + (1 − w) × market line`. `w` is fit on earlier seasons only.
- **Turning numbers into probabilities** (`margin_dist.py`): uses how real games with that line ended,
  so exact landings on 3, 7, 10 (pushes and near-misses) are priced correctly. No bell curve.
- **Model 2** (`props.py`): 10,000 simulated games per matchup. Volume (pass attempts, carries) depends on the
  spread, total and how the simulated game goes. Shares (targets, carries, red zone) come from recent games, and
  injured or inactive players' shares are redistributed. Yards are drawn from skewed distributions, and receptions
  are counts. A QB's yards are the sum of his receivers' yards in the same simulation, so they move together.
  `price_parlay()` prices same-game legs jointly, never as independent bets.

## Rules applied to every side

- **Break-even** = win rate the price needs, vig included (−110 → 52.4%). **Fair** = market's own chance, vig removed.
- **EDGE** = model probability − break-even. (Using break-even, not the no-vig fair price, because the vig is
  what you actually pay.)
- **Flag**: EDGE ≥ +3 pts and model ≥ 55%. **Strong**: EDGE ≥ +6, model ≥ 65%, AND that probability band
  was proven in the backtest (100+ bets, hit rate within 3 pts of prediction).

## The weekly page (`output/week_YYYY_WW.html` + `.csv`)

One file that opens in any browser, phone included, even offline. Dark mode.
- **Banner at the top** tells you honestly whether the backtest found an edge. Right now it says NO EDGE FOUND.
- **Sections** for 1pm ET, 4pm ET, prime time and other windows. Division games are tagged, and one checkbox hides them.
- **Each row** shows line, odds, break-even %, model %, edge, confidence band (✅ proven / ❌ not), status, and stake.
  **Tap a row** to see the top 3 reasons in plain English and every step of the math, including the Kelly stake.
- **Status:** PASS (doesn't meet the rules) · LEAN (meets the rules but no validated edge, $0 stake) · BET / STRONG
  (only once validation passes) · **TO VERIFY** (something couldn't be fetched, so it's excluded). TO VERIFY means:
  - no live sportsbook price,
  - this week's injury report isn't out,
  - or an outdoor total has no weather forecast.
- **Stakes:** quarter-Kelly, capped at 2% of the bankroll you type in (the page remembers it). Parlays are capped at 1%.
  Anything that isn't a validated BET gets $0.
- **Parlay builder:** tap + on rows. It shows the true chance from the same simulations (same-game legs move
  together), the "if independent" number for comparison, payout, profit-boost math, break-even, expected value in
  dollars, and the suggested stake.
- **Your books:** each row shows the better price between FanDuel and Fanatics for that exact line. Tap a row to see
  both prices. The market's own "fair" chance comes from your main book only.
- **Scoring props:** anytime TD, first TD scorer, 2+ TDs. These come from the same simulated games: each team's TDs
  follow its simulated points, and each TD goes to a player by red-zone share. First TD assumes the order of TDs
  inside a game is random, and defensive/special-teams TDs are included. They have their own calibration bands.
- **Slip ideas (Safest / Moderate / Risky):** each leg comes from a different game and is priced at ONE book, and
  everything is explained in plain English ("hits about 6 in 10, $10 pays $26"). Every leg must clear your rules
  (edge +3 or more, at least 55%). The one exception is the Risky slip, which allows one long shot (+150 or longer)
  that only needs the +3 edge. A slip only appears if its average result is positive. While the model is unproven,
  the suggested stake is $0.
- **Plain-English bottom line** at the top, plus a "how to read this page" box.
- **Season tracker:** every flagged pick at the first price seen, its result, running ROI and running CLV
  (filled in by `python run_weekly.py --grade`).
- **The CSV** has the same rows, sorted by edge, for spreadsheets.

## The four gates

1. **No leakage**: every feature for a game uses only data from before that game's week. The backtest trains on
   seasons before N and tests on N, for N = 2019 … 2025.
2. **Beat the closing line**: free data only has the closing line, and backtest bets are placed at that line, so
   classic CLV can't be measured in the past. Instead the backtest checks whether flagged sides won more often than
   the closing no-vig price said they would. If that is ≤ 0, or there are fewer than 300 bets, it prints
   **NO EDGE FOUND** and shows leans only. Going forward, `--grade` measures true CLV on every logged pick, and the
   gate switches on once 300+ graded picks show positive CLV.
3. **Calibration**: probability buckets with actual hit rates and a chart (`output/calibration_*.png`).
4. **Scorecard**: win rate, ROI at the real posted odds, max losing streak and Brier score, versus betting the
   market favorite every game and versus a coin flip.

**Props honesty note**: there are no free historical prop prices, so props can't be proven profitable in a
backtest. The backtest checks prop calibration against a proxy line (the player's own recent median). Props stay
**leans only** until 300+ real logged props show positive closing-line value.

## Current verdict
See `output/backtest_report.html` after running the backtest. It is summarized in the chat that delivered this
code and changes only when the data does.
