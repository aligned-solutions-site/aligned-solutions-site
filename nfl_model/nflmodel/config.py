"""All settings in one place. Change numbers here, not inside the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
OUTPUT = ROOT / "output"
CACHE.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)

# --- Seasons ---------------------------------------------------------------
FIRST_PBP_SEASON = 2011          # play-by-play loaded from here (gives a prior for 2012)
FIRST_TRAIN_SEASON = 2012        # model training starts here
BACKTEST_SEASONS = list(range(2019, 2026))   # walk-forward test years 2019..2025

# --- Bet rules (the user's rules) -------------------------------------------
FLAG_MIN_EDGE = 0.03       # +3 percentage points
FLAG_MIN_PROB = 0.55
STRONG_MIN_EDGE = 0.06
STRONG_MIN_PROB = 0.65
CALIB_BUCKETS = [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 1.00)]
PROVEN_MIN_BETS = 100
PROVEN_MAX_GAP = 0.03
CLV_MIN_BETS = 300

# --- Team ratings -----------------------------------------------------------
RATING_HALF_LIFE_GAMES = 16     # in weeks: a game 16 weeks ago counts half as much (tuned on 2015-2018 only)
PRIOR_SEASON_WEIGHT = 0.6       # last season counts this much extra-discounted (shrinks early-season ratings toward last year)
RATING_RIDGE = 300.0            # in plays: a team with N plays keeps ~N/(N+300) of its raw rating

# --- QB adjustment ----------------------------------------------------------
QB_PRIOR_DROPBACKS = 250        # dropbacks of "backup-level" prior blended into every QB's career number
QB_PRIOR_PERCENTILE = 0.20      # backup level = 20th percentile of qualified-QB EPA/dropback (measured from data)

# --- Simulation -------------------------------------------------------------
N_SIMS = 10_000
N_SIMS_BACKTEST = 2_000         # fewer sims in backtest so it finishes in minutes; same model

# --- Weather ----------------------------------------------------------------
WIND_THRESHOLD_MPH = 15
DOME_ROOFS = {"dome", "closed"}

# Home stadium coordinates (lat, lon, IANA time zone). Used for travel distance and weather.
STADIUMS = {
    "ARI": (33.5276, -112.2626, "America/Phoenix"), "ATL": (33.7554, -84.4010, "America/New_York"),
    "BAL": (39.2780, -76.6227, "America/New_York"), "BUF": (42.7738, -78.7870, "America/New_York"),
    "CAR": (35.2258, -80.8528, "America/New_York"), "CHI": (41.8623, -87.6167, "America/Chicago"),
    "CIN": (39.0955, -84.5161, "America/New_York"), "CLE": (41.5061, -81.6995, "America/New_York"),
    "DAL": (32.7473, -97.0945, "America/Chicago"), "DEN": (39.7439, -105.0201, "America/Denver"),
    "DET": (42.3400, -83.0456, "America/Detroit"), "GB": (44.5013, -88.0622, "America/Chicago"),
    "HOU": (29.6847, -95.4107, "America/Chicago"), "IND": (39.7601, -86.1639, "America/Indiana/Indianapolis"),
    "JAX": (30.3239, -81.6373, "America/New_York"), "KC": (39.0489, -94.4839, "America/Chicago"),
    "LV": (36.0909, -115.1833, "America/Los_Angeles"), "LAC": (33.9535, -118.3392, "America/Los_Angeles"),
    "LA": (33.9535, -118.3392, "America/Los_Angeles"), "MIA": (25.9580, -80.2389, "America/New_York"),
    "MIN": (44.9737, -93.2577, "America/Chicago"), "NE": (42.0909, -71.2643, "America/New_York"),
    "NO": (29.9511, -90.0812, "America/Chicago"), "NYG": (40.8128, -74.0742, "America/New_York"),
    "NYJ": (40.8128, -74.0742, "America/New_York"), "PHI": (39.9008, -75.1675, "America/New_York"),
    "PIT": (40.4468, -80.0158, "America/New_York"), "SF": (37.4030, -121.9700, "America/Los_Angeles"),
    "SEA": (47.5952, -122.3316, "America/Los_Angeles"), "TB": (27.9759, -82.5033, "America/New_York"),
    "TEN": (36.1665, -86.7713, "America/Chicago"), "WAS": (38.9077, -76.8645, "America/New_York"),
    # historical franchise codes
    "OAK": (37.7516, -122.2005, "America/Los_Angeles"), "SD": (32.7831, -117.1196, "America/Los_Angeles"),
    "STL": (38.6328, -90.1885, "America/Chicago"),
}

# The Odds API full team names -> nflverse codes
ODDS_TEAM_NAMES = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}

# The Odds API market key -> our stat name. "td_count" is the "player touchdowns over/under" market (1.5 = 2+ TDs).
PROP_MARKETS = {
    "player_pass_yds": "passing_yards",
    "player_rush_yds": "rushing_yards",
    "player_reception_yds": "receiving_yards",
    "player_receptions": "receptions",
    "player_anytime_td": "anytime_td",
    "player_1st_td": "first_td",
    "player_tds_over": "td_count",
}
DEFAULT_BOOKS = ["fanduel", "fanatics"]      # The Odds API bookmaker keys; change in .env with ODDS_BOOKMAKERS
BOOK_NAMES = {"fanduel": "FanDuel", "fanatics": "Fanatics", "draftkings": "DraftKings", "betmgm": "BetMGM"}
