"""The Odds API client (https://the-odds-api.com). Free tier = 500 credits/month.

Cost per weekly run (regions=us): game lines = 3 credits (h2h, spreads, totals);
props = 5 markets x 1 region = 5 credits PER GAME (~80 for a 16-game week). About 85 credits a run,
so the free tier covers ~5 full runs a month. Remaining credits are printed every run.
"""
import os

import pandas as pd
import requests
from dotenv import load_dotenv

from .config import ODDS_TEAM_NAMES, PROP_MARKETS, ROOT
from .injuries import norm_name

BASE = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"


def api_key():
    load_dotenv(ROOT / ".env")
    k = os.getenv("ODDS_API_KEY", "").strip()
    return None if not k or k.startswith("paste_") else k


def preferred_book():
    load_dotenv(ROOT / ".env")
    return os.getenv("ODDS_BOOKMAKER", "draftkings").strip().lower()


def _get(url, params):
    r = requests.get(url, params=params, timeout=30)
    left = r.headers.get("x-requests-remaining")
    if left is not None:
        print(f"  [odds api] credits remaining this month: {left}")
    r.raise_for_status()
    return r.json()


def _pick_book(bookmakers, book):
    for b in bookmakers:
        if b["key"] == book:
            return b
    return bookmakers[0] if bookmakers else None


def parse_game_odds(events, book):
    """-> DataFrame in nflverse column convention (spread_line > 0 means HOME favored)."""
    rows = []
    for ev in events:
        home, away = ODDS_TEAM_NAMES.get(ev["home_team"]), ODDS_TEAM_NAMES.get(ev["away_team"])
        b = _pick_book(ev.get("bookmakers", []), book)
        if not b or not home:
            continue
        row = {"event_id": ev["id"], "home_team": home, "away_team": away, "commence_time": ev["commence_time"],
               "book": b["key"]}
        for m in b["markets"]:
            o = {x["name"]: x for x in m["outcomes"]}
            if m["key"] == "h2h":
                row["home_moneyline"] = o[ev["home_team"]]["price"]
                row["away_moneyline"] = o[ev["away_team"]]["price"]
            elif m["key"] == "spreads":
                row["spread_line"] = -float(o[ev["home_team"]]["point"])   # home -3 -> spread_line +3
                row["home_spread_odds"] = o[ev["home_team"]]["price"]
                row["away_spread_odds"] = o[ev["away_team"]]["price"]
            elif m["key"] == "totals":
                row["total_line"] = float(o["Over"]["point"])
                row["over_odds"] = o["Over"]["price"]
                row["under_odds"] = o["Under"]["price"]
        rows.append(row)
    return pd.DataFrame(rows)


def fetch_game_odds(key, book):
    ev = _get(f"{BASE}/odds", {"apiKey": key, "regions": "us", "markets": "h2h,spreads,totals",
                               "oddsFormat": "american"})
    return parse_game_odds(ev, book)


def parse_props(js, book):
    """-> rows: player, player_key, stat, line, over_odds, under_odds (anytime TD: yes_odds in over_odds)."""
    rows = []
    b = _pick_book(js.get("bookmakers", []), book)
    if not b:
        return pd.DataFrame()
    for m in b["markets"]:
        stat = PROP_MARKETS.get(m["key"])
        if not stat:
            continue
        by_player = {}
        for o in m["outcomes"]:
            p = o.get("description") or o.get("name")
            d = by_player.setdefault(p, {"player": p, "player_key": norm_name(p), "stat": stat, "book": b["key"],
                                         "line": o.get("point", 0.5)})
            side = o["name"].lower()
            if side in ("over", "yes"):
                d["over_odds"] = o["price"]
            elif side in ("under", "no"):
                d["under_odds"] = o["price"]
        rows.extend(by_player.values())
    return pd.DataFrame(rows)


def fetch_props(key, event_id, book):
    js = _get(f"{BASE}/events/{event_id}/odds", {"apiKey": key, "regions": "us",
                                                 "markets": ",".join(PROP_MARKETS), "oddsFormat": "american"})
    return parse_props(js, book)
