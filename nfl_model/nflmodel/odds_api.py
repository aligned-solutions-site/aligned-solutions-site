"""The Odds API client (https://the-odds-api.com), priced at YOUR sportsbooks (default FanDuel + Fanatics).

Credits (free tier = 500/month). Asking for specific bookmakers costs the same as one region for up to 10 books.
  game lines: 3 markets = 3 credits per run
  props: 7 markets = 7 credits PER GAME (~112 for a 16-game week)
So one full run is ~115 credits: about 4 full runs a month on the free tier. Remaining credits print every run.
If a market or book is not offered, the run says so on the page instead of guessing.
"""
import os

import pandas as pd
import requests
from dotenv import load_dotenv

from .config import DEFAULT_BOOKS, ODDS_TEAM_NAMES, PROP_MARKETS, ROOT
from .injuries import norm_name

BASE = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
NOTES = []   # human-readable notes about what the API did / did not return this run


def api_key():
    load_dotenv(ROOT / ".env")
    k = os.getenv("ODDS_API_KEY", "").strip()
    return None if not k or k.startswith("paste_") else k


def preferred_books():
    load_dotenv(ROOT / ".env")
    raw = os.getenv("ODDS_BOOKMAKERS", "") or os.getenv("ODDS_BOOKMAKER", "")
    books = [b.strip().lower() for b in raw.split(",") if b.strip()]
    return books or list(DEFAULT_BOOKS)


def _get(url, params):
    r = requests.get(url, params=params, timeout=30)
    left = r.headers.get("x-requests-remaining")
    if left is not None:
        print(f"  [odds api] credits remaining this month: {left}")
    r.raise_for_status()
    return r.json()


def parse_game_odds(events, books):
    """-> one row per (game, book), nflverse convention (spread_line > 0 means HOME favored)."""
    rows = []
    for ev in events:
        home, away = ODDS_TEAM_NAMES.get(ev["home_team"]), ODDS_TEAM_NAMES.get(ev["away_team"])
        if not home:
            continue
        for b in ev.get("bookmakers", []):
            if b["key"] not in books:
                continue
            row = {"event_id": ev["id"], "home_team": home, "away_team": away, "commence_time": ev["commence_time"],
                   "book": b["key"]}
            for m in b["markets"]:
                o = {x["name"]: x for x in m["outcomes"]}
                try:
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
                except KeyError:
                    continue
            rows.append(row)
    return pd.DataFrame(rows)


def fetch_game_odds(key, books):
    ev = _get(f"{BASE}/odds", {"apiKey": key, "bookmakers": ",".join(books), "markets": "h2h,spreads,totals",
                               "oddsFormat": "american"})
    df = parse_game_odds(ev, books)
    for b in books:
        if df.empty or b not in set(df["book"]):
            NOTES.append(f"No game lines returned for bookmaker '{b}' (check the key name or that it covers your state).")
    return df


def parse_props(js, books):
    """-> rows: book, player, player_key, stat, line, over_odds, under_odds.
    Yes/No markets (anytime TD, first TD) put the YES price in over_odds and NO (if offered) in under_odds."""
    rows = []
    for b in js.get("bookmakers", []):
        if b["key"] not in books:
            continue
        for m in b["markets"]:
            stat = PROP_MARKETS.get(m["key"])
            if not stat:
                continue
            by = {}
            for o in m["outcomes"]:
                p = o.get("description") or o.get("name")
                side = o["name"].lower()
                if side not in ("over", "under", "yes", "no"):     # e.g. first TD lists the player as the outcome name
                    side, p = "yes", o["name"] if not o.get("description") else o["description"]
                line = o.get("point", 0.5 if stat in ("anytime_td", "first_td") else None)
                if line is None:
                    continue
                d = by.setdefault((p, line), {"book": b["key"], "player": p, "player_key": norm_name(p), "stat": stat,
                                              "line": float(line)})
                d["over_odds" if side in ("over", "yes") else "under_odds"] = o["price"]
            rows.extend(by.values())
    return pd.DataFrame(rows)


def fetch_props(key, event_id, books):
    """Asks for all prop markets at once; if the API rejects one market key, asks for each separately and
    notes which ones are not offered, rather than failing the whole run."""
    params = {"apiKey": key, "bookmakers": ",".join(books), "oddsFormat": "american"}
    try:
        return parse_props(_get(f"{BASE}/events/{event_id}/odds", {**params, "markets": ",".join(PROP_MARKETS)}), books)
    except requests.HTTPError:
        frames = []
        for mk in PROP_MARKETS:
            try:
                frames.append(parse_props(_get(f"{BASE}/events/{event_id}/odds", {**params, "markets": mk}), books))
            except requests.HTTPError as e:
                NOTES.append(f"Market '{mk}' not available ({str(e)[:60]})")
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
