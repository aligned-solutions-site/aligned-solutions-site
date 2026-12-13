"""Weather from Open-Meteo (free, no key). Domes and closed roofs are skipped.

- forecast_for_game(): hourly forecast at kickoff for upcoming games.
- backfill_history(): one-time download of observed precipitation for past outdoor games,
  so the model can LEARN how much rain/snow matters (run: python run_backtest.py --backfill-weather).
nflverse already supplies observed temperature and wind for past games.
"""
import time

import pandas as pd
import requests

from .config import CACHE, DOME_ROOFS, STADIUMS

WX_CACHE = CACHE / "weather_history.parquet"


def load_weather_cache():
    return pd.read_parquet(WX_CACHE) if WX_CACHE.exists() else None


def _kick_hour(gameday, gametime):
    return pd.Timestamp(f"{gameday} {gametime or '13:00'}").floor("h")  # nflverse times are US/Eastern


def forecast_for_game(home_team, gameday, gametime, roof):
    if roof in DOME_ROOFS:
        return {"wx_note": "dome", "temp_f": 70.0, "wind_mph": 0.0, "precip_mm": 0.0}
    lat, lon, _ = STADIUMS[home_team]
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=20, params={
            "latitude": lat, "longitude": lon, "hourly": "temperature_2m,precipitation,wind_speed_10m",
            "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "timezone": "America/New_York",
            "forecast_days": 16})
        js = r.json()
        if js.get("error"):
            return {"wx_note": f"weather unavailable: {js.get('reason', '')[:60]}"}
        h = pd.DataFrame(js["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        row = h[h["time"] == _kick_hour(gameday, gametime)]
        if row.empty:
            return {"wx_note": "kickoff beyond forecast window"}
        row = row.iloc[0]
        return {"wx_note": "forecast", "temp_f": float(row["temperature_2m"]),
                "wind_mph": float(row["wind_speed_10m"]), "precip_mm": float(row["precipitation"])}
    except Exception as e:
        return {"wx_note": f"weather unavailable: {str(e)[:60]}"}


def backfill_history(schedule, sleep=0.2):
    """Observed precipitation at kickoff for every past outdoor game. Cached; safe to re-run."""
    done = load_weather_cache()
    have = set(done["game_id"]) if done is not None else set()
    todo = schedule[schedule["home_score"].notna() & ~schedule["roof"].isin(DOME_ROOFS)
                    & ~schedule["game_id"].isin(have) & schedule["home_team"].isin(STADIUMS.keys())
                    & (schedule["location"] != "Neutral")]
    rows = []
    # one request per (stadium, season) covering the whole season keeps us far below rate limits
    for (team, season), grp in todo.groupby(["home_team", "season"]):
        lat, lon, _ = STADIUMS[team]
        start, end = grp["gameday"].min(), grp["gameday"].max()
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=60, params={
            "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
            "hourly": "precipitation", "timezone": "America/New_York"})
        js = r.json()
        if js.get("error"):
            print("  weather backfill stopped:", js.get("reason"))
            break
        h = pd.DataFrame(js["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        h = h.set_index("time")["precipitation"]
        for _, g in grp.iterrows():
            k = _kick_hour(g["gameday"], g["gametime"])
            window = h.loc[k: k + pd.Timedelta(hours=3)]  # rain during the game
            rows.append({"game_id": g["game_id"], "precip_mm": float(window.sum()) if len(window) else None})
        time.sleep(sleep)
    if rows:
        new = pd.DataFrame(rows)
        out = new if done is None else pd.concat([done, new], ignore_index=True)
        out.to_parquet(WX_CACHE, index=False)
        print(f"  weather backfill: added {len(new)} games")
    return load_weather_cache()
