"""Downloads nflverse data once and caches it on disk as parquet files.

Finished seasons are downloaded once and never again. The current season is
re-downloaded when its cached copy is more than 6 hours old, so each weekly run
sees the latest results, injuries and depth charts.
"""
import datetime as dt
import time

import nflreadpy as nfl
import pandas as pd

from .config import CACHE

PBP_COLS = [
    "game_id", "season", "week", "season_type", "game_date", "posteam", "defteam", "home_team", "away_team",
    "play_type", "pass", "rush", "epa", "success", "qb_dropback", "qb_kneel", "qb_spike", "sack",
    "passer_player_id", "passer_player_name", "rusher_player_id", "receiver_player_id",
    "yardline_100", "yards_gained", "air_yards", "complete_pass", "touchdown", "pass_touchdown",
    "rush_touchdown", "td_player_id", "two_point_attempt", "wp", "down",
]


def current_season(today=None):
    today = today or dt.date.today()
    return today.year if today.month >= 8 else today.year - 1


def _is_stale(path, season):
    if not path.exists():
        return True
    if season is not None and season < current_season():
        return False
    return (time.time() - path.stat().st_mtime) > 6 * 3600


def _cached(name, season, loader, refresh=False):
    path = CACHE / f"{name}_{season}.parquet"
    if refresh or _is_stale(path, season):
        df = loader()
        df.to_parquet(path, index=False)
        return df
    return pd.read_parquet(path)


def _many(name, seasons, fn, refresh=False):
    frames = []
    for s in seasons:
        try:
            frames.append(_cached(name, s, lambda s=s: fn(s), refresh))
        except Exception as e:  # season not published yet, etc.
            print(f"  [data] {name} {s}: not available ({str(e)[:80]})")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def pbp(seasons, refresh=False):
    def fn(s):
        df = nfl.load_pbp([s])
        cols = [c for c in PBP_COLS if c in df.columns]
        return df.select(cols).to_pandas()
    return _many("pbp", seasons, fn, refresh)


RELOCATED = {"STL": "LA", "SD": "LAC", "OAK": "LV"}


def schedules(refresh=False):
    """All games since 1999. Team codes are standardized to today's (STL->LA, SD->LAC, OAK->LV) to match
    play-by-play; the original codes are kept in home_team_orig / away_team_orig (used for travel)."""
    path = CACHE / "schedules_all.parquet"
    if refresh or _is_stale(path, None):
        df = nfl.load_schedules(list(range(1999, current_season() + 1))).to_pandas()
        df.to_parquet(path, index=False)
    else:
        df = pd.read_parquet(path)
    for side in ["home", "away"]:
        df[f"{side}_team_orig"] = df[f"{side}_team"]
        df[f"{side}_team"] = df[f"{side}_team"].replace(RELOCATED)
    return df


def player_stats(seasons, refresh=False):
    return _many("player_stats", seasons, lambda s: nfl.load_player_stats([s]).to_pandas(), refresh)


def injuries(seasons, refresh=False):
    return _many("injuries", seasons, lambda s: nfl.load_injuries([s]).to_pandas(), refresh)


def snap_counts(seasons, refresh=False):
    return _many("snaps", seasons, lambda s: nfl.load_snap_counts([s]).to_pandas(), refresh)


def rosters_weekly(seasons, refresh=False):
    return _many("rosters", seasons, lambda s: nfl.load_rosters_weekly([s]).to_pandas(), refresh)


def depth_charts(season, refresh=False):
    return _cached("depth", season, lambda: nfl.load_depth_charts([season]).to_pandas(), refresh)


def nextgen(seasons, stat_type="receiving", refresh=False):
    return _many(f"ngs_{stat_type}", seasons,
                 lambda s: nfl.load_nextgen_stats([s], stat_type=stat_type).to_pandas(), refresh)
