"""Builds one row per game with every pre-kickoff feature the game model uses."""
import numpy as np
import pandas as pd

from . import data, injuries as inj_mod, ratings as R
from .config import DOME_ROOFS, FIRST_PBP_SEASON, FIRST_TRAIN_SEASON, STADIUMS, WIND_THRESHOLD_MPH, CACHE
from .weather import load_weather_cache

MARGIN_FEATURES = [
    "d_pass_epa", "d_rush_epa", "d_pass_sr", "d_rush_sr", "d_qb", "d_inj_ol", "d_inj_wr", "d_inj_edge",
    "d_inj_cb", "rest_diff", "travel_kmi", "tz_shift", "home_field", "div_game",
]
TOTAL_FEATURES = [
    "s_pass_epa", "s_rush_epa", "s_pass_sr", "s_rush_sr", "s_qb", "s_plays", "s_inj_ol", "s_inj_wr",
    "s_inj_edge", "s_inj_cb", "dome", "turf", "wind_over", "cold", "precip",
]


def haversine_miles(a, b):
    la1, lo1 = np.radians(a[0]), np.radians(a[1])
    la2, lo2 = np.radians(b[0]), np.radians(b[1])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


_TZ_OFFSET = {"America/New_York": -5, "America/Detroit": -5, "America/Indiana/Indianapolis": -5,
              "America/Chicago": -6, "America/Denver": -7, "America/Phoenix": -7, "America/Los_Angeles": -8}


def _travel(row):
    if row["location"] == "Neutral":
        return 0.0, 0.0
    h, a = STADIUMS.get(row["home_team_orig"]), STADIUMS.get(row["away_team_orig"])
    if not h or not a:
        return 0.0, 0.0
    return haversine_miles(a, h) / 1000.0, abs(_TZ_OFFSET[h[2]] - _TZ_OFFSET[a[2]])


def resolve_starters(games, inj, depth, target_ids=()):
    """For upcoming games: if the scheduled QB is listed Out/Doubtful, use the next QB on the depth chart."""
    games = games.copy()
    target = games["game_id"].isin(set(target_ids))
    if inj is None or inj.empty:
        return games
    out_ids = set(inj[inj["report_status"].isin(["Out", "Doubtful"]) & (inj["position"] == "QB")]["gsis_id"])
    if depth is None or depth.empty or not out_ids:
        return games
    d = depth[depth["pos_abb"] == "QB"].copy()
    d = d[d["dt"] == d.groupby("team")["dt"].transform("max")].sort_values(["team", "pos_rank"])
    for side in ["home", "away"]:
        for i, r in games[target].iterrows():
            if r[f"{side}_qb_id"] in out_ids:
                alt = d[(d["team"] == r[f"{side}_team"]) & (~d["gsis_id"].isin(out_ids))]
                if len(alt):
                    games.at[i, f"{side}_qb_id"] = alt.iloc[0]["gsis_id"]
                    games.at[i, f"{side}_qb_name"] = alt.iloc[0]["player_name"] + " (backup: starter out)"
    return games


def add_weather_features(g):
    wind = np.where(g["dome"] == 1, 0, g["wind"].fillna(0))
    temp = np.where(g["dome"] == 1, 70, g["temp"].fillna(60))
    g["wind_over"] = np.maximum(wind - WIND_THRESHOLD_MPH, 0)
    g["cold"] = np.maximum(40 - temp, 0)
    return g


def build_game_table(refresh=False, upcoming_inj=None, upcoming_depth=None, target_ids=()):
    seasons = list(range(FIRST_PBP_SEASON, data.current_season() + 1))
    sched = data.schedules(refresh)
    sched = sched[sched["season"] >= FIRST_TRAIN_SEASON].copy()
    sched = resolve_starters(sched, upcoming_inj, upcoming_depth, target_ids)

    plays = R.clean_plays(data.pbp(seasons, refresh))
    tg = R.team_games(plays)
    tr = R.build_team_ratings(tg, sched)
    qv, qbase = R.build_qb_values(R.qb_weekly(plays), sched)
    injuries = data.injuries(seasons[1:], refresh)
    snaps = data.snap_counts(seasons[1:], refresh)
    injf = inj_mod.team_injury_features(injuries, snaps)

    g = sched[["game_id", "season", "week", "game_type", "gameday", "gametime", "home_team", "away_team",
               "home_score", "away_score", "result", "total", "location", "home_rest", "away_rest", "div_game",
               "roof", "surface", "temp", "wind", "spread_line", "total_line", "home_moneyline", "away_moneyline",
               "home_spread_odds", "away_spread_odds", "over_odds", "under_odds", "home_qb_id", "away_qb_id",
               "home_qb_name", "away_qb_name", "stadium_id", "home_team_orig", "away_team_orig"]].copy()
    for side in ["home", "away"]:
        t = tr.add_prefix(f"{side}_").rename(columns={f"{side}_season": "season", f"{side}_week": "week"})
        g = g.merge(t, on=["season", "week", f"{side}_team"], how="left")
        q = qv.rename(columns={"qb": f"{side}_qb_id", "qb_val": f"{side}_qb_val", "qb_db": f"{side}_qb_db",
                               "qb_prior": f"{side}_qb_prior"})
        g = g.merge(q, on=["season", "week", f"{side}_qb_id"], how="left")
        b = qbase.rename(columns={"team": f"{side}_team", "qb_base": f"{side}_qb_base"})
        g = g.merge(b, on=["season", "week", f"{side}_team"], how="left")
        i = injf.rename(columns={"team": f"{side}_team"}).add_prefix(f"{side}_").rename(
            columns={f"{side}_season": "season", f"{side}_week": "week", f"{side}_{side}_team": f"{side}_team"})
        g = g.merge(i, on=["season", "week", f"{side}_team"], how="left")
    # QB with no NFL dropbacks yet -> backup-level prior; QB delta vs the QBs the rating was built on
    for side in ["home", "away"]:
        prior = g.groupby(["season", "week"])[f"{side}_qb_prior"].transform("max")
        g[f"{side}_qb_val"] = g[f"{side}_qb_val"].fillna(prior).fillna(-0.05)
        g[f"{side}_qb_delta"] = (g[f"{side}_qb_val"] - g[f"{side}_qb_base"]).fillna(0)
        for c in ["inj_ol", "inj_wr", "inj_edge", "inj_cb"]:
            g[f"{side}_{c}"] = g[f"{side}_{c}"].fillna(0)

    # expected EPA for each offense = its offense rating + the opposing defense's "allowed" rating
    for m in R.METRICS:
        h_exp = g[f"home_off_{m}"] + g[f"away_def_{m}"]
        a_exp = g[f"away_off_{m}"] + g[f"home_def_{m}"]
        g[f"d_{m}"] = h_exp - a_exp
        g[f"s_{m}"] = h_exp + a_exp
    g["d_qb"] = g["home_qb_delta"] - g["away_qb_delta"]
    g["s_qb"] = g["home_qb_delta"] + g["away_qb_delta"]
    g["s_plays"] = g["home_plays_pg"] + g["away_plays_pg"]
    for c in ["inj_ol", "inj_wr", "inj_edge", "inj_cb"]:
        # positive = the AWAY team is missing more (good for home)
        g[f"d_{c}"] = g[f"away_{c}"] - g[f"home_{c}"]
        g[f"s_{c}"] = g[f"away_{c}"] + g[f"home_{c}"]
    g["rest_diff"] = (g["home_rest"] - g["away_rest"]).clip(-7, 7).fillna(0)
    tt = g.apply(_travel, axis=1, result_type="expand")
    g["travel_kmi"], g["tz_shift"] = tt[0], tt[1]
    g["home_field"] = (g["location"] != "Neutral").astype(float)
    g["div_game"] = g["div_game"].fillna(0).astype(float)
    g["dome"] = g["roof"].isin(DOME_ROOFS).astype(float)
    g["turf"] = (~g["surface"].fillna("grass").str.contains("grass")).astype(float)
    g = add_weather_features(g)
    wx = load_weather_cache()
    if wx is not None and len(wx):
        g = g.merge(wx[["game_id", "precip_mm"]], on="game_id", how="left")
        g["precip"] = np.where(g["dome"] == 1, 0, g["precip_mm"].fillna(0))
    else:
        g["precip"] = 0.0
    g["has_ratings"] = g["home_off_pass_epa"].notna() & g["away_off_pass_epa"].notna()
    return g
