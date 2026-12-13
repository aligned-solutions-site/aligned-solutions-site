"""Walk-forward backtest for Model 2 (player props), 2019-2025.

Free data has NO historical prop lines, so we cannot measure ROI or closing-line value for props here.
What we CAN measure honestly:
  * Calibration against a PROXY line: for each player-game we set the line a simple book would hang:
    the player's own recent median for that stat (rounded to x.5), using only past games.
    If the model says 60% over that line, about 60% should go over.
  * Brier score vs a coin flip (0.25) and vs a naive baseline (how often the player went over that
    same line in his recent games).
  * "Most passing yards in the game" (QB vs QB from the same simulation) - Brier vs 50/50.
Real posted prop lines are logged every week by run_weekly.py, so true ROI/CLV for props builds up over time.
"""
import numpy as np
import pandas as pd

from . import data, evaluate as E, props as P
from .config import BACKTEST_SEASONS, FIRST_PBP_SEASON, N_SIMS_BACKTEST, OUTPUT
from .injuries import norm_name
from .margin_dist import fit_dists
from .ratings import week_index
from .weekly import game_seed

STATS = {"passing_yards": ("QB", None), "rushing_yards": (None, "carries"), "receiving_yards": (None, "targets"),
         "receptions": (None, "targets"), "anytime_td": (None, None), "td_count": (None, None), "first_td": (None, None)}
SCORING = {"anytime_td", "td_count", "first_td"}
FIXED_LINE = {"anytime_td": 0.5, "td_count": 1.5, "first_td": 0.5}   # scoring props: yes/no, and 2+ TDs


def proxy_line(hist_vals):
    if len(hist_vals) < 3:
        return None
    return float(np.floor(np.median(hist_vals)) + 0.5)


def run(game_preds, seasons=BACKTEST_SEASONS, n_sims=N_SIMS_BACKTEST, max_games=None):
    sched = data.schedules()
    seasons_all = list(range(FIRST_PBP_SEASON, max(seasons) + 1))
    pbp = data.pbp(seasons_all)
    pw = P.player_weeks(data.player_stats(seasons_all), pbp)
    pw["td_count"] = pw["rushing_tds"] + pw["receiving_tds"]
    pw["anytime_td"] = (pw["td_count"] > 0).astype(float)
    # first TD scorer of each game, straight from play order in play-by-play
    tdp = pbp[pbp["touchdown"].eq(1) & pbp["td_player_id"].notna() & ~pbp["two_point_attempt"].eq(1)]
    first = tdp.groupby("game_id")["td_player_id"].first()
    pw["first_td"] = (pw["player_id"] == pw["game_id"].map(first)).astype(float)
    tw = P.team_weeks(pw, sched)
    inj = data.injuries(seasons_all)
    rost = data.rosters_weekly(seasons_all)
    rost = rost[rost["status"] == "ACT"]
    # who actually took offensive snaps (a player who played but did nothing still counts: his over LOSES)
    snaps = data.snap_counts(seasons_all)
    snaps = snaps[snaps["offense_snaps"] > 0]
    played = set(zip(snaps["game_id"], snaps["team"], snaps["player"].map(norm_name)))
    stat_cols = ["passing_yards", "rushing_yards", "receiving_yards", "receptions", "anytime_td", "td_count",
                 "first_td", "attempts"]
    rows, mpy = [], []
    for season in seasons:
        lp = P.LeagueParams().fit(pw, tw, pbp, sched, season)
        mdist, tdist = fit_dists(sched, season)
        gs = game_preds[game_preds["season"] == season].drop_duplicates("game_id")
        if max_games:
            gs = gs.head(max_games)
        for week, wk_games in gs.groupby("week"):
            cut = week_index(season, week)
            recent = P.recency(pw, cut, season, "player_id")
            dfac = P.defense_factors(recent)
            out_ids = set(inj[(inj["season"] == season) & (inj["week"] == week)
                              & inj["report_status"].isin(["Out", "Doubtful"])]["gsis_id"])
            rw = rost[(rost["season"] == season) & (rost["week"] == week)]
            for _, g in wk_games.iterrows():
                srow = sched[sched["game_id"] == g["game_id"]].iloc[0]
                ctx = {"home_team": g["home_team"], "away_team": g["away_team"], "final_margin": g["final_margin"],
                       "final_total": g["final_total"], "total_line": g["total_line"],
                       "wind": 0 if srow["roof"] in ("dome", "closed") else (srow["wind"] or 0)}
                for side in ["home", "away"]:
                    team = g[f"{side}_team"]
                    ctx[f"{side}_profiles"] = P.player_profiles(recent, team, lp, out_ids, srow[f"{side}_qb_id"],
                                                                 rw[rw["team"] == team]["gsis_id"].tolist())
                    ctx[f"{side}_volume"] = P.team_volume(tw, team, cut, season)
                    ctx[f"{side}_def"] = dfac
                sims = P.simulate_game(ctx, lp, mdist, tdist, n=n_sims, seed=game_seed(g["game_id"]))
                actual = pw[pw["game_id"] == g["game_id"]].set_index("player_id")
                # add zero rows for players who were on the field but recorded no stats
                for side in ["home", "away"]:
                    prof = ctx[f"{side}_profiles"]
                    if prof is None or prof.empty:
                        continue
                    for pid, pr in prof.iterrows():
                        if pid not in actual.index and (g["game_id"], g[f"{side}_team"],
                                                         norm_name(pr["player_display_name"])) in played:
                            actual.loc[pid, stat_cols] = 0.0
                            actual.loc[pid, "player_display_name"] = pr["player_display_name"]
                for pid, st in sims.items():
                    if pid == "meta" or pid not in actual.index:
                        continue  # props are void if the player does not play
                    hist = recent[recent["player_id"] == pid].sort_values("widx", ascending=False).head(8)
                    for stat, arr in st.items():
                        if stat not in STATS:
                            continue
                        if stat == "passing_yards" and actual.loc[pid, "attempts"] < 10:
                            continue
                        if stat in ("rushing_yards",) and np.mean(st.get("carries", np.zeros(1))) < 5:
                            continue
                        if stat in ("receiving_yards", "receptions") and np.mean(st.get("receptions", np.zeros(1))) < 1.5:
                            continue
                        line = FIXED_LINE[stat] if stat in SCORING else proxy_line(hist[stat].values)
                        if line is None:
                            continue
                        p_over = float(np.mean(arr > line)) if stat in SCORING else P.prob_over(arr, line)[0]
                        act = float(actual.loc[pid, stat])
                        if stat in SCORING:   # player's own recent rate, shrunk toward the league-wide rate
                            base = float((recent[stat] > line).mean())
                            naive = (np.sum(hist[stat].values > line) + 4 * base) / (len(hist) + 4)
                        else:                 # player's own recent rate, shrunk toward 50%
                            naive = (np.sum(hist[stat].values > line) + 2) / (len(hist) + 4)
                        rows.append({"season": season, "week": week, "game_id": g["game_id"], "gameday": g["gameday"],
                                     "player_id": pid, "player": actual.loc[pid, "player_display_name"], "stat": stat,
                                     "line": line, "p_over": p_over, "naive_over": naive, "actual": act,
                                     "over": float(act > line), "sim_mean": float(np.mean(arr))})
                # most passing yards in the game: home QB vs away QB, same simulations
                qbs = {s_: ctx[f"{s_}_profiles"] for s_ in ["home", "away"]}
                ids = {s_: (q.index[q["position"] == "QB"][0] if q is not None and len(q) and (q["position"] == "QB").any() else None)
                       for s_, q in qbs.items()}
                if all(ids.values()) and all(i in sims and "passing_yards" in sims[i] for i in ids.values()) \
                        and all(i in actual.index for i in ids.values()):
                    p_home = float(np.mean(sims[ids["home"]]["passing_yards"] > sims[ids["away"]]["passing_yards"]))
                    a = float(actual.loc[ids["home"], "passing_yards"] > actual.loc[ids["away"], "passing_yards"])
                    mpy.append({"season": season, "game_id": g["game_id"], "p_home_more": p_home, "home_more": a})
        print(f"  props backtest {season}: {sum(r['season'] == season for r in rows)} player-props graded", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT / "backtest_prop_projections.csv", index=False)
    return evaluate(df, pd.DataFrame(mpy))


def evaluate(df, mpy):
    # one side per prop: the side the model prefers
    side_p = np.where(df["p_over"] >= 0.5, df["p_over"], 1 - df["p_over"])
    side_won = np.where(df["p_over"] >= 0.5, df["over"], 1 - df["over"])
    sides = df.assign(model_prob=side_p, won=side_won)
    yard = sides[~sides["stat"].isin(SCORING)]
    calib = E.calibration_table(yard)
    E.calibration_chart(calib, OUTPUT / "calibration_props.png",
                        "Yardage/reception props vs proxy lines, 2019-2025")
    # scoring props judged on their own. Both YES and NO sides are graded so long-shot YES prices are covered.
    sc = df[df["stat"].isin(SCORING)]
    both = pd.concat([sc.assign(model_prob=sc["p_over"], won=sc["over"]),
                      sc.assign(model_prob=1 - sc["p_over"], won=1 - sc["over"])])
    calib_sc = scoring_calibration(both)
    by_stat = []
    for stat, g in df.groupby("stat"):
        by_stat.append({"stat": stat, "props": len(g),
                        "model_brier": float(np.mean((g["p_over"] - g["over"]) ** 2)),
                        "naive_brier": float(np.mean((g["naive_over"] - g["over"]) ** 2)),
                        "coin_brier": float(np.mean((0.5 - g["over"]) ** 2)) if stat not in SCORING else np.nan,
                        "avg_model_p_over": g["p_over"].mean(), "actual_over_rate": g["over"].mean()})
    mp = {}
    if len(mpy):
        mp = {"games": len(mpy), "model_brier": float(np.mean((mpy["p_home_more"] - mpy["home_more"]) ** 2)),
              "coin_brier": 0.25,
              "hit_rate_when_model_60plus": float(mpy.loc[(mpy["p_home_more"] - 0.5).abs() >= 0.1].pipe(
                  lambda d: ((d["p_home_more"] > 0.5) == (d["home_more"] == 1)).mean()))}
    return {"calibration": calib, "calibration_scoring": calib_sc, "by_stat": pd.DataFrame(by_stat),
            "most_pass_yds": mp, "n": len(df)}


SCORING_BUCKETS = [(0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.35), (0.35, 0.50), (0.50, 0.65), (0.65, 0.80),
                   (0.80, 0.90), (0.90, 1.01)]


def scoring_calibration(both):
    """Scoring props are mostly long shots (a 15% first-TD price), so they get finer probability bands.
    Same rule: proven = 100+ props and actual within 3 points of predicted."""
    rows = []
    for lo, hi in SCORING_BUCKETS:
        b = both[(both["model_prob"] >= lo) & (both["model_prob"] < hi)]
        n = len(b)
        pred, act = (b["model_prob"].mean(), b["won"].mean()) if n else (np.nan, np.nan)
        rows.append({"bucket": f"{lo*100:.0f}-{min(hi,1)*100:.0f}%", "lo": lo, "hi": hi, "bets": n,
                     "predicted": pred, "actual": act, "proven": bool(n >= 100 and abs(act - pred) <= 0.03)})
    return pd.DataFrame(rows)
