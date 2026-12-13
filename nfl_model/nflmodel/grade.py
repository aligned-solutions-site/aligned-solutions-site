"""Grades the pick log after games finish and measures REAL closing-line value (CLV).

Game picks: closing lines come from nflverse (published after kickoff). CLV for a pick =
    (chance our exact bet wins according to the CLOSING market, vig removed) - (break-even of the price we got).
Positive CLV over hundreds of bets is the best evidence a bettor has an edge.

Prop picks: the "closing" price is the LAST snapshot you logged before kickoff (run run_weekly.py again on
game day, e.g. Sunday morning, to capture it). CLV is only computed when that later snapshot has the same line.
"""
import numpy as np
import pandas as pd

from . import data
from .margin_dist import fit_dists
from .odds_math import implied_prob, no_vig_pair
from .weekly import LOG, kickoff


def run():
    if not LOG.exists():
        print("No pick log yet. Run run_weekly.py first.")
        return
    lg = pd.read_csv(LOG)
    sched = data.schedules(refresh=True).set_index("game_id")
    season = data.current_season()
    mdist, tdist = fit_dists(sched.reset_index(), season + 1)
    ps = data.player_stats([season], refresh=True)
    ps = ps.assign(td_count=ps["rushing_tds"].fillna(0) + ps["receiving_tds"].fillna(0))
    ps = ps.assign(anytime_td=(ps["td_count"] > 0).astype(float))
    pbp = data.pbp([season], refresh=True)
    tdp = pbp[pbp["touchdown"].eq(1) & pbp["td_player_id"].notna() & ~pbp["two_point_attempt"].eq(1)]
    first = tdp.groupby("game_id")["td_player_id"].first()
    ps = ps.assign(first_td=(ps["player_id"] == ps["game_id"].map(first)).astype(float))
    ps = ps.set_index(["game_id", "player_id"])
    lg["logged_ts"] = pd.to_datetime(lg["logged_at"], utc=True)
    n_new = 0
    for i, r in lg.iterrows():
        if pd.notna(r.get("won")) or r["game_id"] not in sched.index:
            continue
        s = sched.loc[r["game_id"]]
        if pd.isna(s["result"]):
            continue
        n_new += 1
        if r["kind"] == "game":
            res, tot = s["result"], s["total"]
            if r["market"] == "spread":
                L = r["spread_line"]
                home = r["side"] == "home"
                won = None if res == L else float((res > L) == home)
                p_over, p_push = mdist.prob_over(s["spread_line"], L)
                p_home = p_over / (1 - p_push)
                fair_close = p_home if home else 1 - p_home
            elif r["market"] == "moneyline":
                won = None if res == 0 else float((res > 0) == (r["side"] == "home"))
                fh, fa = no_vig_pair(s["home_moneyline"], s["away_moneyline"])
                fair_close = fh if r["side"] == "home" else fa
            else:
                T = r["total_line"]
                won = None if tot == T else float((tot > T) == (r["side"] == "over"))
                p_o, p_push = tdist.prob_over(s["total_line"], T)
                p_o = p_o / (1 - p_push)
                fair_close = p_o if r["side"] == "over" else 1 - p_o
            lg.at[i, "won"] = won if won is not None else np.nan
            lg.at[i, "clv"] = fair_close - implied_prob(r["odds"])
        else:
            key = (r["game_id"], r["player_id"])
            if key not in ps.index:
                continue  # no stat line: treated as did-not-play, prop void (books void props for inactive players)
            act = float(ps.loc[key, r["stat"]])
            line = r["total_line"]
            over = act > line
            lg.at[i, "won"] = float(over == (r["side"] == "over")) if act != line else np.nan
            ko = kickoff({"gameday": s["gameday"], "gametime": s["gametime"]}).tz_convert("UTC")
            later = lg[(lg["kind"] == "prop") & (lg["game_id"] == r["game_id"]) & (lg["player_id"] == r["player_id"])
                       & (lg["stat"] == r["stat"]) & (lg["logged_ts"] < ko)
                       & (lg["logged_ts"] > r["logged_ts"] + pd.Timedelta(hours=1))]
            if len(later):
                last_ts = later["logged_ts"].max()
                snap = later[later["logged_ts"] == last_ts]
                if (snap["total_line"] == line).all() and len(snap) == 2:
                    o = snap[snap["side"] == "over"]["odds"].iloc[0]
                    u = snap[snap["side"] == "under"]["odds"].iloc[0]
                    fo, fu = no_vig_pair(o, u)
                    lg.at[i, "clv"] = (fo if r["side"] == "over" else fu) - implied_prob(r["odds"])
    lg.drop(columns=["logged_ts"]).to_csv(LOG, index=False)
    f = lg[lg["flag"].astype(bool) & lg["clv"].notna()]
    for kind in ["game", "prop"]:
        k = f[f["kind"] == kind].drop_duplicates(["game_id", "pick"], keep="first")
        if len(k):
            print(f"{kind}s: {len(k)} graded flagged picks | avg CLV {k['clv'].mean()*100:+.2f} pts | "
                  f"win rate {k['won'].mean():.1%}  (need 300+ with CLV > 0 to call it an edge)")
    print(f"Graded {n_new} rows. Log: {LOG}")
