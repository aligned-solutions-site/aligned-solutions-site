"""The weekly run: refresh data -> price every upcoming game and prop -> apply the gates -> write the report."""
import datetime as dt
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import data, evaluate as E, game_model as G, odds_api, props as P, weather
from .config import CALIB_BUCKETS, CLV_MIN_BETS, N_SIMS, OUTPUT
from .features import MARGIN_FEATURES, TOTAL_FEATURES, add_weather_features, build_game_table
from .injuries import norm_name
from .margin_dist import fit_dists
from .odds_math import implied_prob, no_vig_pair
from .ratings import week_index

ET = ZoneInfo("America/New_York")
LOG = OUTPUT / "pick_log.csv"


def kickoff(r):
    return pd.Timestamp(f"{r['gameday']} {r['gametime'] or '13:00'}").tz_localize(ET)


def upcoming_games(sched, season, week=None, now=None):
    now = now or pd.Timestamp.now(tz=ET)
    s = sched[(sched["season"] == season) & sched["result"].isna()].copy()
    s["kickoff"] = s.apply(kickoff, axis=1)
    s = s[s["kickoff"] > now]
    if s.empty:
        return s, None
    wk = week if week is not None else int(s["week"].min())
    return s[s["week"] == wk], wk


def load_backtest():
    path = OUTPUT / "backtest_results.json"
    if not path.exists():
        raise SystemExit("No backtest found. Run:  python run_backtest.py   (once, ~10 minutes) before the weekly run.")
    return json.loads(path.read_text())


def live_clv_gate(kind):
    if not LOG.exists():
        return {"bets": 0, "clv": None, "edge_found": False}
    lg = pd.read_csv(LOG)
    lg = lg[(lg["kind"] == kind) & lg["flag"].astype(bool) & lg["clv"].notna()].drop_duplicates(
        ["game_id", "pick", "stat"] if "stat" in lg else ["game_id", "pick"], keep="first")
    n = len(lg)
    clv = float(lg["clv"].mean()) if n else None
    return {"bets": n, "clv": clv, "edge_found": bool(n >= CLV_MIN_BETS and clv is not None and clv > 0)}


def run(week=None, refresh=True, n_sims=N_SIMS, now=None):
    season = data.current_season()
    print(f"1/6  Refreshing nflverse data for {season} ...")
    sched = data.schedules(refresh=refresh)
    target, week = upcoming_games(sched, season, week, now)
    if target is None or target.empty:
        raise SystemExit("No upcoming games found (season over?).")
    print(f"     Week {week}: {len(target)} games not yet kicked off.")
    inj_all = data.injuries([season], refresh=refresh)
    inj_wk = inj_all[inj_all["week"] == week]
    inj_note = "" if len(inj_wk) else f"Injury report for week {week} not published yet; using none."
    depth = data.depth_charts(season, refresh=refresh)

    print("2/6  Building team ratings, QB values and injury features (about a minute) ...")
    g = build_game_table(refresh=False, upcoming_inj=inj_wk, upcoming_depth=depth, target_ids=target["game_id"])
    tg = g[g["game_id"].isin(target["game_id"])].copy()

    print("3/6  Getting market lines and weather ...")
    key, book = odds_api.api_key(), odds_api.preferred_book()
    line_source = "nflverse schedule (current consensus line; no Odds API key found)"
    events = pd.DataFrame()
    if key:
        try:
            events = odds_api.fetch_game_odds(key, book)
            cols = ["spread_line", "total_line", "home_moneyline", "away_moneyline", "home_spread_odds",
                    "away_spread_odds", "over_odds", "under_odds"]
            m = tg[["home_team", "away_team"]].merge(events, on=["home_team", "away_team"], how="left")
            for c in cols:
                if c in m:
                    tg[c] = np.where(m[c].notna().values, m[c].values, tg[c].values)
            line_source = f"The Odds API ({book}, live)"
        except Exception as e:
            line_source = f"nflverse schedule (Odds API failed: {str(e)[:80]})"
    wx_rows = []
    for i, r in tg.iterrows():
        w = weather.forecast_for_game(r["home_team"], r["gameday"], r["gametime"], r["roof"])
        wx_rows.append({"game_id": r["game_id"], **w})
        if "wind_mph" in w:
            tg.at[i, "wind"], tg.at[i, "temp"] = w["wind_mph"], w["temp_f"]
            if r["dome"] == 0:
                tg.at[i, "precip"] = w.get("precip_mm", 0.0) if g["precip"].abs().sum() > 0 else 0.0
    tg = add_weather_features(tg)
    wx = pd.DataFrame(wx_rows)

    print("4/6  Pricing games (Model 1) ...")
    done = g[g["result"].notna() & g["has_ratings"]]
    mm, mt = G._fit(done, MARGIN_FEATURES, "result"), G._fit(done, TOTAL_FEATURES, "total")
    oos = G.walk_forward_raw(g)
    past = oos[oos["result"].notna() & oos["spread_line"].notna()]
    w_m = G.fit_blend_weight(past["model_margin"], past["spread_line"], past["result"])
    w_t = G.fit_blend_weight(past["model_total"], past["total_line"], past["total"])
    tg["model_margin"] = mm.predict(tg[MARGIN_FEATURES].fillna(0).values)
    tg["model_total"] = mt.predict(tg[TOTAL_FEATURES].fillna(0).values)
    tg["final_margin"] = w_m * tg["model_margin"] + (1 - w_m) * tg["spread_line"]
    tg["final_total"] = w_t * tg["model_total"] + (1 - w_t) * tg["total_line"]
    mdist, tdist = fit_dists(sched, season + 1)
    priced = G.price_games(tg, mdist, tdist)
    bt = load_backtest()
    calib_g = pd.DataFrame(bt["games"]["calibration"])
    priced = E.apply_flags(priced, calib_g)
    gate_live = live_clv_gate("game")
    games_edge = bt["games"]["gate2"]["edge_found"] or gate_live["edge_found"]
    if not games_edge:
        priced["strong"] = False

    print(f"5/6  Simulating player props ({n_sims:,} sims per game) ...")
    props_rows, mpy_rows, missing_lines = [], [], []
    pbp = data.pbp(range(season - 1, season + 1))
    pw = P.player_weeks(data.player_stats(range(season - 1, season + 1)), pbp)
    tw = P.team_weeks(pw, sched)
    lp = P.LeagueParams().fit(pw, tw, data.pbp(range(season - 3, season + 1)), sched, season + 1)
    cut = week_index(season, week)
    recent = P.recency(pw, cut, season, "player_id")
    dfac = P.defense_factors(recent)
    rost = data.rosters_weekly([season], refresh=refresh)
    rost = rost[(rost["week"] == rost["week"].max()) & (rost["status"] == "ACT")]
    out_ids = set(inj_wk[inj_wk["report_status"].isin(["Out", "Doubtful"])]["gsis_id"])
    prop_lines_all = pd.DataFrame()
    for _, r in tg.iterrows():
        ctx = {"home_team": r["home_team"], "away_team": r["away_team"], "final_margin": r["final_margin"],
               "final_total": r["final_total"], "total_line": r["total_line"],
               "wind": 0 if r["dome"] == 1 else (r["wind"] if pd.notna(r["wind"]) else 0)}
        for side in ["home", "away"]:
            team = r[f"{side}_team"]
            ctx[f"{side}_profiles"] = P.player_profiles(recent, team, lp, out_ids, r[f"{side}_qb_id"],
                                                        rost[rost["team"] == team]["gsis_id"].tolist())
            ctx[f"{side}_volume"] = P.team_volume(tw, team, cut, season)
            ctx[f"{side}_def"] = dfac
        sims = P.simulate_game(ctx, lp, mdist, tdist, n=n_sims, seed=int(cut))
        lines = pd.DataFrame()
        if key and len(events):
            ev = events[(events["home_team"] == r["home_team"]) & (events["away_team"] == r["away_team"])]
            if len(ev):
                try:
                    lines = odds_api.fetch_props(key, ev.iloc[0]["event_id"], book)
                except Exception as e:
                    print(f"     props unavailable for {r['away_team']}@{r['home_team']}: {str(e)[:60]}")
        names = {}
        for side in ["home", "away"]:
            pr = ctx[f"{side}_profiles"]
            if pr is not None and len(pr):
                for pid, x in pr.iterrows():
                    names[pid] = (x["player_display_name"], x["position"], r[f"{side}_team"])
        for pid, st in sims.items():
            if pid == "meta" or pid not in names:
                continue
            nm, pos, team = names[pid]
            for stat, arr in st.items():
                if stat not in ("passing_yards", "rushing_yards", "receiving_yards", "receptions", "anytime_td"):
                    continue
                if stat != "anytime_td" and np.mean(arr) < (1.5 if stat == "receptions" else 15):
                    continue
                if stat == "anytime_td" and np.mean(arr) < 0.08:
                    continue
                base = {"game_id": r["game_id"], "gameday": r["gameday"], "game": f"{r['away_team']} @ {r['home_team']}",
                        "player_id": pid, "player": nm, "pos": pos, "team": team, "stat": stat,
                        "proj_mean": float(np.mean(arr)), "proj_median": float(np.median(arr)),
                        "p10": float(np.percentile(arr, 10)), "p90": float(np.percentile(arr, 90))}
                ln = lines[(lines["player_key"] == norm_name(nm)) & (lines["stat"] == stat)] if len(lines) else lines
                if not len(ln):
                    missing_lines.append({**base, "reason": "no posted line" if key else "no Odds API key"})
                    continue
                ln = ln.iloc[0]
                p_over, p_push = P.prob_over(arr, ln["line"])
                p_over_c = p_over / (1 - p_push) if p_push < 1 else 0.5
                fair_o, fair_u = (no_vig_pair(ln["over_odds"], ln["under_odds"]) if pd.notna(ln.get("under_odds"))
                                  else (np.nan, np.nan))
                for side, p, odds, fair in [("over", p_over_c, ln.get("over_odds"), fair_o),
                                            ("under", 1 - p_over_c, ln.get("under_odds"), fair_u)]:
                    if odds is None or pd.isna(odds):
                        continue
                    label = ("Yes" if side == "over" else "No") if stat == "anytime_td" else f"{side.title()} {ln['line']:g}"
                    props_rows.append({**base, "line": ln["line"], "side": side, "pick": f"{nm} {stat} {label}",
                                       "model_prob": p, "odds": odds, "breakeven": float(implied_prob(odds)),
                                       "fair_prob": fair, "book": ln["book"]})
        # most passing yards in this game (same simulations)
        qbs = [pid for pid in sims if pid != "meta" and pid in names and names[pid][1] == "QB" and "passing_yards" in sims[pid]]
        if len(qbs) == 2:
            a, b = qbs
            pa = float(np.mean(sims[a]["passing_yards"] > sims[b]["passing_yards"]))
            mpy_rows.append({"game": f"{r['away_team']} @ {r['home_team']}", "qb_a": names[a][0], "qb_b": names[b][0],
                             "p_a_more": pa, "p_b_more": 1 - pa})
    props = pd.DataFrame(props_rows)
    calib_p = pd.DataFrame(bt["props"]["calibration"])
    props_gate = live_clv_gate("prop")
    if len(props):
        props["edge"] = props["model_prob"] - props["breakeven"]
        props = E.apply_flags(props, calib_p)
        if not props_gate["edge_found"]:
            props["strong"] = False

    print("6/6  Writing report and pick log ...")
    from .report import weekly_html
    status = {"season": season, "week": week, "line_source": line_source, "inj_note": inj_note,
              "games_edge": games_edge, "games_gate2": bt["games"]["gate2"], "games_gate_live": gate_live,
              "props_gate_live": props_gate, "w_margin": w_m, "w_total": w_t,
              "generated": dt.datetime.now(ET).strftime("%Y-%m-%d %H:%M ET"), "n_sims": n_sims}
    projections = pd.DataFrame(missing_lines)
    html_path = OUTPUT / f"week_{season}_{week:02d}.html"
    html_path.write_text(weekly_html(status, priced, props, pd.DataFrame(mpy_rows), projections, wx, tg, bt))
    priced.to_csv(OUTPUT / f"week_{season}_{week:02d}_games.csv", index=False)
    if len(props):
        props.to_csv(OUTPUT / f"week_{season}_{week:02d}_props.csv", index=False)
    projections.to_csv(OUTPUT / f"week_{season}_{week:02d}_prop_projections.csv", index=False)
    log_picks(priced, props, status)
    print_summary(status, priced, props, projections)
    return html_path


def log_picks(priced, props, status):
    ts = dt.datetime.now(ET).isoformat(timespec="minutes")
    g = priced.assign(kind="game", stat=priced["market"], logged_at=ts)[
        ["logged_at", "kind", "game_id", "gameday", "market", "stat", "side", "pick", "spread_line", "total_line",
         "odds", "model_prob", "breakeven", "edge", "flag"]]
    frames = [g]
    if len(props):
        frames.append(props.assign(kind="prop", market="prop", logged_at=ts, spread_line=np.nan, total_line=props["line"])[
            ["logged_at", "kind", "game_id", "gameday", "market", "stat", "side", "pick", "spread_line", "total_line",
             "odds", "model_prob", "breakeven", "edge", "flag", "player_id"]])
    new = pd.concat(frames, ignore_index=True)
    new["clv"], new["won"] = np.nan, np.nan
    old = pd.read_csv(LOG) if LOG.exists() else None
    (new if old is None else pd.concat([old, new], ignore_index=True)).to_csv(LOG, index=False)


def print_summary(status, priced, props, projections):
    bar = "=" * 78
    print(bar)
    print(f" NFL MODEL  |  {status['season']} week {status['week']}  |  lines: {status['line_source']}")
    print(bar)
    if not status["games_edge"]:
        print(" GAMES: NO EDGE FOUND in validation -> showing LEANS ONLY (not bets).")
    f = priced[priced["flag"]].sort_values("edge", ascending=False)
    tag = "BET" if status["games_edge"] else "LEAN"
    if f.empty:
        print(" No game sides meet edge >= +3 pts and prob >= 55%.")
    for _, r in f.iterrows():
        star = "  *STRONG*" if r["strong"] else ""
        print(f"  [{tag}] {r['pick']:<22} {r['odds']:+5.0f}  model {r['model_prob']:.1%}  break-even "
              f"{r['breakeven']:.1%}  edge {r['edge']*100:+.1f} pts{star}")
    print("-" * 78)
    if len(props):
        fp = props[props["flag"]].sort_values("edge", ascending=False)
        print(f" PROPS: {len(fp)} sides meet the rules -> LEANS ONLY until 300+ logged props show positive CLV.")
        for _, r in fp.head(15).iterrows():
            print(f"  [LEAN] {r['pick']:<44} {r['odds']:+5.0f}  model {r['model_prob']:.1%}  edge {r['edge']*100:+.1f}")
    else:
        print(f" PROPS: no posted prop lines ({'add your Odds API key to .env' if 'nflverse' in status['line_source'] else 'none returned'}).")
        print(f"        {len(projections)} player projections written instead (no lines were guessed).")
    print(bar)
