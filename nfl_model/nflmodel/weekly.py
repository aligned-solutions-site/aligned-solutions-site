"""The weekly run: refresh data -> price every upcoming game and prop -> apply gates and data checks
-> write the weekly page (HTML), the CSV (sorted by edge) and the pick log."""
import base64
import datetime as dt
import hashlib
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import data, evaluate as E, game_model as G, odds_api, props as P, weather
from .config import CLV_MIN_BETS, N_SIMS, OUTPUT
from .features import MARGIN_FEATURES, TOTAL_FEATURES, add_weather_features, build_game_table
from .injuries import latest_share_table, norm_name
from .margin_dist import fit_dists
from .odds_math import implied_prob, no_vig_pair, profit_per_unit
from .ratings import week_index

ET = ZoneInfo("America/New_York")
LOG = OUTPUT / "pick_log.csv"
PARLAY_SIMS = 10_000         # all simulations are shipped to the page for the parlay builder
KELLY_FRACTION, SINGLE_CAP, PARLAY_CAP = 0.25, 0.02, 0.01


def game_seed(game_id):
    """Each game gets its own random stream, so legs from DIFFERENT games are independent in the parlay builder."""
    return int(hashlib.md5(str(game_id).encode()).hexdigest()[:8], 16)


def kickoff(r):
    return pd.Timestamp(f"{r['gameday']} {r['gametime'] or '13:00'}").tz_localize(ET)


def slot_of(ts):
    if ts.hour >= 19:
        return "Prime time"
    if ts.weekday() == 6 and ts.hour == 13:
        return "1pm ET"
    if ts.weekday() == 6 and ts.hour == 16:
        return "4pm ET"
    return "Other windows"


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
    lg = lg[(lg["kind"] == kind) & lg["flag"].astype(bool) & lg["clv"].notna()].drop_duplicates(["game_id", "pick"])
    n = len(lg)
    clv = float(lg["clv"].mean()) if n else None
    return {"bets": n, "clv": clv, "edge_found": bool(n >= CLV_MIN_BETS and clv is not None and clv > 0)}


def kelly(p, odds, cap):
    """Quarter-Kelly stake as a fraction of bankroll, capped."""
    b = float(profit_per_unit(odds))
    full = (b * p - (1 - p)) / b
    return float(min(max(full * KELLY_FRACTION, 0.0), cap)), float(full)


def bits(mask):
    return base64.b64encode(np.packbits(np.asarray(mask[:PARLAY_SIMS], dtype=bool)).tobytes()).decode()


# ------------------------------------------------------------------ plain-English drivers
def _team(x, home, away):
    return home if x > 0 else away


def margin_drivers(pipe, row):
    sc, rg = pipe.named_steps["standardscaler"], pipe.named_steps["ridgecv"]
    x = row[MARGIN_FEATURES].fillna(0).values.astype(float)
    contrib = rg.coef_ * (x - sc.mean_) / sc.scale_
    h, a = row["home_team"], row["away_team"]
    out = []
    for f, c, v in zip(MARGIN_FEATURES, contrib, x):
        t = _team(c, h, a)
        txt = {
            "d_pass_epa": f"Passing matchup (offense vs that defense, opponent-adjusted EPA) favors {t}",
            "d_rush_epa": f"Running matchup favors {t}",
            "d_pass_sr": f"Pass success-rate matchup favors {t}",
            "d_rush_sr": f"Run success-rate matchup favors {t}",
            "d_qb": f"Starting QB vs the QBs each rating was built on favors {t}",
            "d_inj_ol": f"Offensive-line injuries hurt {a if c > 0 else h} more",
            "d_inj_wr": f"Top-2 WR injuries hurt {a if c > 0 else h} more",
            "d_inj_edge": f"Edge-rusher injuries hurt {a if c > 0 else h} more",
            "d_inj_cb": f"Cornerback injuries hurt {a if c > 0 else h} more",
            "rest_diff": f"Rest: {h if v > 0 else a} has {abs(v):.0f} more days",
            "travel_kmi": f"{a} travels {v * 1000:,.0f} miles",
            "tz_shift": f"{a} crosses {v:.0f} time zone(s)",
            "home_field": f"Home field ({h})" if v else "Neutral site",
            "div_game": "Division game (familiar opponents, closer games)",
        }[f]
        out.append((abs(c), f"{txt} ({c:+.1f} pts to {h}'s margin)"))
    out.sort(reverse=True)
    return [t for _, t in out[:3]]


def total_drivers(pipe, row):
    sc, rg = pipe.named_steps["standardscaler"], pipe.named_steps["ridgecv"]
    x = row[TOTAL_FEATURES].fillna(0).values.astype(float)
    contrib = rg.coef_ * (x - sc.mean_) / sc.scale_
    names = {"s_pass_epa": "Combined passing matchups", "s_rush_epa": "Combined running matchups",
             "s_pass_sr": "Combined pass success rates", "s_rush_sr": "Combined run success rates",
             "s_qb": "Both starting QBs vs team baselines", "s_plays": "Pace (combined plays per game)",
             "s_inj_ol": "Offensive-line injuries", "s_inj_wr": "WR injuries", "s_inj_edge": "Edge-rusher injuries",
             "s_inj_cb": "Cornerback injuries", "dome": "Dome / closed roof", "turf": "Artificial turf",
             "wind_over": f"Wind {row.get('wind', 0) or 0:.0f} mph", "cold": f"Temperature {row.get('temp', 0) or 0:.0f}°F",
             "precip": "Precipitation"}
    out = [(abs(c), f"{names[f]} point to {'more' if c > 0 else 'fewer'} points ({c:+.1f})")
           for f, c in zip(TOTAL_FEATURES, contrib)]
    out.sort(reverse=True)
    return [t for _, t in out[:3]]


def injury_notes(inj_wk, snaps, season, week, team):
    """Out/Doubtful/Questionable players who play a real role (40%+ of snaps in prior games)."""
    if inj_wk is None or inj_wk.empty:
        return []
    tab = latest_share_table(snaps, season, week)
    t = inj_wk[(inj_wk["team"] == team) & inj_wk["report_status"].isin(["Out", "Doubtful", "Questionable"])].copy()
    t["key"] = t["full_name"].map(norm_name)
    t = t.merge(tab[tab["team"] == team][["key", "pct"]], on="key", how="left")
    t = t[t["pct"].fillna(0) >= 0.40].sort_values("pct", ascending=False)
    return [f"{r.full_name} ({r.position}) {r.report_status} — {r.pct:.0%} of snaps" for r in t.itertuples()]


# ------------------------------------------------------------------ main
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
    inj_ok = len(inj_wk) > 0
    depth = data.depth_charts(season, refresh=refresh)
    snaps = data.snap_counts([season - 1, season], refresh=refresh)

    print("2/6  Building team ratings, QB values and injury features (about a minute) ...")
    g = build_game_table(refresh=False, upcoming_inj=inj_wk, upcoming_depth=depth, target_ids=target["game_id"])
    tg = g[g["game_id"].isin(target["game_id"])].copy()
    tg = tg.merge(target[["game_id", "kickoff"]], on="game_id")

    print("3/6  Getting market lines and weather ...")
    key, book = odds_api.api_key(), odds_api.preferred_book()
    live = False
    line_source = "nflverse schedule consensus line (no Odds API key) — NOT a live sportsbook price"
    events = pd.DataFrame()
    if key:
        try:
            events = odds_api.fetch_game_odds(key, book)
            cols = ["spread_line", "total_line", "home_moneyline", "away_moneyline", "home_spread_odds",
                    "away_spread_odds", "over_odds", "under_odds"]
            m = tg[["home_team", "away_team"]].merge(events, on=["home_team", "away_team"], how="left")
            tg["live_line"] = m["spread_line"].notna().values
            for c in cols:
                if c in m:
                    tg[c] = np.where(m[c].notna().values, m[c].values, np.nan)
            live = True
            line_source = f"The Odds API — {book} (live)"
        except Exception as e:
            line_source = f"nflverse consensus line (Odds API failed: {str(e)[:80]}) — NOT a live price"
    if "live_line" not in tg:
        tg["live_line"] = False
    wx = {}
    for i, r in tg.iterrows():
        w = weather.forecast_for_game(r["home_team"], r["gameday"], r["gametime"], r["roof"])
        wx[r["game_id"]] = w
        if "wind_mph" in w:
            tg.at[i, "wind"], tg.at[i, "temp"] = w["wind_mph"], w["temp_f"]
            if r["dome"] == 0 and g["precip"].abs().sum() > 0:
                tg.at[i, "precip"] = w.get("precip_mm", 0.0)
    tg = add_weather_features(tg)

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
    priced = G.price_games(tg[tg["spread_line"].notna() | tg["total_line"].notna()], mdist, tdist)
    bt = load_backtest()
    calib_g, calib_p = pd.DataFrame(bt["games"]["calibration"]), pd.DataFrame(bt["props"]["calibration"])
    gate_live_g, gate_live_p = live_clv_gate("game"), live_clv_gate("prop")
    games_edge = bool(bt["games"]["gate2"]["edge_found"] or gate_live_g["edge_found"])
    props_edge = bool(gate_live_p["edge_found"])

    print(f"5/6  Simulating player props ({n_sims:,} sims per game) ...")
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

    games_payload, prop_rows, missing_props, mpy_rows, legs = [], [], [], [], {}
    for _, r in tg.sort_values("kickoff").iterrows():
        gid, h, a = r["game_id"], r["home_team"], r["away_team"]
        ctx = {"home_team": h, "away_team": a, "final_margin": r["final_margin"], "final_total": r["final_total"],
               "total_line": r["total_line"] if pd.notna(r["total_line"]) else 44.0,
               "wind": 0 if r["dome"] == 1 else (r["wind"] if pd.notna(r["wind"]) else 0)}
        profs = {}
        for side in ["home", "away"]:
            team = r[f"{side}_team"]
            profs[side] = P.player_profiles(recent, team, lp, out_ids, r[f"{side}_qb_id"],
                                            rost[rost["team"] == team]["gsis_id"].tolist())
            ctx[f"{side}_profiles"] = profs[side]
            ctx[f"{side}_volume"] = P.team_volume(tw, team, cut, season)
            ctx[f"{side}_def"] = dfac
        sims = P.simulate_game(ctx, lp, mdist, tdist, n=n_sims, seed=game_seed(gid))
        mar, tot = sims["meta"]["margin"], sims["meta"]["total"]

        # ---- data checks for this game
        w = wx.get(gid, {})
        outdoor = r["dome"] == 0
        warnings = []
        if not live:
            warnings.append("Line is nflverse consensus, not a live sportsbook price — TO VERIFY at your book")
        elif not r["live_line"]:
            warnings.append("Live odds not returned for this game — TO VERIFY")
        if not inj_ok:
            warnings.append(f"Week {week} injury report not published yet — TO VERIFY")
        wx_missing = outdoor and "wind_mph" not in w
        if wx_missing:
            warnings.append(f"Weather unavailable ({w.get('wx_note', 'no forecast')}) — totals TO VERIFY")
        qb_notes = []
        for side in ["home", "away"]:
            nm, db, val, base = r[f"{side}_qb_name"], r[f"{side}_qb_db"], r[f"{side}_qb_val"], r[f"{side}_qb_base"]
            db = 0 if pd.isna(db) else db
            qb_notes.append(f"{r[f'{side}_team']} QB {nm}: {val:+.3f} EPA/dropback "
                            f"({db:,.0f} weighted dropbacks) vs team baseline {base:+.3f}")
            if db < 100:
                warnings.append(f"{nm} has little NFL data — rated at backup-level prior")
        inj_notes = injury_notes(inj_wk, snaps, season, week, h) + injury_notes(inj_wk, snaps, season, week, a)
        qbq = inj_wk[(inj_wk["position"] == "QB") & inj_wk["team"].isin([h, a]) & (inj_wk["report_status"] == "Questionable")]
        for q in qbq.itertuples():
            warnings.append(f"QB {q.full_name} ({q.team}) Questionable — starter TO VERIFY")
        m_reasons, t_reasons = margin_drivers(mm, r), total_drivers(mt, r)

        # ---- game sides
        sides = []
        for _, s in priced[priced["game_id"] == gid].iterrows():
            mk = s["market"]
            leg_id = f"{gid}|{mk}|{s['side']}"
            to_verify = (not live) or (not r["live_line"]) or (not inj_ok) or (mk == "total" and wx_missing) or pd.isna(s["odds"])
            flag = bool(s["edge"] >= 0.03 and s["model_prob"] >= 0.55) if pd.notna(s["edge"]) else False
            band, proven = band_of(s["model_prob"], calib_g)
            strong = flag and s["edge"] >= 0.06 and s["model_prob"] >= 0.65 and proven and games_edge
            status = ("TO VERIFY" if to_verify else ("STRONG" if strong else ("BET" if games_edge else "LEAN"))) if flag else "PASS"
            if mk == "spread":
                L = s["spread_line"]
                win = mar > L if s["side"] == "home" else mar < L
                push = mar == L
                line = -L if s["side"] == "home" else L
            elif mk == "moneyline":
                win = mar > 0 if s["side"] == "home" else mar < 0
                push = mar == 0
                line = None
            else:
                T = s["total_line"]
                win = tot > T if s["side"] == "over" else tot < T
                push = tot == T
                line = T
            legs[leg_id] = {"game": gid, "label": f"{s['pick']} ({_odds(s['odds'])})", "odds": none_if_nan(s["odds"]),
                            "w": bits(win), "p": bits(push)}
            p_over_raw, p_push = (mdist.prob_over(r["final_margin"], s["spread_line"]) if mk == "spread" else
                                  mdist.prob_over(r["final_margin"], 0) if mk == "moneyline" else
                                  tdist.prob_over(r["final_total"], s["total_line"]))
            k, full = kelly(s["model_prob"], s["odds"], SINGLE_CAP) if pd.notna(s["odds"]) else (0.0, 0.0)
            sides.append({
                "leg": leg_id, "kind": "game", "market": mk, "pick": s["pick"], "line": line, "odds": none_if_nan(s["odds"]),
                "breakeven": none_if_nan(s["breakeven"]), "fair": none_if_nan(s["fair_prob"]), "model": s["model_prob"],
                "edge": none_if_nan(s["edge"]), "band": band, "proven": proven, "status": status,
                "kelly": k if status in ("BET", "STRONG") else 0.0, "kelly_if_valid": k, "kelly_full": full,
                "reasons": t_reasons if mk == "total" else m_reasons,
                "math": game_math(s, r, mk, w_m, w_t, p_over_raw, p_push, band, proven),
            })
        games_payload.append({
            "id": gid, "slot": slot_of(r["kickoff"]), "kickoff": r["kickoff"].strftime("%a %b %d, %-I:%M %p ET"),
            "away": a, "home": h, "div": bool(r["div_game"] == 1),
            "spread": none_if_nan(r["spread_line"]), "total": none_if_nan(r["total_line"]),
            "model_margin": float(r["model_margin"]), "final_margin": none_if_nan(r["final_margin"]),
            "model_total": float(r["model_total"]), "final_total": none_if_nan(r["final_total"]),
            "weather": w, "roof": r["roof"], "qb_notes": qb_notes, "inj_notes": inj_notes, "warnings": warnings,
            "sides": sides})

        # ---- props
        lines = pd.DataFrame()
        if live and len(events):
            ev = events[(events["home_team"] == h) & (events["away_team"] == a)]
            if len(ev):
                try:
                    lines = odds_api.fetch_props(key, ev.iloc[0]["event_id"], book)
                except Exception as e:
                    print(f"     props unavailable for {a}@{h}: {str(e)[:60]}")
        names = {}
        for side in ["home", "away"]:
            pr = profs[side]
            if pr is not None and len(pr):
                for pid, x in pr.iterrows():
                    names[pid] = (x["player_display_name"], x["position"], r[f"{side}_team"], x,
                                  a if side == "home" else h)
        for pid, st in sims.items():
            if pid == "meta" or pid not in names:
                continue
            nm, pos, team, prof, opp = names[pid]
            for stat, arr in st.items():
                if stat not in ("passing_yards", "rushing_yards", "receiving_yards", "receptions", "anytime_td"):
                    continue
                mean = float(np.mean(arr))
                if (stat == "anytime_td" and mean < 0.08) or (stat == "receptions" and mean < 1.5) or \
                        (stat.endswith("yards") and mean < 15):
                    continue
                base = {"game_id": gid, "game": f"{a} @ {h}", "slot": slot_of(r["kickoff"]), "div": bool(r["div_game"] == 1),
                        "player": nm, "pos": pos, "team": team, "stat": stat, "proj_mean": mean,
                        "proj_median": float(np.median(arr)), "p10": float(np.percentile(arr, 10)),
                        "p90": float(np.percentile(arr, 90))}
                ln = lines[(lines["player_key"] == norm_name(nm)) & (lines["stat"] == stat)] if len(lines) else lines
                if not len(ln):
                    missing_props.append({**base, "reason": "no posted line — skipped" if live else
                                          "no live odds (no Odds API key) — skipped"})
                    continue
                ln = ln.iloc[0]
                v = arr if stat == "anytime_td" else np.round(arr, 0)
                over_m, push_m = v > ln["line"], v == ln["line"]
                p_push = float(push_m.mean())
                p_over = float(over_m.mean()) / (1 - p_push) if p_push < 1 else 0.5
                fo, fu = (no_vig_pair(ln["over_odds"], ln["under_odds"])
                          if pd.notna(ln.get("under_odds")) and pd.notna(ln.get("over_odds")) else (np.nan, np.nan))
                reasons = prop_reasons(stat, prof, dfac, opp, r, team == h, lp)
                for side, p, odds, fair in [("over", p_over, ln.get("over_odds"), fo), ("under", 1 - p_over, ln.get("under_odds"), fu)]:
                    if odds is None or pd.isna(odds):
                        continue
                    label = ("Yes" if side == "over" else "No") if stat == "anytime_td" else f"{side.title()} {ln['line']:g}"
                    leg_id = f"{gid}|{pid}|{stat}|{side}"
                    win = over_m if side == "over" else (~over_m & ~push_m)
                    pick = f"{nm} {STAT_NAMES[stat]} {label}"
                    legs[leg_id] = {"game": gid, "label": f"{pick} ({_odds(odds)})", "odds": float(odds),
                                    "w": bits(win), "p": bits(push_m)}
                    be = float(implied_prob(odds))
                    edge = p - be
                    flag = edge >= 0.03 and p >= 0.55
                    band, proven = band_of(p, calib_p)
                    strong = flag and edge >= 0.06 and p >= 0.65 and proven and props_edge
                    status = ("STRONG" if strong else ("BET" if props_edge else "LEAN")) if flag else "PASS"
                    if flag and not inj_ok:
                        status = "TO VERIFY"
                    k, full = kelly(p, odds, SINGLE_CAP)
                    prop_rows.append({**base, "leg": leg_id, "kind": "prop", "market": STAT_NAMES[stat], "pick": pick,
                                      "line": float(ln["line"]), "odds": float(odds), "breakeven": be,
                                      "fair": none_if_nan(fair), "model": p, "edge": edge, "band": band, "proven": proven,
                                      "status": status, "kelly": k if status in ("BET", "STRONG") else 0.0,
                                      "kelly_if_valid": k, "kelly_full": full, "reasons": reasons, "book": ln["book"],
                                      "math": prop_math(stat, ln, side, p, p_push, odds, fair, n_sims, band, proven)})
        qbs = [pid for pid in sims if pid != "meta" and pid in names and names[pid][1] == "QB" and "passing_yards" in sims[pid]]
        if len(qbs) == 2:
            x, y = qbs
            px = float(np.mean(sims[x]["passing_yards"] > sims[y]["passing_yards"]))
            mpy_rows.append({"game": f"{a} @ {h}", "qb_a": names[x][0], "p_a": px, "qb_b": names[y][0], "p_b": 1 - px})

    print("6/6  Writing page, CSV and pick log ...")
    status = {"season": season, "week": week, "line_source": line_source, "live": live, "injury_report": inj_ok,
              "games_edge": games_edge, "props_edge": props_edge, "games_gate2": bt["games"]["gate2"],
              "gate_live_games": gate_live_g, "gate_live_props": gate_live_p, "w_margin": w_m, "w_total": w_t,
              "generated": dt.datetime.now(ET).strftime("%a %b %d %Y, %-I:%M %p ET"), "n_sims": n_sims,
              "parlay_sims": min(PARLAY_SIMS, n_sims), "kelly_fraction": KELLY_FRACTION,
              "single_cap": SINGLE_CAP, "parlay_cap": PARLAY_CAP}
    from .page import render, tracker_rows
    payload = {"status": status, "games": games_payload, "props": prop_rows, "missing_props": missing_props,
               "most_pass_yds": mpy_rows, "legs": legs, "backtest": backtest_summary(bt), "tracker": tracker_rows()}
    html_path = OUTPUT / f"week_{season}_{week:02d}.html"
    html_path.write_text(render(payload))
    csv_path = OUTPUT / f"week_{season}_{week:02d}.csv"
    write_csv(games_payload, prop_rows, csv_path)
    log_picks(games_payload, prop_rows)
    print_summary(status, games_payload, prop_rows, missing_props)
    print(f"CSV:  {csv_path}")
    return html_path


STAT_NAMES = {"passing_yards": "pass yds", "rushing_yards": "rush yds", "receiving_yards": "rec yds",
              "receptions": "receptions", "anytime_td": "anytime TD"}


def none_if_nan(x):
    try:
        return None if x is None or pd.isna(x) else float(x)
    except (TypeError, ValueError):
        return x


def _odds(o):
    return "n/a" if o is None or pd.isna(o) else f"{o:+.0f}"


def band_of(p, calib):
    for _, c in calib.iterrows():
        if c["lo"] <= p < c["hi"]:
            return c["bucket"], bool(c["proven"])
    return "<50%", False


def _be_text(odds):
    o = float(odds)
    if o < 0:
        return f"Odds {o:+.0f} → break-even = {-o:.0f} / ({-o:.0f} + 100) = {implied_prob(o):.2%}"
    return f"Odds {o:+.0f} → break-even = 100 / ({o:.0f} + 100) = {implied_prob(o):.2%}"


def game_math(s, r, mk, w_m, w_t, p_over, p_push, band, proven):
    lines = []
    if pd.notna(s["odds"]):
        lines.append(_be_text(s["odds"]))
    if pd.notna(s["fair_prob"]):
        lines.append(f"Market's own chance with vig removed (both sides' break-evens scaled to sum to 100%) = {s['fair_prob']:.2%}")
    if mk in ("spread", "moneyline"):
        lines.append(f"Model's own number: {r['home_team']} by {r['model_margin']:+.1f}. Market: {r['home_team']} by "
                     f"{r['spread_line']:+.1f}. Blend: {w_m:.3f} × {r['model_margin']:+.1f} + {1 - w_m:.3f} × "
                     f"{r['spread_line']:+.1f} = {r['final_margin']:+.2f} (w fit on 2015+ out-of-sample seasons)")
        ref = "the spread" if mk == "spread" else "0 (a tie)"
        lines.append(f"Real past games the market priced near {r['final_margin']:+.1f}: {p_over:.1%} finished with "
                     f"{r['home_team']} margin above {ref}, {p_push:.1%} exactly on it (push/tie, removed).")
    else:
        lines.append(f"Model's own total {r['model_total']:.1f}; market {r['total_line']:.1f}; blend {w_t:.3f} × "
                     f"{r['model_total']:.1f} + {1 - w_t:.3f} × {r['total_line']:.1f} = {r['final_total']:.2f}")
        lines.append(f"Real past games with a total near {r['final_total']:.1f}: {p_over:.1%} went over "
                     f"{r['total_line']:g}, {p_push:.1%} landed exactly on it (push, removed).")
    lines.append(f"Model probability (push removed) = {s['model_prob']:.2%}")
    if pd.notna(s["edge"]):
        lines.append(f"Edge = {s['model_prob']:.2%} − {s['breakeven']:.2%} = {s['edge'] * 100:+.2f} pts "
                     f"(flag needs ≥ +3.00 and model ≥ 55%)")
    lines.append(f"Confidence band {band}: {'proven' if proven else 'NOT proven'} in the 2019-2025 backtest "
                 f"(100+ bets, hit rate within 3 pts)")
    return lines


def prop_math(stat, ln, side, p, p_push, odds, fair, n_sims, band, proven):
    out = [_be_text(odds)]
    if fair is not None and not pd.isna(fair):
        out.append(f"Market's own chance with vig removed = {fair:.2%}")
    out.append(f"{n_sims:,} simulated games: {p:.2%} land on the {side} side of {ln['line']:g}"
               + (f" after removing {p_push:.1%} exact landings (push)" if p_push else ""))
    out.append(f"Edge = {p:.2%} − {implied_prob(odds):.2%} = {(p - implied_prob(odds)) * 100:+.2f} pts")
    out.append(f"Confidence band {band}: {'proven' if proven else 'NOT proven'} in the props backtest (proxy lines)")
    return out


def prop_reasons(stat, prof, dfac, opp, r, is_home, lp):
    exp_margin = r["final_margin"] if is_home else -r["final_margin"]
    script = f"Game script: team {'favored' if exp_margin > 0 else 'underdog'} by {abs(exp_margin):.1f}, total {r['final_total']:.1f}"
    pos = prof["position"]
    if stat in ("receiving_yards", "receptions"):
        f = dfac.get(f"rec_{pos}", {}).get(opp, 1.0)
        return [f"Target share {prof['tsh']:.0%} of team targets (recent games, injured players' share redistributed)",
                f"{opp} allows {f:.2f}× league yards per target to {pos}s; catch rate {prof['catch_rate']:.0%}, "
                f"{prof['ypr']:.1f} yds/catch", script]
    if stat == "rushing_yards":
        f = dfac["rush"].get(opp, 1.0)
        return [f"Carry share {prof['csh']:.0%} of team carries", f"{opp} allows {f:.2f}× league yards per carry; "
                f"player {prof['ypc']:.1f} yds/carry (shrunk to position average)", script]
    if stat == "passing_yards":
        return ["Passing yards = sum of his receivers' simulated yards (same simulations)",
                f"Team pass volume from recent attempts, adjusted for spread and total", script]
    return [f"Red-zone share: {prof['rz_t']:.0%} of targets, {prof['rz_c']:.0%} of carries",
            f"Team TDs follow simulated points ({lp.td_per_pt:.3f} TDs per point, last 3 seasons)", script]


def backtest_summary(bt):
    return {"games_summary": bt["games"]["summary"], "games_calibration": bt["games"]["calibration"],
            "games_gate2": bt["games"]["gate2"], "games_brier": bt["games"]["brier"],
            "props_calibration": bt["props"]["calibration"], "props_by_stat": bt["props"]["by_stat"],
            "most_pass_yds": bt["props"].get("most_pass_yds")}


def write_csv(games, props, path):
    rows = []
    for g in games:
        for s in g["sides"]:
            rows.append({"kind": "game", "slot": g["slot"], "kickoff": g["kickoff"], "game": f"{g['away']} @ {g['home']}",
                         "division_game": g["div"], **{k: s[k] for k in ["market", "pick", "line", "odds"]},
                         "breakeven_pct": pct(s["breakeven"]), "fair_pct": pct(s["fair"]), "model_pct": pct(s["model"]),
                         "edge_pts": None if s["edge"] is None else round(s["edge"] * 100, 2), "confidence_band": s["band"],
                         "band_proven": s["proven"], "status": s["status"], "stake_pct_bankroll": round(s["kelly"] * 100, 2),
                         "key_reasons": " | ".join(s["reasons"]),
                         "injury_qb_notes": " | ".join(g["qb_notes"] + g["inj_notes"]),
                         "data_missing_warnings": " | ".join(g["warnings"])})
    for p in props:
        rows.append({"kind": "prop", "slot": p["slot"], "kickoff": "", "game": p["game"], "division_game": p["div"],
                     "market": p["market"], "pick": p["pick"], "line": p["line"], "odds": p["odds"],
                     "breakeven_pct": pct(p["breakeven"]), "fair_pct": pct(p["fair"]), "model_pct": pct(p["model"]),
                     "edge_pts": round(p["edge"] * 100, 2), "confidence_band": p["band"], "band_proven": p["proven"],
                     "status": p["status"], "stake_pct_bankroll": round(p["kelly"] * 100, 2),
                     "key_reasons": " | ".join(p["reasons"]), "injury_qb_notes": "", "data_missing_warnings": ""})
    df = pd.DataFrame(rows).sort_values("edge_pts", ascending=False, na_position="last")
    df.to_csv(path, index=False)


def pct(x):
    return None if x is None or pd.isna(x) else round(x * 100, 2)


def log_picks(games, props):
    ts = dt.datetime.now(ET).isoformat(timespec="minutes")
    rows = []
    for g in games:
        for s in g["sides"]:
            side = s["leg"].split("|")[2]
            rows.append({"logged_at": ts, "kind": "game", "game_id": g["id"], "gameday": g["kickoff"],
                         "market": s["market"], "stat": s["market"], "side": side, "pick": s["pick"],
                         "spread_line": g["spread"], "total_line": g["total"], "odds": s["odds"], "model_prob": s["model"],
                         "breakeven": s["breakeven"], "edge": s["edge"], "flag": s["status"] != "PASS",
                         "status": s["status"], "player_id": None})
    for p in props:
        rows.append({"logged_at": ts, "kind": "prop", "game_id": p["game_id"], "gameday": "", "market": "prop",
                     "stat": p["leg"].split("|")[2], "side": p["leg"].split("|")[3], "pick": p["pick"],
                     "spread_line": None, "total_line": p["line"], "odds": p["odds"], "model_prob": p["model"],
                     "breakeven": p["breakeven"], "edge": p["edge"], "flag": p["status"] != "PASS",
                     "status": p["status"], "player_id": p["leg"].split("|")[1]})
    new = pd.DataFrame(rows)
    new["clv"], new["won"] = np.nan, np.nan
    old = pd.read_csv(LOG) if LOG.exists() else None
    out = new if old is None else pd.concat([old, new], ignore_index=True)
    out.to_csv(LOG, index=False)


def print_summary(status, games, props, missing):
    bar = "=" * 78
    print(bar)
    print(f" NFL MODEL | {status['season']} week {status['week']} | lines: {status['line_source']}")
    print(bar)
    if not status["games_edge"]:
        print(" GAMES: NO EDGE FOUND in validation -> LEANS ONLY (not bets).")
    rows = sorted([(s, g) for g in games for s in g["sides"] if s["status"] != "PASS"],
                  key=lambda t: -(t[0]["edge"] or 0))
    if not rows:
        print(" No game sides meet edge >= +3 pts and model >= 55%.")
    for s, g in rows:
        print(f"  [{s['status']}] {s['pick']:<22} {_odds(s['odds']):>5}  model {s['model']:.1%}  "
              f"break-even {s['breakeven']:.1%}  edge {s['edge'] * 100:+.1f}")
    fp = [p for p in props if p["status"] != "PASS"]
    print("-" * 78)
    print(f" PROPS: {len(props)} priced sides, {len(fp)} meet the rules (leans only until live CLV proves an edge); "
          f"{len(missing)} projections skipped for missing lines.")
    print(bar)
