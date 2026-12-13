"""HTML report writers (weekly picks and backtest)."""
import html

import pandas as pd

CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1f2328;line-height:1.45}
h1{font-size:24px;margin-bottom:4px} h2{font-size:18px;margin-top:32px;border-bottom:1px solid #d0d7de;padding-bottom:4px}
.sub{color:#59636e;font-size:13px}
.banner{padding:12px 16px;border-radius:8px;margin:16px 0;font-weight:600}
.bad{background:#ffebe9;border:1px solid #ff8182;color:#82071e}.good{background:#dafbe1;border:1px solid #4ac26b;color:#116329}
.info{background:#ddf4ff;border:1px solid #54aeff;color:#0a3069;font-weight:400}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}
th,td{border-bottom:1px solid #eaeef2;padding:5px 8px;text-align:right}th{background:#f6f8fa;font-weight:600}
td:first-child,th:first-child,td.l,th.l{text-align:left}
tr.flag td{background:#fff8c5} tr.strong td{background:#dafbe1;font-weight:600}
.tag{display:inline-block;padding:1px 6px;border-radius:10px;font-size:11px;font-weight:700}
.lean{background:#fff8c5;color:#7d4e00}.bet{background:#dafbe1;color:#116329}
img{max-width:520px;border:1px solid #d0d7de;border-radius:6px}
"""


def _pct(x, d=1):
    return "" if pd.isna(x) else f"{x*100:.{d}f}%"


def _odds(x):
    return "" if pd.isna(x) else f"{x:+.0f}"


def _table(df, cols, fmt, row_class=None):
    h = "<table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr>"
    for _, r in df.iterrows():
        cls = row_class(r) if row_class else ""
        h += f"<tr class='{cls}'>" + "".join(f"<td>{fmt.get(c, str)(r[c]) if c in fmt else html.escape(str(r[c]))}</td>"
                                            for c in cols) + "</tr>"
    return h + "</table>"


def weekly_html(st, priced, props, mpy, projections, wx, tg, bt):
    tag = "BET" if st["games_edge"] else "LEAN"
    out = [f"<html><head><meta charset='utf-8'><title>NFL model week {st['week']}</title><style>{CSS}</style></head><body>",
           f"<h1>NFL Model — {st['season']} Week {st['week']}</h1>",
           f"<div class='sub'>Generated {st['generated']} · Lines: {html.escape(st['line_source'])} · "
           f"Market blend weights: margin w={st['w_margin']:.3f}, total w={st['w_total']:.3f} "
           f"(w = how much the model's own number counts vs the market's)</div>"]
    g2 = st["games_gate2"]
    if st["games_edge"]:
        out.append("<div class='banner good'>Games: validation passed — flagged sides are shown as BETS.</div>")
    else:
        out.append(f"<div class='banner bad'>GAMES: NO EDGE FOUND. Backtest flagged {g2['bets']} bets in 2019-2025 "
                   f"(need 300+ with positive closing-line value). Everything below is a LEAN, not a bet.</div>")
    out.append("<div class='banner info'>PROPS: leans only until 300+ logged prop picks show positive closing-line value "
               f"(currently {st['props_gate_live']['bets']} graded). Free data has no historical prop prices, so props "
               "cannot be proven profitable in a backtest — only calibrated.</div>")
    if st["inj_note"]:
        out.append(f"<p class='sub'>{html.escape(st['inj_note'])}</p>")

    # --- games
    out.append("<h2>Game sides (spread, moneyline, total)</h2>")
    p = priced.copy()
    p["status"] = p.apply(lambda r: (f"<span class='tag {'bet' if tag=='BET' else 'lean'}'>{tag}{' · STRONG' if r['strong'] else ''}</span>"
                                     if r["flag"] else ""), axis=1)
    p["game"] = p["away_team"] + " @ " + p["home_team"]
    p = p.sort_values(["gameday", "game", "market", "side"])
    out.append(_table(p, ["game", "market", "pick", "odds", "model_prob", "breakeven", "fair_prob", "edge", "status"],
                      {"odds": _odds, "model_prob": _pct, "breakeven": _pct, "fair_prob": _pct,
                       "edge": lambda x: "" if pd.isna(x) else f"{x*100:+.1f}", "status": lambda x: x},
                      lambda r: "strong" if r["strong"] else ("flag" if r["flag"] else "")))
    out.append("<p class='sub'>model_prob = model's chance this side wins (pushes removed). breakeven = what the price "
               "needs you to win, vig included. fair_prob = market's own chance with the vig removed. edge = model − breakeven, "
               "in percentage points. Flag rule: edge ≥ +3 and model ≥ 55%. STRONG also needs edge ≥ +6, model ≥ 65% and a "
               "proven calibration band.</p>")
    # projected scores
    t = tg[["game_id", "away_team", "home_team", "away_qb_name", "home_qb_name", "spread_line", "total_line", "model_margin",
            "final_margin", "model_total", "final_total"]].copy()
    t = t.merge(wx, on="game_id", how="left") if len(wx) else t
    out.append("<h2>Projections and conditions</h2>")
    f1 = lambda x: "" if pd.isna(x) else f"{x:+.1f}"
    f0 = lambda x: "" if pd.isna(x) else f"{x:.1f}"
    cols = ["away_team", "home_team", "away_qb_name", "home_qb_name", "spread_line", "model_margin", "final_margin",
            "total_line", "model_total", "final_total"] + [c for c in ["wx_note", "temp_f", "wind_mph", "precip_mm"] if c in t]
    out.append(_table(t, cols, {"spread_line": f1, "model_margin": f1, "final_margin": f1, "total_line": f0,
                                "model_total": f0, "final_total": f0, "temp_f": f0, "wind_mph": f0, "precip_mm": f0}))
    out.append("<p class='sub'>Margins are home minus away (spread_line +3 = home favored by 3). "
               "final = blend of model and market.</p>")
    # --- props
    out.append("<h2>Player props</h2>")
    if len(props):
        pp = props.sort_values("edge", ascending=False)
        pp["status"] = pp.apply(lambda r: "<span class='tag lean'>LEAN</span>" if r["flag"] else "", axis=1)
        out.append(_table(pp.head(150), ["game", "pick", "odds", "model_prob", "breakeven", "edge", "proj_median", "p10", "p90", "status"],
                          {"odds": _odds, "model_prob": _pct, "breakeven": _pct, "edge": lambda x: f"{x*100:+.1f}",
                           "proj_median": f0, "p10": f0, "p90": f0, "status": lambda x: x},
                          lambda r: "flag" if r["flag"] else ""))
    else:
        out.append("<p>No posted prop lines were available, so no prop probabilities were computed against lines "
                   "(nothing is guessed). Projections are listed below.</p>")
    if len(mpy):
        out.append("<h3>Most passing yards in the game (from the same simulations)</h3>")
        out.append(_table(mpy, ["game", "qb_a", "p_a_more", "qb_b", "p_b_more"], {"p_a_more": _pct, "p_b_more": _pct}))
    if len(projections):
        out.append("<h3>Projections with no posted line (skipped)</h3>")
        pr = projections.sort_values(["game", "team", "stat", "proj_mean"], ascending=[True, True, True, False])
        out.append(_table(pr, ["game", "player", "pos", "stat", "proj_median", "proj_mean", "p10", "p90", "reason"],
                          {"proj_median": f0, "proj_mean": lambda x: f"{x:.2f}", "p10": f0, "p90": f0}))
    out.append(backtest_section(bt))
    out.append("</body></html>")
    return "\n".join(out)


def backtest_section(bt):
    o = ["<h2>Validation (walk-forward backtest, test seasons 2019-2025)</h2>"]
    gs = pd.DataFrame(bt["games"]["summary"])
    o.append("<h3>Games</h3>")
    o.append(_table(gs, ["strategy", "bets", "win_rate", "avg_breakeven", "roi", "units", "max_losing_streak", "brier"],
                    {"win_rate": _pct, "avg_breakeven": _pct, "roi": _pct, "units": lambda x: f"{x:+.1f}",
                     "brier": lambda x: "" if pd.isna(x) else f"{x:.4f}", "bets": lambda x: f"{int(x):,}",
                     "max_losing_streak": lambda x: "" if pd.isna(x) else f"{int(x)}"}))
    b = bt["games"]["brier"]
    o.append(f"<p class='sub'>Same bets, Brier score (lower is better): model {b['model_brier']:.4f} · closing market "
             f"{b['market_brier']:.4f} · coin flip 0.2500.</p>")
    g2 = bt["games"]["gate2"]
    o.append(f"<p class='sub'>Gate 2 (beat the closing number): flagged sides won {_pct(g2['beat_close'])} more often than "
             f"the closing no-vig price implied (± {_pct(g2['std_error'])} standard error) on {g2['bets']} bets. "
             f"Needs 300+ bets and a positive value: <b>{'PASS' if g2['edge_found'] else 'FAIL → NO EDGE FOUND'}</b>.</p>")
    for name, cal, img in [("Game", bt["games"]["calibration"], "calibration_games.png"),
                           ("Prop", bt["props"]["calibration"], "calibration_props.png")]:
        c = pd.DataFrame(cal)
        o.append(f"<h3>{name} calibration (Gate 3)</h3>")
        o.append(_table(c, ["bucket", "bets", "predicted", "actual", "proven"],
                        {"predicted": _pct, "actual": _pct, "bets": lambda x: f"{int(x):,}",
                         "proven": lambda x: "✅ proven" if x else "❌ not proven"}))
        o.append(f"<img src='{img}' alt='{name} calibration chart'>")
    ps = pd.DataFrame(bt["props"]["by_stat"])
    o.append("<h3>Props accuracy vs baselines (proxy lines)</h3>")
    o.append(_table(ps, ["stat", "props", "model_brier", "naive_brier", "coin_brier", "avg_model_p_over", "actual_over_rate"],
                    {"model_brier": lambda x: f"{x:.4f}", "naive_brier": lambda x: f"{x:.4f}",
                     "coin_brier": lambda x: "" if pd.isna(x) else f"{x:.4f}", "avg_model_p_over": _pct,
                     "actual_over_rate": _pct, "props": lambda x: f"{int(x):,}"}))
    mp = bt["props"].get("most_pass_yds") or {}
    if mp:
        o.append(f"<p class='sub'>Most passing yards (QB vs QB, {mp['games']} games): Brier {mp['model_brier']:.4f} vs coin 0.25; "
                 f"when the model said 60%+, it was right {_pct(mp['hit_rate_when_model_60plus'])}.</p>")
    return "\n".join(o)


def backtest_html(bt):
    return (f"<html><head><meta charset='utf-8'><title>NFL model backtest</title><style>{CSS}</style></head><body>"
            f"<h1>NFL Model — Validation Report</h1>{backtest_section(bt)}</body></html>")
