"""Model 1: predicts home margin and total points, blends with the market, prices every side."""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import FIRST_TRAIN_SEASON
from .features import MARGIN_FEATURES, TOTAL_FEATURES
from .margin_dist import fit_dists
from .odds_math import implied_prob, no_vig_pair

ALPHAS = np.logspace(-1, 4, 30)


def _fit(train, feats, target):
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
    m.fit(train[feats].fillna(0).values, train[target].values)
    return m


def walk_forward_raw(games, first_pred_season=FIRST_TRAIN_SEASON + 3):
    """For each season S: train on seasons < S, predict S. Returns out-of-sample predictions
    for every game from first_pred_season on (no game is ever predicted by a model that saw it)."""
    done = games[games["result"].notna() & games["has_ratings"]]
    out = []
    for s in sorted(games["season"].unique()):
        if s < first_pred_season:
            continue
        tr = done[done["season"] < s]
        te = games[(games["season"] == s) & games["has_ratings"]].copy()
        mm, mt = _fit(tr, MARGIN_FEATURES, "result"), _fit(tr, TOTAL_FEATURES, "total")
        te["model_margin"] = mm.predict(te[MARGIN_FEATURES].fillna(0).values)
        te["model_total"] = mt.predict(te[TOTAL_FEATURES].fillna(0).values)
        out.append(te)
    return pd.concat(out, ignore_index=True)


def fit_blend_weight(pred, market, actual):
    """Best w in final = w*model + (1-w)*market, least squares, clipped to [0, 1]."""
    d = pred - market
    w = np.sum((actual - market) * d) / max(np.sum(d * d), 1e-9)
    return float(np.clip(w, 0, 1))


def blend_and_price(oos, schedule, season):
    """Apply to one season: blend weights fit only on earlier seasons' out-of-sample predictions."""
    past = oos[(oos["season"] < season) & oos["result"].notna() & oos["spread_line"].notna()]
    w_m = fit_blend_weight(past["model_margin"], past["spread_line"], past["result"])
    w_t = fit_blend_weight(past["model_total"], past["total_line"], past["total"])
    g = oos[oos["season"] == season].copy()
    g["w_margin"], g["w_total"] = w_m, w_t
    g["final_margin"] = w_m * g["model_margin"] + (1 - w_m) * g["spread_line"]
    g["final_total"] = w_t * g["model_total"] + (1 - w_t) * g["total_line"]
    mdist, tdist = fit_dists(schedule, season)
    return price_games(g, mdist, tdist)


def price_games(g, mdist, tdist):
    """Adds model probability, break-even, fair (no-vig) probability and EDGE for all 6 sides."""
    rows = []
    for _, r in g.iterrows():
        base = {k: r[k] for k in ["game_id", "season", "week", "gameday", "home_team", "away_team",
                                  "home_qb_name", "away_qb_name", "final_margin", "final_total",
                                  "model_margin", "model_total", "spread_line", "total_line", "result", "total"]}
        mu, L = r["final_margin"], r["spread_line"]
        if pd.notna(L) and pd.notna(mu):
            p_over, p_push = mdist.prob_over(mu, L)          # home margin > line -> home covers
            p_home = p_over / (1 - p_push)
            fair_h, fair_a = no_vig_pair(r["home_spread_odds"], r["away_spread_odds"])
            res = r["result"]
            for side, p, odds, fair, team, line in [
                    ("home", p_home, r["home_spread_odds"], fair_h, r["home_team"], -L),
                    ("away", 1 - p_home, r["away_spread_odds"], fair_a, r["away_team"], L)]:
                won = None if pd.isna(res) or res == L else float((res > L) == (side == "home"))
                rows.append({**base, "market": "spread", "side": side, "pick": f"{team} {line:+g}",
                             "model_prob": p, "odds": odds, "won": won, "push_prob": p_push, "fair_prob": fair})
            # moneyline
            p_win, p_tie = mdist.prob_over(mu, 0)
            p_hml = p_win / (1 - p_tie)
            fair_h, fair_a = no_vig_pair(r["home_moneyline"], r["away_moneyline"])
            for side, p, odds, fair, team in [("home", p_hml, r["home_moneyline"], fair_h, r["home_team"]),
                                              ("away", 1 - p_hml, r["away_moneyline"], fair_a, r["away_team"])]:
                won = None if pd.isna(res) or res == 0 else float((res > 0) == (side == "home"))
                rows.append({**base, "market": "moneyline", "side": side, "pick": f"{team} ML",
                             "model_prob": p, "odds": odds, "won": won, "push_prob": p_tie, "fair_prob": fair})
        mu_t, T = r["final_total"], r["total_line"]
        if pd.notna(T) and pd.notna(mu_t):
            p_o, p_push = tdist.prob_over(mu_t, T)
            p_o = p_o / (1 - p_push)
            fair_o, fair_u = no_vig_pair(r["over_odds"], r["under_odds"])
            tot = r["total"]
            for side, p, odds, fair in [("over", p_o, r["over_odds"], fair_o), ("under", 1 - p_o, r["under_odds"], fair_u)]:
                won = None if pd.isna(tot) or tot == T else float((tot > T) == (side == "over"))
                rows.append({**base, "market": "total", "side": side, "pick": f"{side.title()} {T:g}",
                             "model_prob": p, "odds": odds, "won": won, "push_prob": p_push, "fair_prob": fair})
    out = pd.DataFrame(rows)
    out["breakeven"] = implied_prob(out["odds"].fillna(-110).values)
    out.loc[out["odds"].isna(), "breakeven"] = np.nan
    out["edge"] = out["model_prob"] - out["breakeven"]
    return out


def train_final(games, schedule, season):
    """Models used for live picks in `season`: trained on every finished game before this week."""
    done = games[games["result"].notna() & games["has_ratings"]]
    mm, mt = _fit(done, MARGIN_FEATURES, "result"), _fit(done, TOTAL_FEATURES, "total")
    return mm, mt
