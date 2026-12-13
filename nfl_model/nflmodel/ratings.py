"""Team ratings and QB values, computed "as of" each week so nothing leaks from the future.

For a game in season S, week K we only use plays from season S weeks < K
and from season S-1 (down-weighted). That is all information available before kickoff.

Team ratings: opponent-adjusted EPA/play and success rate, offense and defense,
split pass/rush. Solved with a weighted ridge regression:
    metric_on_play ~ offense_team + defense_team + home
so a team that played weak defenses does not get extra credit.
"""
import numpy as np
import pandas as pd

from .config import (FIRST_PBP_SEASON, PRIOR_SEASON_WEIGHT, QB_PRIOR_DROPBACKS, QB_PRIOR_PERCENTILE,
                     RATING_HALF_LIFE_GAMES, RATING_RIDGE)

METRICS = ["pass_epa", "rush_epa", "pass_sr", "rush_sr"]


def week_index(season, week):
    return season * 25 + week


def clean_plays(pbp):
    p = pbp[(pbp["pass"].eq(1) | pbp["rush"].eq(1)) & pbp["epa"].notna()]
    p = p[~p["qb_kneel"].eq(1) & ~p["qb_spike"].eq(1) & ~p["two_point_attempt"].eq(1)]
    p = p[p["posteam"].notna() & p["defteam"].notna()].copy()
    p["is_pass"] = p["pass"].eq(1)
    p["qb"] = np.where(p["qb_dropback"].eq(1), p["passer_player_id"].fillna(p["rusher_player_id"]), None)
    return p


def team_games(plays):
    """One row per (game, offense): play counts and mean metric for pass and rush."""
    g = plays.copy()
    # garbage time adds noise: keep plays where win prob is between 5% and 95% for the ratings
    g = g[g["wp"].between(0.05, 0.95) | g["wp"].isna()]
    agg = []
    for is_pass, tag in [(True, "pass"), (False, "rush")]:
        x = g[g["is_pass"] == is_pass].groupby(
            ["game_id", "season", "week", "posteam", "defteam", "home_team"]).agg(
            **{f"{tag}_n": ("epa", "size"), f"{tag}_epa": ("epa", "mean"), f"{tag}_sr": ("success", "mean")})
        agg.append(x)
    tg = pd.concat(agg, axis=1).fillna(0).reset_index()
    tg["home"] = (tg["posteam"] == tg["home_team"]).astype(float) * 2 - 1
    tg["widx"] = week_index(tg["season"], tg["week"])
    # plays per game (pace) from all snaps, not only competitive ones
    pace = plays.groupby(["game_id", "posteam"]).size().rename("plays").reset_index()
    tg = tg.merge(pace, on=["game_id", "posteam"], how="left")
    return tg


def recency_weights(widx, cut_widx, season, cut_season):
    weeks_ago = (cut_widx - widx).astype(float)
    w = 0.5 ** (weeks_ago / RATING_HALF_LIFE_GAMES)
    w = np.where(season < cut_season, w * PRIOR_SEASON_WEIGHT, w)
    return w


def _solve(tg, w, teams, metric, nmetric):
    """Weighted ridge: y = mu + off[t] + def[opp] + h*home. Returns off, def (allowed) dicts."""
    t_index = {t: i for i, t in enumerate(teams)}
    n, k = len(tg), len(teams)
    X = np.zeros((n, 2 * k + 1))
    X[np.arange(n), tg["posteam"].map(t_index).values] = 1
    X[np.arange(n), k + tg["defteam"].map(t_index).values] = 1
    X[:, -1] = tg["home"].values
    y = tg[metric].values
    ww = w * tg[nmetric].values
    mu = np.sum(ww * y) / np.sum(ww)
    # penalty in units of plays: a team with N plays keeps about N/(N+RATING_RIDGE) of its raw rating
    lam = np.full(2 * k + 1, RATING_RIDGE)
    lam[-1] = 1.0
    A = X.T @ (X * ww[:, None]) + np.diag(lam)
    b = X.T @ (ww * (y - mu))
    beta = np.linalg.solve(A, b)
    return dict(zip(teams, beta[:k])), dict(zip(teams, beta[k:2 * k]))


def build_team_ratings(tg, schedule):
    """Ratings for every (season, week, team) that appears in the schedule, using only prior data."""
    rows = []
    sched = schedule[schedule["season"] >= FIRST_PBP_SEASON + 1]
    for (season, week), _ in sched.groupby(["season", "week"]):
        cut = week_index(season, week)
        hist = tg[(tg["widx"] < cut) & (tg["season"] >= season - 1)]
        if len(hist) < 50:
            continue
        w = recency_weights(hist["widx"].values, cut, hist["season"].values, season)
        teams = sorted(set(hist["posteam"]) | set(hist["defteam"]))
        out = {t: {"season": season, "week": week, "team": t} for t in teams}
        for m in METRICS:
            nm = "pass_n" if m.startswith("pass") else "rush_n"
            off, de = _solve(hist, w, teams, m, nm)
            for t in teams:
                out[t][f"off_{m}"] = off[t]
                out[t][f"def_{m}"] = de[t]
        # pace and pass rate, recency weighted (not opponent adjusted)
        h = hist.assign(w=w)
        for t in teams:
            ht = h[h["posteam"] == t]
            if len(ht):
                out[t]["plays_pg"] = np.average(ht["plays"], weights=ht["w"])
                out[t]["pass_rate"] = np.average(ht["pass_n"] / (ht["pass_n"] + ht["rush_n"]), weights=ht["w"])
        rows.extend(out.values())
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- QBs
def qb_weekly(plays):
    d = plays[plays["qb"].notna()]
    q = d.groupby(["qb", "posteam", "season", "week"]).agg(n=("epa", "size"), epa_sum=("epa", "sum")).reset_index()
    q["widx"] = week_index(q["season"], q["week"])
    return q


def build_qb_values(qbw, schedule):
    """For each (season, week): each QB's career EPA/dropback (season-decayed 0.8/yr) shrunk toward a
    backup-level prior, and each team's 'baseline' QB value = the QBs its rating was built on."""
    rows_qb, rows_team = [], []
    for (season, week), _ in schedule[schedule["season"] >= FIRST_PBP_SEASON + 1].groupby(["season", "week"]):
        cut = week_index(season, week)
        h = qbw[qbw["widx"] < cut]
        if h.empty:
            continue
        # backup-level prior: 20th pct of QB-season EPA/db among QBs with 200+ dropbacks (past seasons only)
        past = h[h["season"] < season].groupby(["qb", "season"]).agg(n=("n", "sum"), e=("epa_sum", "sum"))
        past = past[past["n"] >= 200]
        prior = float(np.quantile(past["e"] / past["n"], QB_PRIOR_PERCENTILE)) if len(past) > 20 else -0.05
        dec = 0.8 ** (season - h["season"])
        agg = h.assign(wn=h["n"] * dec, we=h["epa_sum"] * dec).groupby("qb")[["wn", "we"]].sum()
        val = (agg["we"] + QB_PRIOR_DROPBACKS * prior) / (agg["wn"] + QB_PRIOR_DROPBACKS)
        rows_qb.append(pd.DataFrame({"season": season, "week": week, "qb": val.index, "qb_val": val.values,
                                     "qb_db": agg["wn"].values, "qb_prior": prior}))
        # team baseline: weight each past dropback by the same recency weights used for team ratings
        ht = h[h["season"] >= season - 1]
        w = recency_weights(ht["widx"].values, cut, ht["season"].values, season) * ht["n"].values
        ht = ht.assign(w=w, v=ht["qb"].map(val))
        base = ht.groupby("posteam").apply(lambda x: np.average(x["v"], weights=x["w"]), include_groups=False)
        rows_team.append(pd.DataFrame({"season": season, "week": week, "team": base.index, "qb_base": base.values}))
    return pd.concat(rows_qb, ignore_index=True), pd.concat(rows_team, ignore_index=True)
