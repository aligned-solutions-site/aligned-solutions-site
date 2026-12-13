"""Model 2: player props by Monte Carlo simulation.

How one simulated game works (repeated 10,000 times):
 1. Draw the final margin and total from Model 1's real-results distribution (same draw for both teams,
    so game script is shared).
 2. Each team's pass attempts and carries = expected volume (from its recent volume, the spread and total)
    + a game-script effect (teams that fall behind throw more) + random noise.
 3. Targets are split among receivers by target share; each target is caught with the player's catch rate;
    yards per catch come from a skewed (gamma) distribution. The QB's passing yards are the SUM of his
    receivers' yards in that same simulation, so QB and WR1 move together (same-game correlation).
 4. Carries are split by carry share; yards per carry come from a shifted gamma (can be negative, long right tail).
 5. Touchdowns: team TDs follow the simulated points; each TD is given to a player by red-zone share.
Probabilities for any line = share of the 10,000 simulations that land over/under it.
"""
import numpy as np
import pandas as pd

from .config import N_SIMS, WIND_THRESHOLD_MPH
from .ratings import week_index

HALF_LIFE = 4.0  # player games
SKILL = ["QB", "RB", "FB", "WR", "TE"]
TRACKED_SHARE = 0.97   # share of targets/carries given to projected players; the rest goes to "other" (assumption)


# ----------------------------------------------------------------- data prep
def player_weeks(ps, pbp):
    p = ps[ps["season_type"].isin(["REG", "POST"])].copy()
    num = ["attempts", "completions", "passing_yards", "passing_tds", "carries", "rushing_yards", "rushing_tds",
           "targets", "receptions", "receiving_yards", "receiving_tds"]
    p[num] = p[num].fillna(0)
    p["widx"] = week_index(p["season"], p["week"])
    rz = pbp[pbp["yardline_100"] <= 20]
    rzt = rz[rz["pass"].eq(1) & rz["receiver_player_id"].notna()].groupby(
        ["game_id", "receiver_player_id"]).size().rename("rz_targets")
    rzc = rz[rz["rush"].eq(1) & rz["rusher_player_id"].notna()].groupby(
        ["game_id", "rusher_player_id"]).size().rename("rz_carries")
    p = p.merge(rzt, left_on=["game_id", "player_id"], right_index=True, how="left")
    p = p.merge(rzc, left_on=["game_id", "player_id"], right_index=True, how="left")
    p[["rz_targets", "rz_carries"]] = p[["rz_targets", "rz_carries"]].fillna(0)
    tm = p.groupby(["game_id", "team"])[["targets", "carries", "attempts", "rz_targets", "rz_carries",
                                         "rushing_tds", "receiving_tds"]].sum().add_prefix("team_").reset_index()
    p = p.merge(tm, on=["game_id", "team"], how="left")
    p["position"] = p["position"].fillna("UNK")
    return p


def team_weeks(pw, sched):
    t = pw.groupby(["game_id", "season", "week", "team", "opponent_team"]).agg(
        att=("attempts", "sum"), car=("carries", "sum"), pass_tds=("passing_tds", "sum"),
        rush_tds=("rushing_tds", "sum")).reset_index()
    t["widx"] = week_index(t["season"], t["week"])
    s = sched[["game_id", "home_team", "away_team", "result", "total", "spread_line", "total_line"]]
    t = t.merge(s, on="game_id", how="left")
    home = t["team"] == t["home_team"]
    t["margin"] = np.where(home, t["result"], -t["result"])
    t["exp_margin"] = np.where(home, t["spread_line"], -t["spread_line"])
    t["points"] = (t["total"] + t["margin"]) / 2
    return t


def _wavg(df, cols, by, weight="w"):
    x = df[cols].multiply(df[weight], axis=0)
    x[by] = df[by]
    s = x.groupby(by)[cols].sum()
    return s.div(df.groupby(by)[weight].sum(), axis=0)


def recency(df, cut, season, key):
    d = df[(df["widx"] < cut) & (df["season"] >= season - 1)].copy()
    d = d.sort_values("widx", ascending=False)
    d["ago"] = d.groupby(key).cumcount()
    d["w"] = 0.5 ** (d["ago"] / HALF_LIFE) * np.where(d["season"] < season, 0.5, 1.0)
    return d[d["ago"] < 16]


# ----------------------------------------------------------------- league parameters (fit on past seasons)
class LeagueParams:
    """Everything estimated from history before the test season: volume regressions, per-catch and
    per-carry yard distributions by position, TDs per point, wind effect."""

    def fit(self, pw, tw, pbp, sched, before_season):
        tw = tw[(tw["season"] < before_season) & tw["margin"].notna()].sort_values("widx").copy()
        for c in ["att", "car"]:
            tw[f"{c}_prior"] = tw.groupby("team")[c].transform(lambda x: x.shift(1).ewm(halflife=6).mean())
        tw = tw.dropna(subset=["att_prior", "car_prior", "exp_margin", "total_line"])
        self.vol = {}
        for c in ["att", "car"]:
            X = np.column_stack([np.ones(len(tw)), tw[f"{c}_prior"], tw["exp_margin"], tw["total_line"]])
            beta, *_ = np.linalg.lstsq(X, tw[c].values, rcond=None)
            resid = tw[c].values - X @ beta
            dev = (tw["margin"] - tw["exp_margin"]).values
            script = float(np.sum(resid * dev) / np.sum(dev * dev))     # game-script effect
            noise = float(np.std(resid - script * dev))
            self.vol[c] = (beta, script, noise)
        # TDs per point scored (team), and pass share of offensive TDs (last 3 seasons)
        rec3 = tw[tw["season"] >= before_season - 3]
        tds = rec3["pass_tds"] + rec3["rush_tds"]
        self.td_per_pt = float(tds.sum() / rec3["points"].clip(lower=0).sum())
        self.pass_td_share = float(rec3["pass_tds"].sum() / tds.sum())
        # defensive + special-teams TDs per team-game (last 3 seasons, from play-by-play)
        p3 = pbp[(pbp["season"] < before_season) & (pbp["season"] >= before_season - 3)]
        all_td = p3[p3["touchdown"].eq(1) & ~p3["two_point_attempt"].eq(1)]
        off_td = all_td[all_td["pass_touchdown"].eq(1) | all_td["rush_touchdown"].eq(1)]
        self.dst_td_per_team = float((len(all_td) - len(off_td)) / max(2 * p3["game_id"].nunique(), 1))
        # position lookup
        pos = pw.groupby("player_id")["position"].agg(lambda x: x.mode().iat[0])
        # per-play distributions and league means use the last 3 seasons so they track today's game
        hist = pbp[(pbp["season"] < before_season) & (pbp["season"] >= before_season - 3)]
        rec = hist[hist["complete_pass"].eq(1) & hist["receiver_player_id"].notna()]
        rec = rec.assign(pos=rec["receiver_player_id"].map(pos).where(lambda x: x.isin(SKILL), "WR"))
        self.catch = {}
        for p_, g in rec.groupby("pos"):
            y = g["yards_gained"].clip(lower=0.5)
            m, v = y.mean(), y.var()
            self.catch[p_] = (m * m / v, m)            # gamma shape, mean
        rush = hist[hist["rush"].eq(1) & hist["rusher_player_id"].notna() & hist["yards_gained"].notna()]
        rush = rush.assign(pos=rush["rusher_player_id"].map(pos).where(lambda x: x.isin(SKILL), "RB"))
        self.carry = {}
        for p_, g in rush.groupby("pos"):
            y = g["yards_gained"]
            m, v, sk = y.mean(), y.var(), max(float(y.skew()), 0.5)
            k = (2 / sk) ** 2
            th = np.sqrt(v / k)
            self.carry[p_] = (k, th, m)                # shifted gamma: G(k, th) - (k*th - mean)
        # league means for shrinkage
        h = pw[(pw["season"] < before_season) & (pw["season"] >= before_season - 3)]
        self.tgt_per_att = float(h["targets"].sum() / h["attempts"].sum())     # not every pass attempt has a target
        self.other_catch_rate = float(h["receptions"].sum() / h["targets"].sum())
        self.other_ypr = float(h["receiving_yards"].sum() / h["receptions"].sum())
        self.pos_catch_rate = (h.groupby("position")["receptions"].sum() / h.groupby("position")["targets"].sum().clip(lower=1)).to_dict()
        self.pos_ypr = (h.groupby("position")["receiving_yards"].sum() / h.groupby("position")["receptions"].sum().clip(lower=1)).to_dict()
        self.pos_ypc = (h.groupby("position")["rushing_yards"].sum() / h.groupby("position")["carries"].sum().clip(lower=1)).to_dict()
        # wind: yards per completion in windy vs calm outdoor games (observed)
        s = sched[(sched["season"] < before_season) & ~sched["roof"].isin(["dome", "closed"])][["game_id", "wind"]]
        r2 = rec.merge(s, on="game_id")
        windy = r2["wind"] > WIND_THRESHOLD_MPH
        self.wind_factor = float(r2.loc[windy, "yards_gained"].mean() / r2.loc[~windy, "yards_gained"].mean()) if windy.sum() > 500 else 1.0
        return self


# ----------------------------------------------------------------- per game inputs
def defense_factors(d):
    """How many yards each defense allows per target (by receiver position) and per carry, vs league.
    Shrunk toward 1.0 so a few games don't swing it. d = recency(...) frame for this week."""
    d = d.assign(opp=d["opponent_team"])
    out = {}
    for pos in ["WR", "TE", "RB"]:
        x = d[d["position"] == pos]
        tgt = x.groupby("opp").apply(lambda g: np.sum(g["w"] * g["targets"]), include_groups=False)
        yds = x.groupby("opp").apply(lambda g: np.sum(g["w"] * g["receiving_yards"]), include_groups=False)
        lg = yds.sum() / max(tgt.sum(), 1)
        out[f"rec_{pos}"] = ((yds + 60 * lg) / (tgt + 60) / lg).to_dict()
    x = d[d["carries"] > 0]
    car = x.groupby("opp").apply(lambda g: np.sum(g["w"] * g["carries"]), include_groups=False)
    yds = x.groupby("opp").apply(lambda g: np.sum(g["w"] * g["rushing_yards"]), include_groups=False)
    lg = yds.sum() / max(car.sum(), 1)
    out["rush"] = ((yds + 80 * lg) / (car + 80) / lg).to_dict()
    return out


def player_profiles(d, team, lp, exclude_ids=(), starter_qb=None, roster_ids=None):
    """Recency-weighted shares and efficiency for players on `team`. d = recency(...) frame.
    roster_ids: the team's active roster this week (players who changed teams keep their history)."""
    if roster_ids is not None and len(roster_ids):
        d = d[d["player_id"].isin(set(roster_ids))]
    else:
        last_team = d.sort_values("widx").groupby("player_id")["team"].last()
        ids = last_team[last_team == team].index
        d = d[d["player_id"].isin(ids) & (d["team"] == team)]
    if d.empty:
        return pd.DataFrame()
    d = d.assign(tsh=d["targets"] / d["team_targets"].clip(lower=1), csh=d["carries"] / d["team_carries"].clip(lower=1),
                 rzt=d["rz_targets"] / d["team_rz_targets"].clip(lower=1), rzc=d["rz_carries"] / d["team_rz_carries"].clip(lower=1))
    prof = _wavg(d, ["tsh", "csh", "rzt", "rzc"], "player_id")
    tot = d.groupby("player_id")[["targets", "receptions", "receiving_yards", "carries", "rushing_yards", "attempts"]].sum()
    info = d.sort_values("widx").groupby("player_id")[["player_display_name", "position"]].last()
    games_recent = d.groupby("player_id")["ago"].min()
    prof = prof.join(tot).join(info).join(games_recent.rename("last_ago"))
    prof = prof[prof["position"].isin(SKILL)]
    pos = prof["position"]
    lg_cr = pos.map(lp.pos_catch_rate).fillna(0.65)
    lg_ypr = pos.map(lp.pos_ypr).fillna(10.5)
    lg_ypc = pos.map(lp.pos_ypc).fillna(4.2)
    prof["catch_rate"] = (prof["receptions"] + 30 * lg_cr) / (prof["targets"] + 30)
    prof["ypr"] = (prof["receiving_yards"] + 20 * lg_ypr) / (prof["receptions"] + 20)
    prof["ypc"] = (prof["rushing_yards"] + 40 * lg_ypc) / (prof["carries"] + 40)
    # red-zone share shrunk toward overall share
    prof["rz_t"] = 0.5 * prof["rzt"] + 0.5 * prof["tsh"]
    prof["rz_c"] = 0.5 * prof["rzc"] + 0.5 * prof["csh"]
    # QB: only the starter throws and keeps his scramble share; other QBs removed
    is_qb = prof["position"] == "QB"
    if starter_qb is not None:
        prof = prof[~is_qb | (prof.index == starter_qb)]
    # injured / inactive players removed; their shares are redistributed to the players who remain
    prof = prof[~prof.index.isin(set(exclude_ids))]
    if prof.empty:
        return prof
    for col in ["tsh", "csh", "rz_t", "rz_c"]:
        s = prof[col].sum()
        prof[col] = prof[col] * (TRACKED_SHARE / s) if s > 0 else 0
    return prof


def team_volume(tw, team, cut, season):
    d = tw[(tw["team"] == team) & (tw["widx"] < cut) & (tw["season"] >= season - 1)].sort_values("widx")
    if d.empty:
        return 34.0, 26.0
    return float(d["att"].ewm(halflife=6).mean().iloc[-1]), float(d["car"].ewm(halflife=6).mean().iloc[-1])


# ----------------------------------------------------------------- simulation
def simulate_game(ctx, lp, mdist, tdist, n=N_SIMS, seed=0):
    """ctx: dict with home/away team, final_margin, final_total, profiles, volumes, defense factors, wind.
    Returns {player_id: {stat: np.array(n)}} plus 'meta'."""
    rng = np.random.default_rng(seed)
    margin = mdist.sample(ctx["final_margin"], n, rng).astype(float)
    total = tdist.sample(ctx["final_total"], n, rng).astype(float)
    # make points consistent with margin and total, keep within football reason
    total = np.maximum(total, np.abs(margin))
    pts = {"home": (total + margin) / 2, "away": (total - margin) / 2}
    exp_m = {"home": ctx["final_margin"], "away": -ctx["final_margin"]}
    sim_m = {"home": margin, "away": -margin}
    out = {}
    td_cols, td_ids = [], []
    windy = ctx.get("wind", 0) > WIND_THRESHOLD_MPH
    for side, opp in [("home", "away"), ("away", "home")]:
        prof = ctx[f"{side}_profiles"]
        if prof is None or prof.empty:
            continue
        att_prior, car_prior = ctx[f"{side}_volume"]
        vols = {}
        for c, prior in [("att", att_prior), ("car", car_prior)]:
            beta, script, noise = lp.vol[c]
            mean = beta[0] + beta[1] * prior + beta[2] * exp_m[side] + beta[3] * ctx["total_line"]
            v = mean + script * (sim_m[side] - exp_m[side]) + rng.normal(0, noise, n)
            vols[c] = np.clip(np.round(v), 8, 75).astype(int)
        dfac = ctx[f"{opp}_def"]
        opp_team = ctx[f"{opp}_team"]
        # --- receiving
        tsh = prof["tsh"].values
        p_t = np.append(tsh, max(1 - tsh.sum(), 0.0))
        n_tgt = rng.binomial(vols["att"], min(lp.tgt_per_att, 1.0))
        targets = rng.multinomial(n_tgt, p_t / p_t.sum())       # (n, players+1)
        pass_yds = np.zeros(n)
        for j, (pid, r) in enumerate(prof.iterrows()):
            if r["tsh"] <= 0:
                continue
            rec = rng.binomial(targets[:, j], r["catch_rate"])
            shape, _ = lp.catch.get(r["position"], lp.catch.get("WR"))
            fac = dfac.get(f"rec_{r['position']}", {}).get(opp_team, 1.0) * (lp.wind_factor if windy else 1.0)
            mean_ypr = r["ypr"] * fac
            yds = np.where(rec > 0, rng.gamma(np.maximum(shape * rec, 1e-9), mean_ypr / shape), 0.0)
            out.setdefault(pid, {})["receptions"] = rec
            out[pid]["receiving_yards"] = yds
            pass_yds += yds
        # targets to players we don't track: league-average completion and yards
        other_rec = rng.binomial(targets[:, -1], lp.other_catch_rate)
        shp = lp.catch["WR"][0]
        pass_yds += np.where(other_rec > 0, rng.gamma(np.maximum(shp * other_rec, 1e-9), lp.other_ypr / shp), 0)
        # --- rushing
        csh = prof["csh"].values
        p_c = np.append(csh, max(1 - csh.sum(), 0.0))
        carries = rng.multinomial(vols["car"], p_c / p_c.sum())
        for j, (pid, r) in enumerate(prof.iterrows()):
            if r["csh"] <= 0:
                continue
            k, th, _ = lp.carry.get(r["position"], lp.carry.get("RB"))
            mean_ypc = r["ypc"] * dfac["rush"].get(opp_team, 1.0)
            shift = k * th - mean_ypc
            nc = carries[:, j]
            yds = np.where(nc > 0, rng.gamma(np.maximum(k * nc, 1e-9), th) - shift * nc, 0.0)
            out.setdefault(pid, {})["rushing_yards"] = yds
            out[pid]["carries"] = nc
        qb = prof.index[prof["position"] == "QB"]
        if len(qb):
            out.setdefault(qb[0], {})["passing_yards"] = pass_yds
        # --- touchdowns
        lam = np.clip(pts[side], 0, None) * lp.td_per_pt
        tds = rng.poisson(lam)
        n_pass = rng.binomial(tds, lp.pass_td_share)
        n_rush = tds - n_pass
        rz_t = prof["rz_t"].values
        rz_c = prof["rz_c"].values
        pt = np.append(rz_t, max(1 - rz_t.sum(), 0.0))
        pc = np.append(rz_c, max(1 - rz_c.sum(), 0.0))
        rec_td = rng.multinomial(n_pass, pt / pt.sum())
        rush_td = rng.multinomial(n_rush, pc / pc.sum())
        cnt = rec_td + rush_td                                  # (n, players + "other")
        for j, pid in enumerate(prof.index):
            out.setdefault(pid, {})["anytime_td"] = (cnt[:, j] > 0).astype(float)
            out[pid]["td_count"] = cnt[:, j].astype(float)
        # defensive / special-teams TDs (count toward "first TD" markets, never to an offensive player)
        dst = rng.poisson(lp.dst_td_per_team, n)
        td_cols.append(np.column_stack([cnt, dst]))
        td_ids.extend(list(prof.index) + [None, None])
    # first TD of the game: TD order inside a game is treated as random, so each TD is equally likely to be first
    if td_cols:
        allc = np.hstack(td_cols)
        tot_td = allc.sum(axis=1)
        r = np.floor(rng.random(n) * np.maximum(tot_td, 1)).astype(int)
        first_idx = np.argmax(np.cumsum(allc, axis=1) > r[:, None], axis=1)
        first_idx = np.where(tot_td > 0, first_idx, -1)
        for j, pid in enumerate(td_ids):
            if pid is not None and pid in out:
                out[pid]["first_td"] = (first_idx == j).astype(float)
    out["meta"] = {"margin": margin, "total": total}
    return out


def prob_over(sims, line):
    """P(over), P(push) from simulated values."""
    s = np.round(sims, 0) if not float(line).is_integer() else np.round(sims, 0)
    over = float(np.mean(s > line))
    push = float(np.mean(s == line)) if float(line).is_integer() else 0.0
    return over, push


def price_parlay(sim_out, legs):
    """legs: list of (player_id, stat, 'over'/'under', line). Probability ALL hit, from the same simulations,
    so correlation is built in (never multiply legs as if independent)."""
    ok = None
    for pid, stat, side, line in legs:
        v = np.round(sim_out[pid][stat], 0)
        hit = v > line if side == "over" else v < line
        ok = hit if ok is None else ok & hit
    return float(ok.mean())
