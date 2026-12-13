"""Scoring helpers shared by the game and prop backtests: win rate, ROI, streaks, Brier, calibration."""
import numpy as np
import pandas as pd

from .config import (CALIB_BUCKETS, CLV_MIN_BETS, FLAG_MIN_EDGE, FLAG_MIN_PROB, PROVEN_MAX_GAP,
                     PROVEN_MIN_BETS, STRONG_MIN_EDGE, STRONG_MIN_PROB)
from .odds_math import profit_per_unit


def profit(df):
    """Units won per bet at the real posted odds. Push = 0."""
    pr = np.where(df["won"] == 1, profit_per_unit(df["odds"].values), -1.0)
    return np.where(df["won"].isna(), 0.0, pr)


def max_losing_streak(won):
    best = cur = 0
    for w in won:
        if w == 0:
            cur += 1
            best = max(best, cur)
        elif w == 1:
            cur = 0
    return best


def summarize(df, prob_col="model_prob", label=""):
    d = df[df["odds"].notna()]
    graded = d[d["won"].notna()]
    if len(graded) == 0:
        return {"strategy": label, "bets": 0}
    pr = profit(d)
    return {
        "strategy": label, "bets": len(graded),
        "win_rate": graded["won"].mean(),
        "avg_breakeven": graded["breakeven"].mean(),
        "roi": pr.sum() / max(len(d), 1),
        "units": pr.sum(),
        "max_losing_streak": max_losing_streak(d.sort_values(["gameday", "game_id"])["won"].tolist()),
        "brier": float(np.mean((graded[prob_col] - graded["won"]) ** 2)) if prob_col in graded else np.nan,
    }


def calibration_table(sides):
    """sides: one row per bet with model_prob >= 0.5 and graded result."""
    rows = []
    g = sides[sides["won"].notna()]
    for lo, hi in CALIB_BUCKETS:
        b = g[(g["model_prob"] >= lo) & (g["model_prob"] < hi)]
        n = len(b)
        pred = b["model_prob"].mean() if n else np.nan
        act = b["won"].mean() if n else np.nan
        proven = bool(n >= PROVEN_MIN_BETS and abs(act - pred) <= PROVEN_MAX_GAP)
        rows.append({"bucket": f"{int(lo*100)}-{int(hi*100) if hi < 1 else ''}%".replace("-%", "%+"),
                     "lo": lo, "hi": hi, "bets": n, "predicted": pred, "actual": act, "proven": proven})
    return pd.DataFrame(rows)


def proven_band(prob, calib):
    for _, r in calib.iterrows():
        if r["lo"] <= prob < r["hi"]:
            return bool(r["proven"])
    return False


def apply_flags(df, calib):
    df = df.copy()
    df["flag"] = (df["edge"] >= FLAG_MIN_EDGE) & (df["model_prob"] >= FLAG_MIN_PROB)
    df["band_proven"] = df["model_prob"].apply(lambda p: proven_band(p, calib))
    df["strong"] = df["flag"] & (df["edge"] >= STRONG_MIN_EDGE) & (df["model_prob"] >= STRONG_MIN_PROB) & df["band_proven"]
    return df


def beat_close(flagged):
    """Backtest stand-in for closing-line value (see README): did our flagged sides win more often than
    the closing no-vig price said they would? Positive = we beat the closing number."""
    g = flagged[flagged["won"].notna() & flagged["fair_prob"].notna()]
    n = len(g)
    val = float(g["won"].mean() - g["fair_prob"].mean()) if n else float("nan")
    se = float(np.sqrt(g["fair_prob"].mean() * (1 - g["fair_prob"].mean()) / n)) if n else float("nan")
    edge_found = bool(n >= CLV_MIN_BETS and val > 0)
    return {"bets": n, "beat_close": val, "std_error": se, "edge_found": edge_found}


def calibration_chart(calib, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5), dpi=120)
    ax.plot([0.5, 0.8], [0.5, 0.8], color="#9aa0a6", lw=1, ls="--", label="Perfect calibration")
    c = calib.dropna(subset=["actual"])
    colors = ["#1a7f37" if p else "#cf222e" for p in c["proven"]]
    ax.scatter(c["predicted"], c["actual"], s=np.clip(c["bets"], 20, 400), c=colors, zorder=3)
    for _, r in c.iterrows():
        ax.annotate(f"{r['bucket']}\n n={r['bets']}", (r["predicted"], r["actual"]), textcoords="offset points",
                    xytext=(8, -4), fontsize=8)
    ax.set_xlabel("Model predicted win probability")
    ax.set_ylabel("Actual win rate in test seasons")
    ax.set_title(title, fontsize=10)
    ax.text(0.02, 0.98, "green = proven (100+ bets, within 3 pts)\nred = not proven", transform=ax.transAxes,
            va="top", fontsize=8)
    ax.set_xlim(0.48, 0.85)
    ax.set_ylim(0.3, 0.95)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
