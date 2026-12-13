"""Key-injury features: how much snap share each team is missing at key position groups.

Uses the official injury report for that week (published before kickoff): players listed
Out or Doubtful are treated as missing. Each missing player is weighted by his snap share
in his team's PREVIOUS games (so a backup counts for little, a full-time starter for a lot).
"""
import re

import numpy as np
import pandas as pd

GROUPS = {
    "ol": {"T", "G", "C", "OL", "OT", "OG"},
    "wr": {"WR"},
    "edge": {"DE", "OLB", "EDGE"},
    "cb": {"CB", "DB"},
}
MISSING = {"Out", "Doubtful"}


def norm_name(n):
    n = str(n).lower()
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", n)
    return re.sub(r"[^a-z]", "", n)


def latest_share_table(snaps_hist, season, week):
    """Each player's average snap share in games before (season, week) this season; position from snaps."""
    s = snaps_hist[(snaps_hist["season"] == season) & (snaps_hist["week"] < week)].copy()
    if s.empty:  # week 1: use last season
        s = snaps_hist[snaps_hist["season"] == season - 1].copy()
    s["pct"] = np.maximum(s["offense_pct"].fillna(0), s["defense_pct"].fillna(0))
    s["key"] = s["player"].map(norm_name)
    return s.groupby(["team", "key"]).agg(pct=("pct", "mean"), off_pct=("offense_pct", "mean"),
                                         position=("position", "last")).reset_index()


def team_injury_features(injuries, snaps):
    """Rows: season, week, team, inj_ol, inj_wr, inj_edge, inj_cb (sum of missing snap share)."""
    inj = injuries[injuries["report_status"].isin(MISSING)].copy()
    inj["key"] = inj["full_name"].map(norm_name)
    out = []
    for (season, week), grp in inj.groupby(["season", "week"]):
        tab = latest_share_table(snaps, season, week)
        if tab.empty:
            continue
        m = grp.merge(tab, on=["team", "key"], how="inner")
        m["position"] = m["position_y"].fillna(m["position_x"]) if "position_y" in m else m["position"]
        # top-2 WRs by offensive snap share for each team
        wr = tab[tab["position"] == "WR"].sort_values("off_pct", ascending=False).groupby("team").head(2)
        top_wr = set(zip(wr["team"], wr["key"]))
        for team, g in m.groupby("team"):
            row = {"season": season, "week": week, "team": team}
            for name, pos in GROUPS.items():
                sel = g[g["position"].isin(pos)]
                if name == "wr":
                    sel = sel[sel["key"].map(lambda k: (team, k) in top_wr).astype(bool)]
                row[f"inj_{name}"] = float(sel["pct"].sum())
            out.append(row)
    return pd.DataFrame(out)
