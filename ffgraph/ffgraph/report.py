"""Markdown summary of a weekly run."""
import os, json, sys
import numpy as np, pandas as pd
from .names import norm
from . import data
OUT = os.path.join(data.ROOT, "out")
COLS = ["player_name", "team", "pos", "ecr_pos_rank", "graph_pos_rank", "rank_diff", "graph_rank_move", "r2p_pts", "base",
        "adj", "n_games", "inj_status", "drivers"]


def md(df):
    df = df.copy()
    for c in ["ecr_pos_rank", "graph_pos_rank", "rank_diff", "graph_rank_move", "n_games"]:
        df[c] = df[c].map(lambda x: "" if pd.isna(x) else f"{int(x):+d}" if c in ("rank_diff", "graph_rank_move") else f"{int(x)}")
    for c in ["base", "adj"]:
        df[c] = df[c].map(lambda x: "" if pd.isna(x) else f"{x:.1f}")
    df = df.fillna("")
    h = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return h + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values) + "\n"


def make(season=2026, week=8, tags=("", "_lamar_out")):
    L = [f"# Week {week} {season} graph-adjusted projections vs FantasyPros ECR\n",
         "rank_diff = ECR pos rank - graph pos rank (+ means the model likes the player more than ECR). "
         "graph_rank_move = rank change caused by the injury graph alone (vs trailing baseline). base/adj = half-PPR pts "
         "(K: standard kicker pts). r2p_pts = FantasyPros rank-to-points.\n"]
    m = pd.read_csv(os.path.join(OUT, f"week{week:02d}_{season}_vs_ecr.csv"))
    m["a"] = m.rank_diff.abs()
    f = m[m.flag & ~m.already_played.fillna(False).astype(bool)]
    healthy = f[f.inj_status.isna() | (f.inj_status == "Active")].sort_values("a", ascending=False)
    L.append(f"## Biggest disagreements with ECR (no injury tag, game not yet played; |diff|>=6 within top-N) - {len(healthy)} flagged\n")
    L.append(md(healthy[COLS].head(15)))
    tagged = f[~(f.inj_status.isna() | (f.inj_status == "Active"))].sort_values("a", ascending=False)
    L.append("\n## Disagreements on injury-tagged players (ECR is pricing in availability risk; model assumes they play unless OUT/D/IR)\n")
    L.append(md(tagged[COLS].head(10)))
    mv = m[m.in_top & (m.graph_rank_move.abs() >= 3) & ~m.already_played.fillna(False).astype(bool)].copy()
    mv["b"] = mv.graph_rank_move.abs()
    L.append("\n## Where the injury graph itself moved a top-N player >=3 spots\n")
    L.append(md(mv.sort_values("b", ascending=False)[COLS].head(15)))
    ro = json.load(open(os.path.join(data.ROOT, "roster.json")))
    for t in tags:
        mm = pd.read_csv(os.path.join(OUT, f"week{week:02d}_{season}{t}_vs_ecr.csv"))
        keys = {(norm(n), tm) for n, tm, p in ro["players"]}
        sel = mm[[(k, tm) in keys or (norm(k.replace(" jr", "")), tm) in keys for k, tm in zip(mm.nk, mm.team)]]
        L.append(f"\n## {ro['team']} roster{' - scenario: Lamar Jackson OUT' if t else ' - current injury report'}\n")
        L.append(md(sel[COLS]))
        bal = mm[(mm.team == "BAL") & (mm.ecr_pos_rank <= 60)]
        L.append(f"\n### Ravens{' (Lamar OUT scenario)' if t else ' (current report)'}\n")
        L.append(md(bal[COLS]))
    open(os.path.join(OUT, f"week{week:02d}_{season}_report.md"), "w").write("\n".join(L))
    return "\n".join(L)


if __name__ == "__main__":
    print(make())
