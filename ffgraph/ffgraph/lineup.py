"""Start/sit helper: best lineup for your roster from this week's model projections.

    python -m ffgraph.lineup --week 13 [--season 2026] [--tag ""]

Reads out/week<WW>_<season><tag>_projections.csv (written by ffgraph.week) and the roster file, fills the slots from
config.yaml greedily (most constrained slots first), and prints each choice with the injury-graph adjustment that
moved it. K/DST are only filled if projections exist for them (DST is not modelled).
"""
import os, argparse
import pandas as pd
from . import config, data
from .names import norm
from .leagues.manual import load_roster_file

ORDER = ["QB", "RB", "WR", "TE", "K", "RB_WR", "WR_TE", "FLEX", "SUPERFLEX"]   # least -> most flexible


def roster_projections(week, season=None, tag=""):
    season = season or config.default_season()
    p = pd.read_csv(os.path.join(data.ROOT, "out", f"week{week:02d}_{season}{tag}_projections.csv"))
    ro = load_roster_file(config.roster_path())
    keys = {(norm(n), t) for n, t, pos in ro["players"]} | {(norm(n.replace(" Jr.", "")), t) for n, t, pos in ro["players"]}
    p["nk"] = p["name"].map(norm)
    mine = p[[(k, t) in keys for k, t in zip(p.nk, p.team)]].copy()
    mine["proj"] = mine.adj.fillna(0.0)
    mine.loc[mine.is_out.astype(bool), "proj"] = 0.0
    return mine, ro


def best_lineup(mine, slots):
    chosen, used = [], set()
    for slot in ORDER:
        for _ in range(int(slots.get(slot, 0))):
            ok = config.SLOT_ELIGIBLE[slot]
            c = mine[mine.pos.isin(ok) & ~mine.gsis_id.isin(used)].sort_values("proj", ascending=False)
            if len(c):
                r = c.iloc[0]; used.add(r.gsis_id); chosen.append((slot, r))
    bench = mine[~mine.gsis_id.isin(used)].sort_values("proj", ascending=False)
    return chosen, bench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = config.load()
    mine, ro = roster_projections(a.week, a.season, a.tag)
    chosen, bench = best_lineup(mine, cfg["slots"])
    print(f"{ro['team']} - week {a.week} lineup ({cfg['scoring']['preset']} scoring)\n")
    print(f"{'slot':10}{'player':22}{'pos':4}{'team':5}{'base':>6}{'proj':>6}  {'status':13}why")
    for slot, r in chosen:
        why = r.drivers if isinstance(r.drivers, str) else ""
        print(f"{slot:10}{r['name'][:21]:22}{r.pos:4}{r.team:5}{r.base:6.1f}{r.proj:6.1f}  {str(r.inj_status if isinstance(r.inj_status, str) else 'Active'):13}{why}")
    print("\nbench / out:")
    for _, r in bench.iterrows():
        print(f"  {r['name'][:21]:22}{r.pos:4}{r.team:5}{r.base:6.1f}{r.proj:6.1f}  {'OUT' if r.is_out else ''}")


if __name__ == "__main__":
    main()
