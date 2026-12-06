"""Holdout test of calibrated baselines (calib.py): fit 2023-24 (+ walk-forward 2025 weeks < w), test 2025.
Usage: PYTHONPATH=. python3 -m ffgraph.backtest_calib [test_season]"""
import os, sys, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
from . import calib, backtest
from .names import norm

VARIANTS = {"QB": [["base"], ["base", "imp"]],
            "RB": [["base"], ["base", "snap_b"], ["base", "car_b", "tgt_b"], ["base", "snap_b", "car_b", "tgt_b"]],
            "WR": [["base"], ["base", "tgt_b"], ["base", "tgt_b", "snap_b"]],
            "TE": [["base"], ["base", "tgt_b"], ["base", "tgt_b", "snap_b"]]}


def predict(r, test, cols, p, walk=True):
    out = []
    for w in sorted(r[r.season == test].week.unique()):
        tr = r[(r.pos == p) & ((r.season < test) | ((r.season == test) & (r.week < w) & walk))]
        tr = tr[tr.season >= test - 2]
        b = np.linalg.lstsq(calib._X(tr, cols), tr.half.values, rcond=None)[0]
        te = r[(r.pos == p) & (r.season == test) & (r.week == w)]
        out.append(pd.Series(np.clip(calib._X(te, cols) @ b, 0, None), index=te.index))
    return pd.concat(out)


def boot(d, n=2000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def wk_rho(df, col):
    v = [spearmanr(g[col], g.half)[0] for _, g in df.groupby("week") if len(g) >= 8]
    return float(np.nanmean(v))


def main(test=2025):
    r = calib.build_rows(tuple(range(test - 2, test + 1)))
    r = r[r.n_games >= 3].copy()                       # same eval population as backtest.run
    fp = backtest.fp_archive(test)
    r["nk"] = r.name.map(norm)
    res, best = {}, {}
    for p, vs in VARIANTS.items():
        q = r[(r.pos == p) & (r.season == test)].copy()
        for cols in vs[1:]:
            q["+".join(cols)] = predict(r, test, cols, p)
            q["static:" + "+".join(cols)] = predict(r, test, cols, p, walk=False)
        q["base_ols"] = predict(r, test, ["base"], p)
        rel = q[q.base >= 8]
        m = q.merge(fp, on=["week", "nk", "team", "pos"], how="inner") if fp is not None else None
        if m is not None and len(m):
            m["lecr"] = np.log(m.ecr)
            m["ecr_pts"] = np.polyval(np.polyfit(m.lecr, m.half, 2), m.lecr)  # ECR -> points (in-sample map)
        pr = {}
        for c in ["base", "base_ols"] + [k for k in q.columns if "+" in k]:
            e = (q.half - q[c]).abs(); e0 = (q.half - q.base).abs()
            er = (rel.half - rel[c]).abs(); er0 = (rel.half - rel.base).abs()
            d = dict(n=len(q), mae=float(e.mean()), mae_ci_vs_raw=boot(e0 - e), n_rel=len(rel), mae_rel=float(er.mean()),
                     mae_rel_ci_vs_raw=boot(er0 - er), rho_week=wk_rho(q, c))
            if m is not None and len(m):
                bl = 0.5 * m.ecr_pts + 0.5 * m[c]
                d.update(n_ecr=len(m), rho_model_on_ecr_set=wk_rho(m, c), rho_ecr=wk_rho(m.assign(x=-m.ecr), "x"),
                         rho_blend=wk_rho(m.assign(x=bl), "x"), mae_blend=float((m.half - bl).abs().mean()),
                         mae_ecr=float((m.half - m.ecr_pts).abs().mean()))
            pr[c] = d
        res[p] = pr
    json.dump(res, open(os.path.join(backtest.OUT, f"backtest_{test}_calib_metrics.json"), "w"), indent=1)
    rows = [dict(pos=p, model=c, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if "ci" not in k},
                 ci_all=[round(x, 3) for x in d["mae_ci_vs_raw"]], ci_rel=[round(x, 3) for x in d["mae_rel_ci_vs_raw"]])
            for p, pr in res.items() for c, d in pr.items()]
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))
    return res


def pipeline(test=2025):
    """Full production pipeline before vs after: v1 graph-adjusted projections (backtest_<test>_resid_rows.csv,
    walk-forward edge betas) with the raw vs calibrated baseline underneath the same log-adjustment."""
    r = calib.add_extra(calib.add_opp(calib.build_rows(tuple(range(test - 2, test + 1)))))  # x_imp/x_q/x_seed after add_opp
    cal = []
    for p, cols in calib.FEATS.items():
        q = r[(r.pos == p) & (r.season == test)]
        cal.append(pd.DataFrame(dict(season=q.season, week=q.week, gsis_id=q.gsis_id, base_cal=predict(r, test, cols, p))))
    cal = pd.concat(cal)
    bt = pd.read_csv(os.path.join(backtest.OUT, f"backtest_{test}_resid_rows.csv"))
    bt = bt[bt.pos.isin(list(calib.FEATS))].merge(cal, on=["season", "week", "gsis_id"], how="left")
    bt["base_cal"] = bt.base_cal.fillna(bt.base)
    bt["adj_cal"] = bt.base_cal * np.exp(bt.log_adj)
    fp = backtest.fp_archive(test)
    bt["nk"] = bt.name.map(norm)
    rows = []
    for p, g in list(bt.groupby("pos")) + [("ALL", bt)]:
        e0 = (g.half - g.adj).abs(); e1 = (g.half - g.adj_cal).abs()
        rho = lambda c: float(np.nanmean([spearmanr(x[c], x.half)[0] for _, x in g.groupby(["week", "pos"]) if len(x) >= 8]))
        d = dict(pos=p, n=len(g), mae_before=e0.mean(), mae_after=e1.mean(), dmae_ci=boot(e0 - e1),
                 mae_rel_before=e0[g.base >= 8].mean(), mae_rel_after=e1[g.base >= 8].mean(),
                 rho_before=rho("adj"), rho_after=rho("adj_cal"))
        m = g.merge(fp, on=["week", "nk", "team", "pos"], how="inner")
        if len(m):
            m["lecr"] = np.log(m.ecr)
            m["ecr_pts"] = np.nan
            for _, x in m.groupby("pos"):
                m.loc[x.index, "ecr_pts"] = np.polyval(np.polyfit(x.lecr, x.half, 2), x.lecr)
            rr = lambda c: float(np.nanmean([spearmanr(x[c], x.half)[0] for _, x in m.groupby(["week", "pos"]) if len(x) >= 8]))
            m["bl0"] = 0.5 * m.ecr_pts + 0.5 * m.adj; m["bl1"] = 0.5 * m.ecr_pts + 0.5 * m.adj_cal; m["ne"] = -m.ecr
            d.update(n_ecr=len(m), rho_ecr=rr("ne"), rho_blend_before=rr("bl0"), rho_blend_after=rr("bl1"),
                     mae_ecr=(m.half - m.ecr_pts).abs().mean(), mae_blend_before=(m.half - m.bl0).abs().mean(),
                     mae_blend_after=(m.half - m.bl1).abs().mean())
        rows.append(d)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(backtest.OUT, f"backtest_{test}_calib_pipeline.csv"), index=False)
    bt.to_csv(os.path.join(backtest.OUT, f"backtest_{test}_calib_rows.csv"), index=False)
    return t


if __name__ == "__main__":
    s = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
    main(s)
    pd.set_option("display.width", 250); print(pipeline(s).round(3).to_string(index=False))
