"""Holdout test of opponent features (oppd.py) on top of the production calibrated baseline (calib.FEATS).
Fit on test-2..test-1 (+ walk-forward test-season weeks < w; 'static' = no walk-forward), test on `test`.
Usage: PYTHONPATH=. python3 -m ffgraph.backtest_oppd 2025 2024"""
import os, sys, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
from . import calib, backtest, oppd
from .backtest_calib import boot, wk_rho
from .names import norm

ADD = {"dvp_oe": ["x_dvp_oe"], "dvp_pts": ["x_dvp_pts"], "dvp_epa": ["x_dvp_epa"],
       "inj_all": ["x_out_all"], "inj_grp": [f"x_out_{g}" for g in oppd.GROUPS],
       "inj_all+team": ["x_out_all", "x_team_all"], "inj_grp+team": [f"x_out_{g}" for g in oppd.GROUPS] + ["x_team_all"]}


def predict(r, test, cols, p, walk=True):
    out = []
    for w in sorted(r[r.season == test].week.unique()):
        tr = r[(r.pos == p) & (r.season >= test - 2) & ((r.season < test) | ((r.season == test) & (r.week < w) & walk))]
        b = np.linalg.lstsq(calib._X(tr, cols), tr.half.values, rcond=None)[0]
        te = r[(r.pos == p) & (r.season == test) & (r.week == w)]
        out.append(pd.Series(np.clip(calib._X(te, cols) @ b, 0, None), index=te.index))
    return pd.concat(out)


def rows_for(test):
    # add_opp/attach rebuilds x_* opponent terms and drops extras; add_extra then adds x_imp, x_q, x_seed.
    r = calib.add_extra(calib.add_opp(calib.build_rows(tuple(range(test - 2, test + 1)))))
    r = r[r.n_games >= 3].copy()
    xc = [c for c in r if c.startswith("x_")]
    r[xc] = r[xc].fillna(0)
    return r


def main(test=2025, add=ADD):
    r = rows_for(test)
    fp = backtest.fp_archive(test)
    r["nk"] = r.name.map(norm)
    res = {}
    for p, base_cols in calib.FEATS.items():
        q = r[(r.pos == p) & (r.season == test)].copy()
        models = {"prod": base_cols, **{k: base_cols + v for k, v in add.items()}}
        for k, cols in models.items():
            q[k] = predict(r, test, cols, p)
            q["static:" + k] = predict(r, test, cols, p, walk=False)
        m = q.merge(fp, on=["week", "nk", "team", "pos"], how="inner") if fp is not None else None
        if m is not None and len(m):
            m["lecr"] = np.log(m.ecr)
            m["ecr_pts"] = np.polyval(np.polyfit(m.lecr, m.half, 2), m.lecr)
        pr = {}
        e0 = (q.half - q["prod"]).abs()
        for k in list(models) + ["static:" + k for k in models]:
            e = (q.half - q[k]).abs()
            d = dict(n=len(q), mae=float(e.mean()), dmae_ci_vs_prod=boot(e0 - e), rho=wk_rho(q, k))
            if m is not None and len(m):
                bl = 0.5 * m.ecr_pts + 0.5 * m[k]
                d.update(n_ecr=len(m), rho_model_ecrset=wk_rho(m, k), rho_ecr=wk_rho(m.assign(x=-m.ecr), "x"),
                         rho_blend=wk_rho(m.assign(x=bl), "x"), mae_model_ecrset=float((m.half - m[k]).abs().mean()),
                         mae_blend=float((m.half - bl).abs().mean()), mae_ecr=float((m.half - m.ecr_pts).abs().mean()))
            pr[k] = d
        res[p] = pr
        q.to_csv(os.path.join(backtest.OUT, f"backtest_{test}_oppd_rows_{p}.csv"), index=False)
    json.dump(res, open(os.path.join(backtest.OUT, f"backtest_{test}_oppd_metrics.json"), "w"), indent=1)
    t = pd.DataFrame([dict(pos=p, model=k, **{a: (round(b, 4) if isinstance(b, float) else b) for a, b in d.items() if "ci" not in a},
                           ci=[round(x, 3) for x in d["dmae_ci_vs_prod"]]) for p, pr in res.items() for k, d in pr.items()])
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(test); print(t.to_string(index=False))
    return res


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["2025", "2024"]):
        main(int(s))


def decide(tests=(2025, 2024), tol=0.0):
    """Keep (pos, variant) only if on every holdout (walk-forward): MAE down and rho not down, or rho up and MAE not up."""
    M = {t: json.load(open(os.path.join(backtest.OUT, f"backtest_{t}_oppd_metrics.json"))) for t in tests}
    rows = []
    for p in calib.FEATS:
        for k in ADD:
            d = dict(pos=p, variant=k)
            ok = True
            for t in tests:
                a, b = M[t][p]["prod"], M[t][p][k]
                dm, dr = b["mae"] - a["mae"], b["rho"] - a["rho"]
                d.update({f"mae_{t}": f'{a["mae"]:.3f}->{b["mae"]:.3f}', f"rho_{t}": f'{a["rho"]:.3f}->{b["rho"]:.3f}',
                          f"rhoE_{t}": f'{a["rho_model_ecrset"]:.3f}->{b["rho_model_ecrset"]:.3f}',
                          f"blend_{t}": f'{a["rho_blend"]:.3f}->{b["rho_blend"]:.3f}'})
                ok &= (dm < -tol and dr >= 0) or (dr > tol and dm <= 0)
            d["passes_both"] = ok
            rows.append(d)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(backtest.OUT, "oppd_decision.csv"), index=False)
    return t


def pipeline(test=2025):
    """Full production pipeline (v1 graph log-adjustment on top, backtest_<test>_resid_rows.csv): calibrated baseline
    before (calib.PRE_OPPD_FEATS) vs after (calib.FEATS with kept opponent terms)."""
    from scipy.stats import spearmanr
    r = rows_for(test)
    cal = []
    for p in calib.FEATS:
        q = r[(r.pos == p) & (r.season == test)]
        cal.append(pd.DataFrame(dict(season=q.season, week=q.week, gsis_id=q.gsis_id,
                                     b0=predict(r, test, calib.PRE_OPPD_FEATS[p], p), b1=predict(r, test, calib.FEATS[p], p))))
    cal = pd.concat(cal)
    bt = pd.read_csv(os.path.join(backtest.OUT, f"backtest_{test}_resid_rows.csv"))
    bt = bt[bt.pos.isin(list(calib.FEATS))].merge(cal, on=["season", "week", "gsis_id"], how="inner")
    bt["a0"] = bt.b0 * np.exp(bt.log_adj); bt["a1"] = bt.b1 * np.exp(bt.log_adj)
    fp = backtest.fp_archive(test); bt["nk"] = bt.name.map(norm)
    rows = []
    for p, g in list(bt.groupby("pos")) + [("ALL", bt)]:
        rho = lambda x, c: float(np.nanmean([spearmanr(z[c], z.half)[0] for _, z in x.groupby(["week", "pos"]) if len(z) >= 8]))
        e0, e1 = (g.half - g.a0).abs(), (g.half - g.a1).abs()
        d = dict(pos=p, n=len(g), mae_before=e0.mean(), mae_after=e1.mean(), dmae_ci=boot(e0 - e1), rho_before=rho(g, "a0"), rho_after=rho(g, "a1"))
        m = g.merge(fp, on=["week", "nk", "team", "pos"], how="inner")
        m["lecr"] = np.log(m.ecr); m["ecr_pts"] = np.nan
        for _, x in m.groupby("pos"):
            m.loc[x.index, "ecr_pts"] = np.polyval(np.polyfit(x.lecr, x.half, 2), x.lecr)
        m["bl0"] = 0.5 * m.ecr_pts + 0.5 * m.a0; m["bl1"] = 0.5 * m.ecr_pts + 0.5 * m.a1; m["ne"] = -m.ecr
        d.update(n_ecr=len(m), rho_ecr=rho(m, "ne"), rho_model_ecrset_before=rho(m, "a0"), rho_model_ecrset_after=rho(m, "a1"),
                 rho_blend_before=rho(m, "bl0"), rho_blend_after=rho(m, "bl1"), mae_ecr=(m.half - m.ecr_pts).abs().mean(),
                 mae_blend_before=(m.half - m.bl0).abs().mean(), mae_blend_after=(m.half - m.bl1).abs().mean())
        rows.append(d)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(backtest.OUT, f"backtest_{test}_oppd_pipeline.csv"), index=False)
    return t
