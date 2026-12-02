"""Walk-forward comparison: baseline vs v1 (role-pair residual model) vs v2 (trait-conditioned + player/pair-specific,
absence AND return edges). Train for week w of test season = all prior seasons in TRAIN + test-season weeks < w."""
import os, json, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
from . import data, model, backtest, resid, resid2
from .names import norm

OUT = backtest.OUT
TAG = "_v1_season_all"


def prepare(season, weeks=range(1, 19), force=False):
    f = os.path.join(OUT, f"backtest_{season}_v2_edges.csv")
    rows = pd.read_csv(os.path.join(OUT, f"backtest_{season}{TAG}_rows.csv"))
    rows = rows[rows.week.isin(list(weeks))]
    if os.path.exists(f) and not force:
        e = pd.read_csv(f)
        return rows, e[e.week.isin(list(weeks))]
    fr = f.replace(".csv", "_raw.csv")
    if os.path.exists(fr) and not force:
        e = resid2.attach_traits(pd.read_csv(fr)); e.to_csv(f, index=False); return rows, e
    ab = pd.read_csv(os.path.join(OUT, f"backtest_{season}{TAG}_edges_applied.csv")).dropna(subset=["log_factor"])
    ab = ab[ab.week.isin(list(weeks))].assign(kind="absence")
    ab["x"] = ab.f_present
    r = pd.read_parquet(os.path.join(data.PROC, "roles.parquet"))
    rets = []
    for w in weeks:
        hist = r[(r.season < season) | ((r.season == season) & (r.week < w))]
        cur = r[(r.season == season) & (r.week == w) & r.played].copy()
        if not len(cur): continue
        base, bg = model.baseline(hist, season=season)
        prim = model.primary_roles(hist, cur)
        ev = rows[rows.week == w]
        notplaying = set(cur.loc[~cur.active, "gsis_id"])
        ctx = cur[cur.gsis_id.isin(set(ev.gsis_id)) | (cur.gsis_id.map(prim).notna() & cur.active)].copy()
        ctx.loc[~ctx.gsis_id.isin(set(ev.gsis_id)), "role"] = None       # only evaluable players receive
        ret = resid2.return_edges(ctx, notplaying, prim, hist, bg)
        if len(ret): rets.append(ret.assign(week=w))
    ret = pd.concat(rets, ignore_index=True).assign(kind="return")
    ret["x"] = -(1 - ret.f_present)
    keep = ["team", "A", "A_name", "A_role", "B", "B_name", "B_role", "f_present", "x", "kind", "week"]
    e = pd.concat([ab[keep], ret[keep]], ignore_index=True)
    e["season"] = season
    e.to_csv(fr, index=False)
    e = resid2.attach_traits(e)
    e.to_csv(f, index=False)
    return rows, e


def walk(test, train_seasons, cfgs, weeks=range(1, 19)):
    tr = [prepare(s) for s in train_seasons]
    bt_t, e_t = prepare(test, weeks)
    preds = []
    for w in sorted(bt_t.week.unique()):
        b_tr = pd.concat([x[0] for x in tr] + [bt_t[bt_t.week < w]])
        e_tr = pd.concat([x[1] for x in tr] + [e_t[e_t.week < w]])
        cur = bt_t[bt_t.week == w].drop(columns=["adj", "log_adj", "drivers"]).copy()
        ew = e_t[e_t.week == w]
        out = cur[["season", "week", "team", "gsis_id", "name", "pos", "base", "half"]].copy()
        # v1: role-pair residual model on absences only (as shipped), same training data
        beta1 = resid.fit(b_tr, e_tr[e_tr.kind == "absence"].assign(log_factor=1.0))
        a1 = resid.apply(cur, ew[ew.kind == "absence"].assign(log_factor=1.0), beta1)
        out["v1"] = a1.adj.values
        for name, c in cfgs.items():
            ee = e_tr if c.get("returns", True) else e_tr[e_tr.kind == "absence"]
            beta = resid2.fit(b_tr, ee, use=c["use"], tau=c.get("tau"))
            eww = ew if c.get("returns", True) else ew[ew.kind == "absence"]
            lf = resid2.predict_log(eww, beta, c["use"])
            s = lf.groupby("B").contrib.sum()
            out[name] = out.base * np.exp(out.gsis_id.map(s).fillna(0).clip(-np.log(1.8), np.log(1.8)))
        out["aff_abs"] = out.gsis_id.isin(set(ew.loc[ew.kind == "absence", "B"]))
        out["aff_ret"] = out.gsis_id.isin(set(ew.loc[ew.kind == "return", "B"]))
        preds.append(out)
        print("week", w, flush=True)
    return pd.concat(preds, ignore_index=True)


def boot(x, n=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def evaluate(p, models, season):
    res = {}
    subsets = {"all_rows": p.index == p.index, "absence_affected": p.aff_abs, "return_only_affected": p.aff_ret & ~p.aff_abs,
               "any_affected": p.aff_abs | p.aff_ret}
    for sn, m in subsets.items():
        q = p[m]
        r = dict(n=int(len(q)), mae_baseline=float((q.half - q.base).abs().mean()))
        for k in models:
            d = (q.half - q.base).abs() - (q.half - q[k]).abs()
            r[k] = dict(mae=float((q.half - q[k]).abs().mean()), gain=float(d.mean()), gain_ci95=boot(d) if len(q) > 20 else None,
                        bias=float((q[k] - q.half).mean()))
        res[sn] = r
    q = p[p.aff_abs | p.aff_ret]
    res["by_pos_any_affected_gain"] = {pos: {**{k: round(float(((g.half - g.base).abs() - (g.half - g[k]).abs()).mean()), 4) for k in models}, "n": len(g)}
                                       for pos, g in q.groupby("pos")}
    sp = []
    for (w, pos), g in p.groupby(["week", "pos"]):
        if len(g) < 8: continue
        sp.append({"base": spearmanr(g.base, g.half)[0], **{k: spearmanr(g[k], g.half)[0] for k in models}})
    res["spearman_pos_week_all"] = pd.DataFrame(sp).mean().round(4).to_dict()
    fp = backtest.fp_archive(season)
    if fp is not None:
        p = p.copy(); p["nk"] = p.name.map(norm)
        m = p.merge(fp, on=["week", "nk", "team", "pos"], how="inner")
        m["lecr"] = np.log(m.ecr)
        for pos, g in m.groupby("pos"):
            m.loc[g.index, "ecr_pts"] = np.polyval(np.polyfit(g.lecr, g.half, 2), g.lecr)
        sp2 = []
        for (w, pos), g in m.groupby(["week", "pos"]):
            if len(g) < 8: continue
            sp2.append({"ecr": spearmanr(-g.ecr, g.half)[0], "base": spearmanr(g.base, g.half)[0],
                        **{k: spearmanr(g[k], g.half)[0] for k in models},
                        **{f"ecr+{k}": spearmanr(g.ecr_pts + (g[k] - g.base), g.half)[0] for k in models}})
        res["vs_ecr_same_players"] = dict(n=len(m), match_rate=len(m) / len(p), spearman=pd.DataFrame(sp2).mean().round(4).to_dict())
        ma = m[m.aff_abs | m.aff_ret]
        res["ecr_blend_any_affected"] = dict(n=len(ma), mae_ecr_implied=float((ma.half - ma.ecr_pts).abs().mean()),
                                             **{f"mae_ecr+{k}_delta": float((ma.half - (ma.ecr_pts + ma[k] - ma.base)).abs().mean()) for k in models})
    return res


CFGS = {
    "v2_role_trait": dict(use=("R", "T"), returns=True),
    "v2_full": dict(use=("R", "T", "A", "P"), returns=True),
    "v2_full_absOnly": dict(use=("R", "T", "A", "P"), returns=False),
    "v2_full_tight": dict(use=("R", "T", "A", "P"), returns=True, tau={"A": 0.04, "P": 0.04}),
}

if __name__ == "__main__":
    test = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
    cfg_names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CFGS)
    trains = {2024: [2023], 2025: [2023, 2024]}[test]
    cfgs = {k: CFGS[k] for k in cfg_names}
    p = walk(test, trains, cfgs)
    p.to_csv(os.path.join(OUT, f"backtest_{test}_v2_preds.csv"), index=False)
    res = evaluate(p, ["v1"] + list(cfgs), test)
    json.dump(res, open(os.path.join(OUT, f"backtest_{test}_v2_metrics.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
