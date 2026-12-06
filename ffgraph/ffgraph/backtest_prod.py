"""Walk-forward accuracy of the current production model (calib.FEATS), with and without the v1 graph adjustment.

Training matches ``calib.fit_for``: seasons 2023..test-1 plus test-season weeks < w, including Questionable-but-inactive
QB rows (actuals = 0). Evaluation is players who actually played, with at least 3 baseline games — the same population
as ``ffgraph.backtest``. Expert comparison uses the DynastyProcess FantasyPros archive (``backtest.fp_archive``).

    PYTHONPATH=. python3 -m ffgraph.backtest_prod 2025 2026
"""
import os, json, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from . import calib, backtest
from .backtest_calib import boot, wk_rho
from .names import norm

warnings.filterwarnings("ignore")
OUT = backtest.OUT


def train_pool(season):
    """All training rows available for a test season (including Q-inactive QBs). Walk-forward slices this by week."""
    r = calib.add_extra(calib.add_opp(calib.build_rows(tuple(range(2023, season + 1)))))
    qr = calib.build_q_rows(tuple(range(2023, season + 1)))
    if len(qr):
        r = pd.concat([r, calib.add_extra(calib.add_opp(qr))], ignore_index=True)
    return r


def walk_cal(test, max_week=18):
    """Walk-forward production calibrated baseline for one test season. Returns one row per evaluable player-week."""
    pool = train_pool(test)
    ev = calib.add_extra(calib.add_opp(calib.build_rows(tuple(range(2023, test + 1)))))
    ev = ev[(ev.season == test) & (ev.n_games >= 3) & ev.pos.isin(list(calib.FEATS))].copy()
    weeks = [w for w in sorted(ev.week.unique()) if w <= max_week]
    out = []
    for w in weeks:
        tr = pool[(pool.season < test) | (pool.week < w)]
        co = calib.fit(tr)
        te = calib.apply(ev[ev.week == w].copy(), co)
        out.append(te)
    return pd.concat(out, ignore_index=True)


def _rho_pos_week(df, col, y="half"):
    v = [spearmanr(g[col], g[y])[0] for _, g in df.groupby(["week", "pos"]) if len(g) >= 8]
    return float(np.nanmean(v)) if v else float("nan")


def _block(g, pred, label):
    err = (g.half - g[pred]).abs()
    rel = g[g.base_raw.fillna(g.base) >= 8] if "base_raw" in g else g[g.base >= 8]
    # after apply(), `base` is the calibrated projection and `base_raw` is the trailing average
    raw = g.base_raw if "base_raw" in g else g.base
    return dict(model=label, n=len(g), mae=float(err.mean()), rmse=float(np.sqrt(((g.half - g[pred]) ** 2).mean())),
                bias=float((g[pred] - g.half).mean()),
                mae_rel=float((rel.half - rel[pred]).abs().mean()) if len(rel) else float("nan"),
                n_rel=int(len(rel)), rho= _rho_pos_week(g, pred))


def summarize(cal, test, resid=None):
    cal = cal.copy()
    # calib.apply stores trailing average in base_raw and the calibrated projection in base
    if "base_raw" not in cal:
        raise ValueError("expected calib.apply output (base_raw + calibrated base)")
    cal["pred_raw"] = cal.base_raw
    cal["pred_cal"] = cal.base
    used_graph = False
    if resid is not None and os.path.exists(resid):
        bt = pd.read_csv(resid)
        m = cal.merge(bt[["season", "week", "gsis_id", "log_adj", "affected"]], on=["season", "week", "gsis_id"], how="left")
        if m.log_adj.notna().any():
            cal = m
            cal["log_adj"] = cal.log_adj.fillna(0.0)
            cal["pred_cal_graph"] = cal.pred_cal * np.exp(cal.log_adj)
            cal["pred_raw_graph"] = cal.pred_raw * np.exp(cal.log_adj)
            used_graph = True
    fp = backtest.fp_archive(test)
    if fp is not None:
        cal["nk"] = cal.name.map(norm)
        m = cal.merge(fp, on=["week", "nk", "team", "pos"], how="inner")
        if len(m):
            m = m.copy()
            m["lecr"] = np.log(m.ecr.clip(lower=1))
            m["ecr_pts"] = np.nan
            for _, x in m.groupby("pos"):
                m.loc[x.index, "ecr_pts"] = np.polyval(np.polyfit(x.lecr, x.half, 2), x.lecr)
            cal_e = m
        else:
            cal_e = None
    else:
        cal_e = None
    rows = []
    groups = list(cal.groupby("pos")) + [("ALL", cal)]
    for p, g in groups:
        recs = [_block(g, "pred_raw", "raw_trailing"), _block(g, "pred_cal", "prod_calib")]
        if used_graph:
            recs += [_block(g, "pred_raw_graph", "raw_plus_graph"), _block(g, "pred_cal_graph", "prod_plus_graph")]
        if cal_e is not None:
            ge = cal_e if p == "ALL" else cal_e[cal_e.pos == p]
            if len(ge):
                recs.append(_block(ge, "ecr_pts", "ecr_implied"))
                recs.append(_block(ge, "pred_cal", "prod_calib_on_ecr_set"))
                if used_graph:
                    recs.append(_block(ge, "pred_cal_graph", "prod_plus_graph_on_ecr_set"))
                ge = ge.copy()
                ge["blend"] = 0.5 * ge.ecr_pts + 0.5 * ge.pred_cal
                recs.append(_block(ge, "blend", "blend_ecr_prod"))
                if used_graph:
                    ge["blend_g"] = 0.5 * ge.ecr_pts + 0.5 * ge.pred_cal_graph
                    recs.append(_block(ge, "blend_g", "blend_ecr_prod_graph"))
                # rank corr of ECR (lower rank = better) on the same set
                recs.append(dict(model="ecr_rank", n=len(ge), mae=float("nan"), rmse=float("nan"), bias=float("nan"),
                                 mae_rel=float("nan"), n_rel=0,
                                 rho=float(np.nanmean([spearmanr(-x.ecr, x.half)[0] for _, x in ge.groupby(["week", "pos"] if p == "ALL" else ["week"]) if len(x) >= 8]))))
        for r in recs:
            r.update(pos=p, season=test)
            rows.append(r)
    t = pd.DataFrame(rows)
    meta = dict(season=test, weeks=sorted(cal.week.unique().tolist()), n=len(cal),
                graph_joined=used_graph, ecr_n=0 if cal_e is None else len(cal_e),
                ecr_match_rate=None if cal_e is None else len(cal_e) / len(cal),
                feats=calib.FEATS)
    return t, meta, cal


def main(seasons):
    all_t = []
    all_meta = []
    for test in seasons:
        maxw = 18
        if test == 2026:
            ev = calib.build_rows((2026,))
            maxw = int(ev[ev.n_games >= 3].week.max())
        print(f"[backtest_prod] {test} weeks 1-{maxw}, walk-forward fit_for ...", flush=True)
        cal = walk_cal(test, maxw)
        resid = os.path.join(OUT, f"backtest_{test}_resid_rows.csv")
        t, meta, cal = summarize(cal, test, resid)
        cal.to_csv(os.path.join(OUT, f"backtest_{test}_prod_rows.csv"), index=False)
        t.to_csv(os.path.join(OUT, f"backtest_{test}_prod_metrics.csv"), index=False)
        json.dump(meta, open(os.path.join(OUT, f"backtest_{test}_prod_meta.json"), "w"), indent=1)
        all_t.append(t)
        all_meta.append(meta)
        pd.set_option("display.width", 220)
        print(f"season {test} weeks {meta['weeks'][0]}-{meta['weeks'][-1]} n={meta['n']} ecr_match={meta['ecr_match_rate']}")
        show = t.copy()
        for c in ["mae", "rmse", "bias", "mae_rel", "rho"]:
            if c in show:
                show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
        print(show.to_string(index=False))
    return pd.concat(all_t, ignore_index=True), all_meta


if __name__ == "__main__":
    seasons = [int(s) for s in (sys.argv[1:] or ["2025", "2026"])]
    main(seasons)
