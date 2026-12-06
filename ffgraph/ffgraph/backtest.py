"""Walk-forward backtest on 2025: refit edges each week using only prior data."""
import os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
from . import data, model
from .names import norm, FP_TEAM

OUT = os.path.join(data.ROOT, "out")


def fp_archive(season=2025):
    f = os.path.join(data.RAW, "db_fpecr.parquet")
    if not os.path.exists(f):
        return None
    e = pd.read_parquet(f, columns=["page_type", "player", "pos", "team", "ecr", "ecr_type", "scrape_date"])
    e = e[(e.ecr_type == "wp") & e.page_type.isin(["weekly-qb", "weekly-rb", "weekly-wr", "weekly-te", "weekly-k"])]
    e["sd"] = pd.to_datetime(e.scrape_date)
    sc = pd.read_parquet(os.path.join(data.RAW, "schedules.parquet"))
    start = pd.to_datetime(sc[(sc.season == season) & (sc.game_type == "REG")].gameday.min())
    if pd.isna(start):
        start = pd.Timestamp(f"{season}-09-04")
    e = e[(e.sd >= start - pd.Timedelta(days=3)) & (e.sd < pd.Timestamp(f"{season+1}-01-15"))].copy()
    e["week"] = ((e.sd - start).dt.days // 7 + 1).astype(int)
    e["team"] = e.team.replace(FP_TEAM)
    e["nk"] = e.player.map(norm)
    e["pos"] = e.page_type.str.replace("weekly-", "").str.upper()
    return e[["week", "nk", "team", "pos", "ecr"]].drop_duplicates(["week", "nk", "team", "pos"])


def run(season=2025, weeks=range(1, 19), cfg=None, tag=""):
    r = model.load_roles()
    rows, recs_all, pri_hist = [], [], []
    for w in weeks:
        hist = r[(r.season < season) | ((r.season == season) & (r.week < w))]
        pairs, pri = model.fit_edges(hist, cfg)
        pri_hist.append(pri.assign(week=w))
        base, bg = model.baseline(hist, season=season)
        cur = r[(r.season == season) & (r.week == w) & r.played].copy()
        cur = cur.merge(base, left_on="gsis_id", right_index=True, how="left")
        outs = set(cur.loc[cur.key_absent, "gsis_id"])
        if (cfg or {}).get("fallback_roles"):
            cur = model.fallback_roles(cur, outs | set(cur.loc[~cur.active, "gsis_id"]))
        # beneficiaries must actually suit up; evaluate on players with >=3 baseline games
        ev = cur[cur.active & cur.base.notna() & (cur.n_games >= 3) & cur.pos.isin(["QB", "RB", "WR", "TE", "K"])]
        ctx = pd.concat([ev, cur[cur.gsis_id.isin(outs)]])
        adj, recs = model.adjust(ctx, outs, pairs, pri, hist, bg, cfg)
        adj = adj[adj.gsis_id.isin(ev.gsis_id) & ~adj.gsis_id.isin(outs)]
        adj["affected"] = adj.gsis_id.isin(set(recs.B)) if len(recs) else False
        rows.append(adj[["season", "week", "team", "gsis_id", "name", "pos", "role", "base", "n_games", "adj", "log_adj",
                         "drivers", "half", "affected"]])
        if len(recs):
            recs_all.append(recs.assign(week=w))
        if 0: print(f"week {w}: {len(adj)} eval rows, {adj.affected.sum()} affected, {len(outs)} key absences")
    bt = pd.concat(rows, ignore_index=True)
    recs = pd.concat(recs_all, ignore_index=True)
    bt.to_csv(os.path.join(OUT, f"backtest_{season}{tag}_rows.csv"), index=False)
    recs.to_csv(os.path.join(OUT, f"backtest_{season}{tag}_edges_applied.csv"), index=False)
    pd.concat(pri_hist).to_csv(os.path.join(OUT, f"backtest_{season}{tag}_priors_by_week.csv"), index=False)
    return bt, recs


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def metrics(bt, recs, season=2025):
    res = {}
    bt = bt.copy()
    bt["ae_b"] = (bt.half - bt.base).abs(); bt["ae_a"] = (bt.half - bt.adj).abs()
    bt["se_b"] = (bt.half - bt.base) ** 2; bt["se_a"] = (bt.half - bt.adj) ** 2
    aff = bt[bt.affected & (bt.log_adj.abs() > 1e-9)]
    d = aff.ae_b - aff.ae_a
    res["affected"] = dict(n=len(aff), mae_baseline=aff.ae_b.mean(), mae_graph=aff.ae_a.mean(),
                           mae_improvement=d.mean(), mae_improvement_ci95=boot_ci(d),
                           rmse_baseline=np.sqrt(aff.se_b.mean()), rmse_graph=np.sqrt(aff.se_a.mean()),
                           bias_baseline=(aff.base - aff.half).mean(), bias_graph=(aff.adj - aff.half).mean(),
                           pct_rows_closer=float(((aff.ae_a < aff.ae_b)).mean()))
    big = aff[aff.log_adj.abs() >= np.log(1.10)]
    db = big.ae_b - big.ae_a
    res["affected_adj_ge_10pct"] = dict(n=len(big), mae_baseline=big.ae_b.mean(), mae_graph=big.ae_a.mean(),
                                         mae_improvement=db.mean(), ci95=boot_ci(db) if len(big) > 5 else None)
    # direction test: does the sign of the adjustment match the sign of (actual - baseline)?
    res["affected"]["direction_hit_rate"] = float((np.sign(aff.log_adj) == np.sign(aff.half - aff.base)).mean())
    # by absent role / beneficiary position
    lab = recs.dropna(subset=["log_factor"]).groupby(["week", "B"]).apply(lambda g: g.loc[g.log_factor.abs().idxmax(), "A_role"], include_groups=False
                                            ).rename("main_A_role").reset_index()
    aff2 = aff.merge(lab, left_on=["week", "gsis_id"], right_on=["week", "B"], how="left")
    res["by_A_role"] = aff2.groupby("main_A_role").apply(lambda g: pd.Series(dict(
        n=len(g), mae_b=g.ae_b.mean(), mae_g=g.ae_a.mean(), impr=(g.ae_b - g.ae_a).mean())), include_groups=False
    ).round(3).to_dict("index")
    res["by_pos"] = aff.groupby("pos").apply(lambda g: pd.Series(dict(
        n=len(g), mae_b=g.ae_b.mean(), mae_g=g.ae_a.mean(), impr=(g.ae_b - g.ae_a).mean())), include_groups=False
    ).round(3).to_dict("index")
    # rank correlation within position-week, all evaluable players (only affected ones move)
    sp = []
    for (w, p), g in bt.groupby(["week", "pos"]):
        if len(g) < 8:
            continue
        sp.append(dict(week=w, pos=p, n=len(g), rho_b=spearmanr(g.base, g.half)[0], rho_a=spearmanr(g.adj, g.half)[0]))
    sp = pd.DataFrame(sp)
    res["spearman_pos_week_all"] = dict(rho_baseline=sp.rho_b.mean(), rho_graph=sp.rho_a.mean(),
                                         by_pos=sp.groupby("pos")[["rho_b", "rho_a"]].mean().round(4).to_dict("index"))
    # affected-only rank corr (pooled per position)
    res["spearman_affected_by_pos"] = {p: dict(n=len(g), rho_b=spearmanr(g.base, g.half)[0], rho_a=spearmanr(g.adj, g.half)[0])
                                       for p, g in aff.groupby("pos") if len(g) >= 10}
    # FantasyPros archived weekly ECR (PPR pages for RB/WR/TE; QB and K standard) -- DynastyProcess scrape
    fp = fp_archive(season)
    if fp is not None:
        bt["nk"] = bt.name.map(norm)
        m = bt.merge(fp, on=["week", "nk", "team", "pos"], how="inner")
        res["ecr_match_rate"] = len(m) / len(bt)
        sp2, recs2 = [], []
        for (w, p), g in m.groupby(["week", "pos"]):
            if len(g) < 8:
                continue
            sp2.append(dict(week=w, pos=p, n=len(g), rho_ecr=spearmanr(-g.ecr, g.half)[0],
                            rho_b=spearmanr(g.base, g.half)[0], rho_a=spearmanr(g.adj, g.half)[0]))
        sp2 = pd.DataFrame(sp2)
        res["spearman_vs_ecr_same_players"] = dict(weeks=sorted(m.week.unique().tolist()),
                                                    rho_ecr=sp2.rho_ecr.mean(), rho_baseline=sp2.rho_b.mean(),
                                                    rho_graph=sp2.rho_a.mean(),
                                                    by_pos=sp2.groupby("pos")[["rho_ecr", "rho_b", "rho_a"]].mean().round(3).to_dict("index"))
        # Does the graph adjustment carry information ECR doesn't? residual of actual vs ECR-implied points
        m["lecr"] = np.log(m.ecr)
        m["ecr_pts"] = np.nan
        for p, g in m.groupby("pos"):
            co = np.polyfit(g.lecr, g.half, 2)
            m.loc[g.index, "ecr_pts"] = np.polyval(co, g.lecr)
        ma = m[m.affected & (m.log_adj.abs() > 1e-9)]
        res["ecr_affected"] = dict(n=len(ma),
                                   mae_ecr_implied=float((ma.half - ma.ecr_pts).abs().mean()),
                                   mae_baseline=float((ma.half - ma.base).abs().mean()),
                                   mae_graph=float((ma.half - ma.adj).abs().mean()),
                                   corr_graphdelta_vs_ecr_residual=float(np.corrcoef(ma.adj - ma.base, ma.half - ma.ecr_pts)[0, 1]),
                                   mae_ecr_plus_graphdelta=float((ma.half - (ma.ecr_pts + (ma.adj - ma.base))).abs().mean()))
        # rank corr within affected set: ecr vs graph
        res["ecr_affected"]["rho_ecr"] = float(np.nanmean([spearmanr(-g.ecr, g.half)[0] for _, g in ma.groupby("pos") if len(g) > 10]))
        res["ecr_affected"]["rho_graph"] = float(np.nanmean([spearmanr(g.adj, g.half)[0] for _, g in ma.groupby("pos") if len(g) > 10]))
        res["ecr_affected"]["rho_baseline"] = float(np.nanmean([spearmanr(g.base, g.half)[0] for _, g in ma.groupby("pos") if len(g) > 10]))
    else:
        res["ecr"] = "archived ECR unavailable"
    return res


if __name__ == "__main__":
    import sys, warnings
    warnings.filterwarnings("ignore")
    if "--metrics-only" in sys.argv:
        bt = pd.read_csv(os.path.join(OUT, "backtest_2025_rows.csv")); recs = pd.read_csv(os.path.join(OUT, "backtest_2025_edges_applied.csv"))
        bt["drivers"] = bt.drivers.fillna("")
    else:
        bt, recs = run()
    res = metrics(bt, recs)
    json.dump(res, open(os.path.join(OUT, "backtest_2025_metrics.json"), "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))
