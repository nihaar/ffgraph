"""Walk-forward accuracy experiments (FF-20). Research harness only: production (`calib.FEATS`, week.py) is untouched.

Harness
-------
* Graph: v1 residual graph log-adjustments from ``backtest_resid <year> --from2022`` (out/backtest_<year>_from2022_resid_rows.csv) (trained on 2022..year-1).
* Rows: every active QB/RB/WR/TE game with its pre-game trailing baseline (`calib.build_rows`, 2022 wk2 -> 2026),
  plus Questionable-but-inactive QB rows (half = 0) for training, as production does.
* Walk-forward: for test season S and week w, fit on seasons 2022..S-1 plus S weeks < w; predict week w.
* Evaluation population: players who played, with >= 3 baseline games (same as ``backtest`` / ``backtest_prod``).
* Holdouts: 2023, 2024, 2025 (weeks 1-18). 2026 weeks 1-12 is reported as an out-of-sample check only.
* Keep rule: candidate beats the incumbent stack on MAE in EACH of 2023, 2024, 2025; weekly Spearman does not drop by
  more than 0.005 in any of them; and the pooled 2023-25 MAE gain has a 95% bootstrap CI excluding 0. The bootstrap
  resamples whole (season, week) slates (cluster bootstrap, 2000 draws), which is stricter than row resampling.

    PYTHONPATH=. python3 -m ffgraph.experiments            # runs everything, writes out/experiments_*.csv/json
"""
import os, json, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from . import calib, backtest, data
from .names import norm

warnings.filterwarnings("ignore")
OUT = backtest.OUT
TESTS = (2023, 2024, 2025)
OOS = 2026
OOS_MAX_WEEK = 12
POS = ("QB", "RB", "WR", "TE")
RHO_TOL = 0.005
POOL_CACHE = os.path.join(data.PROC, "exp_pool.parquet")
QALL_CACHE = os.path.join(data.PROC, "exp_qrows_allpos.parquet")


# ----------------------------------------------------------------------------------------------- feature building
def _ptg():
    d = pd.read_parquet(os.path.join(data.PROC, "ptg.parquet"))
    return d


def _trail(hist, cols, season, n=8, decay=0.85, prior_w=0.6):
    """Trailing weighted means of `cols` with exactly model.baseline's weights (last n active games)."""
    a = hist[hist.active].sort_values(["gsis_id", "season", "week"])
    a = a.groupby("gsis_id").tail(n).copy()
    a["w"] = decay ** a.groupby("gsis_id").cumcount(ascending=False)
    a.loc[a.season < season, "w"] *= prior_w
    out = {}
    W = a.groupby("gsis_id").w.sum()
    for c in cols:
        out[c + "_b"] = (a.w * a[c].fillna(0)).groupby(a.gsis_id).sum() / W
    return pd.DataFrame(out)


def _last(hist, cols, k):
    a = hist[hist.active].sort_values(["gsis_id", "season", "week"]).groupby("gsis_id").tail(k)
    g = a.groupby("gsis_id")
    r = g[cols].mean().add_suffix(f"_l{k}")
    r["last_team"] = g.team.last()
    return r


def redzone_counts():
    """Per player-game red-zone usage from play-by-play: rz_tgt (targets inside the 20), rz_car (carries inside the 20),
    gl_car (carries inside the 5)."""
    fs = []
    for y in data.SEASONS:
        f = os.path.join(data.RAW, f"play_by_play_{y}.parquet")
        if not os.path.exists(f):
            continue
        p = pd.read_parquet(f, columns=["season", "week", "season_type", "yardline_100", "pass_attempt", "rush_attempt",
                                        "receiver_player_id", "rusher_player_id", "two_point_attempt"])
        p = p[(p.season_type == "REG") & (p.yardline_100 <= 20) & (p.two_point_attempt != 1)]
        t = p[(p.pass_attempt == 1) & p.receiver_player_id.notna()].groupby(["season", "week", "receiver_player_id"]).size()
        c = p[(p.rush_attempt == 1) & p.rusher_player_id.notna()]
        rc = c.groupby(["season", "week", "rusher_player_id"]).size()
        gl = c[c.yardline_100 <= 5].groupby(["season", "week", "rusher_player_id"]).size()
        df = pd.concat([t.rename("rz_tgt"), rc.rename("rz_car"), gl.rename("gl_car")], axis=1).fillna(0)
        df.index.names = ["season", "week", "gsis_id"]
        fs.append(df.reset_index())
    return pd.concat(fs, ignore_index=True)


def depth_starters():
    """Pre-game depth-chart starter flag (st = 1 if listed first at his position/slot) per season, week, gsis_id.
    2022-24: nflverse weekly charts (depth_team == 1, offense formation). 2025-26: ESPN daily snapshots; the snapshot
    used for week w is the latest one taken before that week's first kickoff date (no leakage)."""
    sc = pd.read_parquet(os.path.join(data.RAW, "schedules.parquet"))
    sc = sc[sc.game_type == "REG"]
    first = sc.groupby(["season", "week"]).gameday.min().reset_index()
    out = []
    for y in data.SEASONS:
        f = os.path.join(data.RAW, f"depth_charts_{y}.parquet")
        if not os.path.exists(f):
            continue
        dc = pd.read_parquet(f)
        if "dt" not in dc:
            o = dc[(dc.game_type == "REG") & (dc.formation == "Offense") & dc.gsis_id.notna() & dc.week.notna()]
            o = o[o.position.isin(["QB", "RB", "HB", "FB", "WR", "TE"]) | o.depth_position.isin(["QB", "RB", "HB", "WR", "TE"])]
            o = o.assign(st=(o.depth_team.astype(str).str.strip() == "1").astype(float), week=o.week.astype(int))
            g = o.groupby(["season", "week", "gsis_id"]).st.max().reset_index()
            out.append(g)
        else:
            o = dc[dc.pos_abb.isin(["QB", "RB", "WR", "TE"]) & dc.gsis_id.notna()].copy()
            o["day"] = pd.to_datetime(o.dt, utc=True).dt.tz_convert("America/New_York").dt.date
            days = np.array(sorted(o.day.unique()))
            for _, r in first[first.season == y].iterrows():
                cut = pd.Timestamp(r.gameday).date()
                prev = days[days < cut]
                if len(prev) == 0:
                    continue
                snap = o[o.day == prev[-1]]
                snap = snap[snap.dt == snap.groupby("team").dt.transform("max")]
                g = snap.assign(st=(snap.pos_rank == 1).astype(float)).groupby("gsis_id").st.max().reset_index()
                g["season"], g["week"] = y, int(r.week)
                out.append(g)
    return pd.concat(out, ignore_index=True)


def injuries():
    out = []
    for y in data.SEASONS:
        f = os.path.join(data.RAW, f"injuries_{y}.parquet")
        if os.path.exists(f):
            i = pd.read_parquet(f, columns=["season", "week", "gsis_id", "report_status", "practice_status"])
            out.append(i)
    i = pd.concat(out).drop_duplicates(["season", "week", "gsis_id"], keep="last")
    ps = i.practice_status.fillna("").str.strip()
    i["dnp"] = ps.str.startswith("Did Not").astype(float)
    i["lim"] = ps.str.startswith("Limited").astype(float)
    i["doubt"] = (i.report_status == "Doubtful").astype(float)
    return i[["season", "week", "gsis_id", "dnp", "lim", "doubt"]]


def vegas():
    s = pd.read_parquet(os.path.join(data.RAW, "schedules.parquet"))
    s = s[s.game_type == "REG"]
    h = s.assign(team=s.home_team, spr=s.spread_line)          # nflverse spread_line > 0 = home favoured
    a = s.assign(team=s.away_team, spr=-s.spread_line)
    v = pd.concat([h, a])[["season", "week", "team", "spr", "total_line"]].rename(columns={"total_line": "tot"})
    v["team"] = v.team.replace({"LAR": "LA"})
    return v.drop_duplicates(["season", "week", "team"])


def ecr_scrape_dates():
    """Scrape date of the weekly ECR snapshot that ``backtest.fp_archive`` assigns to each (season, week)."""
    e = pd.read_parquet(os.path.join(data.RAW, "db_fpecr.parquet"), columns=["page_type", "ecr_type", "scrape_date"])
    e = e[(e.ecr_type == "wp") & e.page_type.str.startswith("weekly")]
    sd = pd.to_datetime(e.scrape_date.drop_duplicates())
    sc = pd.read_parquet(os.path.join(data.RAW, "schedules.parquet"))
    sc = sc[sc.game_type == "REG"]
    out = []
    for y in data.SEASONS:
        start = pd.to_datetime(sc[sc.season == y].gameday.min())
        x = sd[(sd >= start - pd.Timedelta(days=3)) & (sd < pd.Timestamp(f"{y+1}-01-15"))]
        wk = ((x - start).dt.days // 7 + 1).astype(int)
        out.append(pd.DataFrame(dict(season=y, week=wk.values, sd=x.dt.normalize().values)))
    return pd.concat(out).groupby(["season", "week"]).sd.max().reset_index()


def ecr_all():
    """Weekly ECR rows, with ranks blanked for games that kicked off on or before the scrape date. The archive is
    scraped on Fridays, i.e. after Thursday-night (and some holiday) games, so those ranks are not pre-kickoff."""
    fs = []
    for y in data.SEASONS:
        e = backtest.fp_archive(y)
        if e is not None and len(e):
            fs.append(e.assign(season=y))
    e = pd.concat(fs, ignore_index=True)
    sc = pd.read_parquet(os.path.join(data.RAW, "schedules.parquet"))
    sc = sc[sc.game_type == "REG"]
    g = pd.concat([sc.assign(team=sc.home_team), sc.assign(team=sc.away_team)])[["season", "week", "team", "gameday"]]
    g["team"] = g.team.replace({"LAR": "LA"})
    g["gameday"] = pd.to_datetime(g.gameday)
    e = e.merge(g.drop_duplicates(["season", "week", "team"]), on=["season", "week", "team"], how="left")
    e = e.merge(ecr_scrape_dates(), on=["season", "week"], how="left")
    pre = e.gameday.isna() | (e.gameday > e.sd)
    return e[pre].drop(columns=["gameday", "sd"])


def history_features(keys, rz=True):
    """Trailing red-zone usage (rz=True only), last-2/3 game usage and last team for each (season, week) in keys.
    stack.py calls it with rz=False (the red-zone features were dropped, so production skips the play-by-play read)."""
    d = _ptg()
    rzc = ["rz_tgt", "rz_car", "gl_car"] if rz else []
    if rz:
        d = d.merge(redzone_counts(), on=["season", "week", "gsis_id"], how="left")
        for c in rzc:
            d[c] = d[c].fillna(0)
    d["off_pct"] = d.off_pct.fillna(0)
    out = []
    for (s, w), g in keys.groupby(["season", "week"]):
        hist = d[((d.season == s) & (d.week < w)) | (d.season == s - 1)]
        hist = hist[hist.gsis_id.isin(set(g.gsis_id))]
        if not hist.active.any():
            continue
        l2 = _last(hist, ["off_pct", "targets", "carries"], 2)
        l3 = _last(hist, ["half"], 3)[["half_l3"]]
        f = l2.join(l3, how="outer")
        if rz:
            f = _trail(hist, rzc, s).join(f, how="outer")
        f["season"], f["week"] = s, w
        out.append(f.reset_index().rename(columns={"index": "gsis_id"}))
    return pd.concat(out, ignore_index=True)


def q_rows_allpos():
    """Questionable-but-inactive rows for every position (half = 0), for the injury-status experiment."""
    if os.path.exists(QALL_CACHE):
        return pd.read_parquet(QALL_CACHE)
    keep_cache, keep_pos = calib.QCACHE, calib.Q_POS
    try:
        calib.QCACHE, calib.Q_POS = QALL_CACHE, set(POS)
        r = calib.build_q_rows(tuple(range(2022, 2027)), force=True)
    finally:
        calib.QCACHE, calib.Q_POS = keep_cache, keep_pos
    return r


def _resid_logadj():
    fs = []
    for y in range(2023, 2027):
        f = os.path.join(OUT, f"backtest_{y}_from2022_resid_rows.csv")
        if os.path.exists(f):
            fs.append(pd.read_csv(f, usecols=["season", "week", "gsis_id", "log_adj"]))
    return pd.concat(fs).drop_duplicates(["season", "week", "gsis_id"])


def enrich(r):
    """Attach every experiment feature to calib-style rows (which already carry base, tgt_b, car_b, snap_b, imp, x_*)."""
    r = r.copy()
    r = r.merge(_resid_logadj(), on=["season", "week", "gsis_id"], how="left")
    r["log_adj"] = r.log_adj.fillna(0.0)
    r["x_graph"] = r.base * r.log_adj
    e = ecr_all()
    r["nk"] = r.name.map(norm)
    r = r.merge(e, on=["season", "week", "nk", "team", "pos"], how="left")
    r["lecr"] = np.log(r.ecr.clip(lower=1))
    r["lecr2"] = r.lecr ** 2
    r = r.merge(vegas(), on=["season", "week", "team"], how="left")
    r["x_spr"] = r.base * r.spr / 7.0
    r["x_tot"] = r.base * (r.tot - 45.0) / 45.0
    r = r.merge(injuries(), on=["season", "week", "gsis_id"], how="left")
    for c in ["dnp", "lim", "doubt"]:
        r[c] = r[c].fillna(0.0)
        r["x_" + c] = r.base * r[c]
    st = depth_starters()
    r = r.merge(st, on=["season", "week", "gsis_id"], how="left")
    # previous two weeks' starter flags (same season); missing chart -> treat as unchanged
    prev = st.copy()
    p1 = prev.assign(week=prev.week + 1).rename(columns={"st": "st_p1"})
    p2 = prev.assign(week=prev.week + 2).rename(columns={"st": "st_p2"})
    r = r.merge(p1, on=["season", "week", "gsis_id"], how="left").merge(p2, on=["season", "week", "gsis_id"], how="left")
    pm = r[["st_p1", "st_p2"]].max(axis=1)
    has = r.st.notna() & pm.notna()
    r["st_up"] = (has & (r.st == 1) & (pm == 0)).astype(float)
    r["st_dn"] = (has & (r.st == 0) & (r[["st_p1", "st_p2"]].min(axis=1) == 1)).astype(float)
    r["st"] = r.st.fillna(0.0)
    h = history_features(r[["season", "week", "gsis_id"]].drop_duplicates())
    r = r.merge(h, on=["season", "week", "gsis_id"], how="left")
    for c in ["rz_tgt_b", "rz_car_b", "gl_car_b"]:
        r[c] = r[c].fillna(0.0)
    r["d_snap"] = (r.off_pct_l2 - r.snap_b).fillna(0.0)
    r["d_tgt"] = (r.targets_l2 - r.tgt_b).fillna(0.0)
    r["d_car"] = (r.carries_l2 - r.car_b).fillna(0.0)
    r["d_pts3"] = (r.half_l3 - r.base).fillna(0.0)
    r["tm_chg"] = (r.last_team.notna() & (r.last_team != r.team)).astype(float)
    r["x_tm"] = r.base * r.tm_chg
    # realised per-game usage (targets for stage-1 usage models only; never used as a feature)
    d = _ptg()[["season", "week", "gsis_id", "targets", "carries", "off_pct"]].drop_duplicates(["season", "week", "gsis_id"])
    d = d.rename(columns={"targets": "y_tgt", "carries": "y_car", "off_pct": "y_snap"})
    r = r.merge(d, on=["season", "week", "gsis_id"], how="left")
    rz = redzone_counts()
    r = r.merge(rz.rename(columns={"rz_tgt": "y_rzt", "rz_car": "y_rzc", "gl_car": "y_gl"}), on=["season", "week", "gsis_id"], how="left")
    # starting QB for the team-specific QB -> RB edge (pbp first dropback; the announced starter pre-kickoff)
    qs = calib.qb_starters()[["season", "week", "team", "starter"]].drop_duplicates(["season", "week", "team"])
    r = r.merge(qs.rename(columns={"starter": "qb_st"}), on=["season", "week", "team"], how="left")
    return r


def load_pool(force=False):
    if os.path.exists(POOL_CACHE) and not force:
        return pd.read_parquet(POOL_CACHE)
    rows = calib.add_extra(calib.add_opp(calib.build_rows(tuple(range(2022, 2027)))))
    rows["qrow"] = 0
    q = calib.add_extra(calib.add_opp(calib.build_q_rows((2023, 2024, 2025, 2026))))
    q["qrow"] = 1
    qa = q_rows_allpos()
    qa = calib.add_extra(calib.add_opp(qa))
    qa = qa[qa.pos != "QB"].assign(qrow=2)   # non-QB Q-inactive rows: only used by specs with qrows="all"
    pool = pd.concat([rows, q, qa], ignore_index=True)
    pool = enrich(pool)
    pool = pool[pool.pos.isin(POS) & pool.base.notna()].reset_index(drop=True)
    pool.to_parquet(POOL_CACHE)
    return pool


# ----------------------------------------------------------------------------------------------- models
def _ols(tr, cols, y="half"):
    q = tr.dropna(subset=cols + [y])
    if len(q) < 200:
        return None
    X = np.column_stack([np.ones(len(q))] + [q[c].values for c in cols])
    return cols, np.linalg.lstsq(X, q[y].values, rcond=None)[0], q[cols].mean().to_dict()


def _pred(te, m):
    cols, b, mu = m
    X = np.column_stack([np.ones(len(te))] + [te[c].fillna(mu[c]).values for c in cols])
    return X @ b


def predict_week(tr, te, spec):
    """One walk-forward step. Returns a prediction Series indexed like te."""
    feats = spec["feats"]
    out = pd.Series(np.nan, index=te.index)
    for p in POS:
        trp, tep = tr[tr.pos == p], te[te.pos == p]
        if len(tep) == 0:
            continue
        cols = list(feats[p])
        if spec.get("usage"):
            trp, tep, cols = _usage_stage(trp, tep, cols, p)
        m = _ols(trp, cols)
        if m is None:
            out[tep.index] = tep.base
            continue
        pr = pd.Series(_pred(tep, m), index=tep.index)
        if spec.get("ecr") in ("blend", "pure"):
            ecols = (cols if spec["ecr"] == "blend" else []) + ["lecr", "lecr2"]
            tre = trp[trp.ecr.notna()]
            me = _ols(tre, ecols)
            has = tep.ecr.notna()
            if me is not None and has.any():
                pr[tep.index[has]] = _pred(tep[has], me)
        if spec.get("qb_rb_edge") and p == "RB":
            pr = pr + _qb_rb_edge(trp, tep, m, spec.get("edge_k", 30.0))
        out[tep.index] = np.clip(pr.values, 0, None)
    if spec.get("graph") == "mult":
        out = out * np.exp(te.log_adj)
    return out


USAGE_TARGETS = {"QB": [], "RB": ["y_car", "y_tgt", "y_rzc"], "WR": ["y_tgt", "y_rzt"], "TE": ["y_tgt", "y_rzt"]}
USAGE_X = ["tgt_b", "car_b", "snap_b", "rz_tgt_b", "rz_car_b", "gl_car_b", "imp", "spr", "st", "d_snap", "d_tgt", "d_car"]


def _usage_stage(trp, tep, cols, p):
    """Usage-first: stage 1 predicts this game's carries / targets / red-zone looks from pre-game info; stage 2 converts
    predicted usage to points (stage-2 cols = base model cols + predicted usage)."""
    trp, tep = trp.copy(), tep.copy()
    new = []
    for y in USAGE_TARGETS[p]:
        tr_act = trp[trp.qrow == 0]   # usage is only observed for games played
        m = _ols(tr_act, USAGE_X, y)
        if m is None:
            continue
        trp["u_" + y], tep["u_" + y] = _pred(trp, m), _pred(tep, m)
        new.append("u_" + y)
    return trp, tep, cols + new


def _qb_rb_edge(trp, tep, m, k):
    """Team-specific QB -> RB edge: mean residual of RBs playing with a given starting QB (training rows), shrunk
    toward 0 with n / (n + k). Captures e.g. mobile QBs that take carries / goal-line work from their RBs."""
    t = trp[(trp.qrow == 0) & trp.qb_st.notna()]
    res = t.half - _pred(t, m)
    g = res.groupby(t.qb_st).agg(["sum", "count"])
    eff = g["sum"] / (g["count"] + k)
    return tep.qb_st.map(eff).fillna(0.0).values


def walk(pool, spec, test, max_week=18):
    qr = spec.get("qrows", "qb")
    keep = pool.qrow.isin([0, 1] if qr == "qb" else [0, 1, 2])
    pool = pool[keep]
    ev = pool[(pool.season == test) & (pool.qrow == 0) & (pool.n_games >= 3) & (pool.week <= max_week)]
    out = []
    for w in sorted(ev.week.unique()):
        tr = pool[(pool.season < test) | ((pool.season == test) & (pool.week < w))]
        te = ev[ev.week == w]
        out.append(predict_week(tr, te, spec))
    return pd.concat(out)


# ----------------------------------------------------------------------------------------------- metrics
def rho_pw(df, col, y="half"):
    v = [spearmanr(g[col], g[y])[0] for _, g in df.groupby(["season", "week", "pos"]) if len(g) >= 8]
    return float(np.nanmean(v)) if v else float("nan")


def metrics(df, col):
    e = df.half - df[col]
    return dict(n=int(len(df)), mae=float(e.abs().mean()), rmse=float(np.sqrt((e ** 2).mean())),
                bias=float((-e).mean()), rho=rho_pw(df, col))


def cluster_boot(df, gain_col, n=2000, seed=0):
    """95% CI of the mean per-row gain, resampling whole (season, week) slates."""
    g = df.groupby(["season", "week"])[gain_col].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def compare(df, inc, cand, seasons=TESTS):
    """Per-season and pooled deltas (cand - inc) plus keep decision."""
    rec = {}
    df = df.copy()
    df["_gain"] = (df.half - df[inc]).abs() - (df.half - df[cand]).abs()     # > 0 = candidate better
    for s in list(seasons) + [OOS]:
        x = df[df.season == s]
        if not len(x):
            continue
        a, b = metrics(x, inc), metrics(x, cand)
        rec[s] = dict(n=a["n"], mae_inc=a["mae"], mae_cand=b["mae"], d_mae=b["mae"] - a["mae"],
                      d_rmse=b["rmse"] - a["rmse"], d_rho=b["rho"] - a["rho"], rho_cand=b["rho"],
                      ci_gain=cluster_boot(x, "_gain"))
    pooled = df[df.season.isin(seasons)]
    ci = cluster_boot(pooled, "_gain")
    keep = (all(rec[s]["d_mae"] < 0 for s in seasons) and all(rec[s]["d_rho"] >= -RHO_TOL for s in seasons) and ci[0] > 0)
    rec["pooled"] = dict(gain=float(pooled._gain.mean()), ci_gain=ci)
    rec["keep"] = bool(keep)
    return rec


def startsit(df, col, ranks=None, window=3, rank_col=None):
    """Start/sit hit rate: within each (season, week, pos), players inside the plausible-starter pool (top N by the
    projection being scored), every pair within `window` ranks; % of decided pairs where the higher-ranked scored more."""
    ranks = ranks or {"QB": 24, "RB": 36, "WR": 48, "TE": 18}
    hit = tot = 0
    for (s, w, p), g in df.groupby(["season", "week", "pos"]):
        key = (-g[col]) if rank_col is None else g[rank_col]
        g = g.assign(_r=key.rank(method="first")).sort_values("_r")
        g = g[g._r <= ranks[p]]
        pts, rk = g.half.values, g._r.values
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if rk[j] - rk[i] > window:
                    break
                if pts[i] == pts[j]:
                    continue
                tot += 1
                hit += pts[i] > pts[j]
    return dict(pairs=int(tot), hit=float(hit / tot) if tot else float("nan"))


def intervals(pool, spec, test, max_week, levels=(0.5, 0.8)):
    """Residual-quantile prediction intervals: for each week, residual quantiles of the walk-forward training rows
    (by position x projection tercile) around the point prediction; reports empirical coverage on the test rows."""
    keep = pool.qrow.isin([0, 1] if spec.get("qrows", "qb") == "qb" else [0, 1, 2])
    pool = pool[keep]
    ev = pool[(pool.season == test) & (pool.qrow == 0) & (pool.n_games >= 3) & (pool.week <= max_week)]
    rec = []
    for w in sorted(ev.week.unique()):
        tr = pool[(pool.season < test) | ((pool.season == test) & (pool.week < w))]
        tr = tr[tr.qrow == 0]
        te = ev[ev.week == w]
        ptr, pte = predict_week(tr, tr, spec), predict_week(tr, te, spec)
        for p in POS:
            a, b = tr.pos == p, te.pos == p
            if not b.any():
                continue
            edges = np.quantile(ptr[a], [1 / 3, 2 / 3])
            bt, bb = np.digitize(ptr[a], edges), np.digitize(pte[b], edges)
            res = (tr.half[a] - ptr[a]).values
            for k in range(3):
                rk, sel = res[bt == k], np.where(bb == k)[0]
                if len(sel) == 0:
                    continue
                y, mu = te.half[b].values[sel], pte[b].values[sel]
                r = dict(season=test, week=w, pos=p, n=len(sel))
                for L in levels:
                    lo, hi = np.quantile(rk, [(1 - L) / 2, 1 - (1 - L) / 2])
                    r[f"cov{int(L*100)}"] = float(((y >= mu + lo) & (y <= mu + hi)).mean())
                    r[f"width{int(L*100)}"] = float(hi - lo)
                rec.append(r)
    return pd.DataFrame(rec)


# ----------------------------------------------------------------------------------------------- experiment plan
F0 = {p: list(c) for p, c in calib.FEATS.items()}


def _add(feats, extra, pos=POS):
    f = {p: list(c) for p, c in feats.items()}
    for p in pos:
        for c in (extra[p] if isinstance(extra, dict) else extra):
            if c not in f[p]:
                f[p].append(c)
    return f


def plan():
    """Ordered candidates. Each is (experiment id, name, function(incumbent spec) -> candidate spec)."""
    return [
        ("1a", "ECR OOS map + learned blend with model (graph multiplier after)",
         lambda s: dict(s, ecr="blend")),
        ("1b", "ECR OOS map + learned blend, graph as a learned feature instead of a multiplier",
         lambda s: dict(s, ecr="blend", graph="feat", feats=_add(s["feats"], ["x_graph"]))),
        ("2a", "Vegas: implied total (all pos) + team spread",
         lambda s: dict(s, feats=_add(s["feats"], ["x_imp", "x_spr"]))),
        ("2b", "Final injury/practice status for all positions (Q, Limited, DNP, Doubtful; Q-inactive rows in training)",
         lambda s: dict(s, qrows="all", feats=_add(s["feats"], ["x_q", "x_lim", "x_dnp", "x_doubt"]))),
        ("2c", "Depth-chart starter change (promoted / demoted vs prior 2 weeks)",
         lambda s: dict(s, feats=_add(s["feats"], {"QB": ["st_up", "st_dn"], "RB": ["st_up", "st_dn"],
                                                   "WR": ["st_up", "st_dn"], "TE": ["st_up", "st_dn"]}))),
        ("3a", "Red-zone usage baselines (rz targets, rz carries, goal-line carries)",
         lambda s: dict(s, feats=_add(s["feats"], {"QB": [], "RB": ["rz_car_b", "gl_car_b", "rz_tgt_b"],
                                                   "WR": ["rz_tgt_b"], "TE": ["rz_tgt_b"]}))),
        ("3b", "Usage-first two-stage (predict carries/targets/RZ looks, then points)",
         lambda s: dict(s, usage=True)),
        ("4", "Role change: last-2 snap/target/carry trend, last-3 points vs baseline, team-change flag",
         lambda s: dict(s, feats=_add(s["feats"], {"QB": ["d_snap", "d_pts3", "x_tm"],
                                                   "RB": ["d_snap", "d_car", "d_tgt", "d_pts3", "x_tm"],
                                                   "WR": ["d_snap", "d_tgt", "d_pts3", "x_tm"],
                                                   "TE": ["d_snap", "d_tgt", "d_pts3", "x_tm"]}))),
        ("5", "Team-specific QB->RB edge (residual by starting QB, shrinkage k=30)",
         lambda s: dict(s, qb_rb_edge=True, edge_k=30.0)),
    ]


BASE_SPEC = dict(feats=F0, graph="mult", qrows="qb")


def run_all(pool=None, seasons=TESTS):
    pool = load_pool() if pool is None else pool
    allt = list(seasons) + [OOS]
    ev = pool[pool.season.isin(allt) & (pool.qrow == 0) & (pool.n_games >= 3)]
    ev = ev[(ev.season != OOS) | (ev.week <= OOS_MAX_WEEK)].copy()

    def run(spec):
        return pd.concat([walk(pool, spec, s, OOS_MAX_WEEK if s == OOS else 18) for s in allt])

    ev["p_raw"] = ev.base
    ev["p_prod_nograph"] = run(dict(BASE_SPEC, graph=None))
    ev["p_base"] = run(BASE_SPEC)
    ev["p_ecr_oos"] = run(dict(BASE_SPEC, ecr="pure", graph=None))
    inc, inc_spec, log = "p_base", BASE_SPEC, []
    for eid, name, mk in plan():
        spec = mk(inc_spec)
        col = "p_" + eid
        ev[col] = run(spec)
        rec = compare(ev, inc, col, seasons)
        rec.update(id=eid, name=name, vs=inc)
        log.append(rec)
        print(eid, "KEEP" if rec["keep"] else "drop", {s: round(rec[s]["d_mae"], 4) for s in allt if s in rec},
              "pooled", round(rec["pooled"]["gain"], 4), rec["pooled"]["ci_gain"], flush=True)
        if rec["keep"]:
            inc, inc_spec = col, spec
    ev["p_final"] = ev[inc]
    return ev, log, inc, inc_spec


def report(ev, log, inc, inc_spec, pool):
    os.makedirs(OUT, exist_ok=True)
    seasons = sorted(ev.season.unique())
    tab = []
    for s in seasons + ["2023-25"]:
        x = ev[ev.season.isin(TESTS)] if s == "2023-25" else ev[ev.season == s]
        for col, lab in [("p_raw", "raw_trailing"), ("p_prod_nograph", "prod_calib"), ("p_base", "prod_plus_graph (old baseline)"),
                         (inc, "new stacked baseline")]:
            tab.append(dict(season=s, set="all", model=lab, **metrics(x, col)))
        xe = x[x.ecr.notna()]
        for col, lab in [("p_ecr_oos", "ecr_oos_map"), ("p_base", "prod_plus_graph (old baseline)"), (inc, "new stacked baseline")]:
            tab.append(dict(season=s, set="ecr_matched", model=lab, **metrics(xe, col)))
        for pos in POS:
            xp = x[x.pos == pos]
            for col, lab in [("p_base", "prod_plus_graph (old baseline)"), (inc, "new stacked baseline")]:
                tab.append(dict(season=s, set=pos, model=lab, **metrics(xp, col)))
            xpe = xp[xp.ecr.notna()]
            for col, lab in [("p_ecr_oos", "ecr_oos_map"), (inc, "new stacked baseline")]:
                tab.append(dict(season=s, set=pos + "_ecr", model=lab, **metrics(xpe, col)))
    tab = pd.DataFrame(tab)
    tab.to_csv(os.path.join(OUT, "experiments_metrics.csv"), index=False)
    # start/sit on ECR-matched rows (both rankings scored on the same players)
    ss = []
    for s in seasons + ["2023-25"]:
        x = ev[ev.season.isin(TESTS)] if s == "2023-25" else ev[ev.season == s]
        xe = x[x.ecr.notna()]
        for win in (3, 10):
            ss.append(dict(season=s, window=win, set="ecr_matched", model="ECR rank", **startsit(xe, None, window=win, rank_col="ecr")))
            ss.append(dict(season=s, window=win, set="ecr_matched", model="old baseline", **startsit(xe, "p_base", window=win)))
            ss.append(dict(season=s, window=win, set="ecr_matched", model="new stacked baseline", **startsit(xe, inc, window=win)))
            ss.append(dict(season=s, window=win, set="all", model="old baseline", **startsit(x, "p_base", window=win)))
            ss.append(dict(season=s, window=win, set="all", model="new stacked baseline", **startsit(x, inc, window=win)))
    ss = pd.DataFrame(ss)
    ss.to_csv(os.path.join(OUT, "experiments_startsit.csv"), index=False)
    iv = pd.concat([intervals(pool, inc_spec, s, OOS_MAX_WEEK if s == OOS else 18) for s in seasons])
    iv.to_csv(os.path.join(OUT, "experiments_interval_rows.csv"), index=False)
    cov = []
    for s in seasons + ["2023-25"]:
        x = iv[iv.season.isin(TESTS)] if s == "2023-25" else iv[iv.season == s]
        for p in list(POS) + ["ALL"]:
            y = x if p == "ALL" else x[x.pos == p]
            w = y.n / y.n.sum()
            cov.append(dict(season=s, pos=p, n=int(y.n.sum()), cov50=float((y.cov50 * w).sum()), cov80=float((y.cov80 * w).sum()),
                            width50=float((y.width50 * w).sum()), width80=float((y.width80 * w).sum())))
    cov = pd.DataFrame(cov)
    cov.to_csv(os.path.join(OUT, "experiments_intervals.csv"), index=False)
    ev[["season", "week", "gsis_id", "name", "team", "pos", "half", "ecr", "p_raw", "p_prod_nograph", "p_base", "p_ecr_oos"]
       + [c for c in ev if c.startswith("p_") and c[2].isdigit()] + ["p_final"]].to_csv(os.path.join(OUT, "experiments_rows.csv"), index=False)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        return o
    spec_out = {k: v for k, v in inc_spec.items()}
    json.dump(clean(dict(log=log, final=inc, final_spec=spec_out)), open(os.path.join(OUT, "experiments_log.json"), "w"), indent=1)
    return tab, ss, cov


def main():
    pool = load_pool(force="--force" in sys.argv)
    ev, log, inc, spec = run_all(pool)
    tab, ss, cov = report(ev, log, inc, spec, pool)
    print(tab[tab.set.isin(["all", "ecr_matched"])].round(4).to_string(index=False))
    print(ss.round(4).to_string(index=False))
    print(cov[cov.pos == "ALL"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
