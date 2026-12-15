"""Production projection stack (FF-20, Dec 2026): ``1a + 4`` from ACCURACY.md.

* **1a, ECR as the base projection.** Per position, an OLS of half-PPR points on the calibrated-baseline features
  (``calib.FEATS`` + the role-change terms below) AND log(ECR), log(ECR)^2, where ECR is the FantasyPros average expert
  rank on the weekly position page. The map is fit out-of-sample: only on training rows whose ranks were published
  before kickoff (archive ranks for games already played at scrape time are blanked, see ``experiments.ecr_all``).
  Players without an ECR (not on the page, Thursday game already played) use the same OLS without the ECR terms.
* **4, role change.** Last-2-game snap share / targets / carries vs the trailing baseline, last-3 points vs baseline,
  and a team-change flag (base x changed team).
* Graph: unchanged. ``week.run`` still multiplies the stack projection by exp(log_adj) from the injury graph.
* K and D/ST are not touched (K keeps ``calib.apply_k``, the Week-13 K1 shrinkage). QB keeps N1 (``calib.SEED_CONTAM``)
  through ``x_seed``, which is a QB feature in both the old and the new stack; train and apply use the same definition.

Walk-forward evidence (2023/2024/2025 holdouts + 2026 wk 1-12 check): ACCURACY.md, "Experiments log".

Switches: ``STACK = False`` or env ``FFGRAPH_STACK=0`` restores the pre-stack calibrated baseline (rollback).
"""
import os
import numpy as np, pandas as pd
from . import calib, data
from . import experiments as E
from .names import norm

STACK = os.environ.get("FFGRAPH_STACK", "1") != "0"
# Week-14 review (Dec 15 2026, /workspace/accuracy/week14_review.md, exp_wk14_n5c.py "N5c"): the RB fit also gets
# x_vac_car = carries vacated by same-team players who are inactive that week (trailing carries of anyone with a role,
# active for the team in one of its last 3 games), split by trailing carry share among the active RBs. It is a
# TRAINING CONTROL ONLY: predictions are made with x_vac_car = 0 and the injury graph still prices absences. Without it
# the role-change terms (d_snap) absorb "teammate out" spikes and over-project RBs whose teammate returns.
# Walk-forward RB MAE through this code (verify_prod_wk14.py, 2022+ window): 2025 3.999 -> 3.929, 2026 wk1-14
# 3.989 -> 3.933 (wk1-13 -0.056, wk14 -0.059); Spearman +.002 / -.001; pooled CI [0.050, 0.072] with the graph. VAC_CONTROL = False (env FFGRAPH_VAC=0) restores the Dec 11 stack.
VAC_CONTROL = os.environ.get("FFGRAPH_VAC", "1") != "0"
POS = ("QB", "RB", "WR", "TE")
TRAIN_FROM = 2022            # experiments trained from 2022 (so 2023 could be a holdout); keep the same window
ROLE_X = {"QB": ["d_snap", "d_pts3", "x_tm"],
          "RB": ["d_snap", "d_car", "d_tgt", "d_pts3", "x_tm"],
          "WR": ["d_snap", "d_tgt", "d_pts3", "x_tm"],
          "TE": ["d_snap", "d_tgt", "d_pts3", "x_tm"]}


def feats():
    """Feature columns per position: the current production ``calib.FEATS`` plus the role-change terms
    (+ the RB training control x_vac_car when VAC_CONTROL)."""
    f = {p: list(calib.FEATS[p]) + [c for c in ROLE_X[p] if c not in calib.FEATS[p]] for p in POS}
    if VAC_CONTROL:
        f["RB"] = f["RB"] + ["x_vac_car"]
    return f


def _trail_vol(hist, ids, season, n=8, decay=0.85, prior_w=0.6):
    """Trailing carries / targets per game with model.baseline's weights."""
    a = hist[hist.active & hist.gsis_id.isin(ids)].sort_values(["gsis_id", "season", "week"])
    a = a.groupby("gsis_id").tail(n).copy()
    a["w"] = decay ** a.groupby("gsis_id").cumcount(ascending=False)
    a.loc[a.season < season, "w"] *= prior_w
    a["wc"], a["wt"] = a.w * a.carries.fillna(0), a.w * a.targets.fillna(0)
    g = a.groupby("gsis_id")[["w", "wc", "wt"]].sum()
    return pd.DataFrame(dict(vcar=g.wc / g.w, vtgt=g.wt / g.w))


def add_vac(rows):
    """x_vac_car for training rows (season, week, team, gsis_id, pos, car_b, qrow): see VAC_CONTROL."""
    d = pd.read_parquet(os.path.join(data.PROC, "ptg.parquet"))
    d = d[d.pos.isin(["RB", "WR", "TE"])]
    vac = []
    for (s, w), _ in rows.groupby(["season", "week"]):
        cs = d[(d.season == s) & (d.week < w)]
        if cs.empty:
            continue
        last3 = cs.groupby("team").tgi.apply(lambda x: set(sorted(x.unique())[-3:]))
        rec = cs[cs.active]
        rec = rec[np.array([g in last3.get(t, ()) for t, g in zip(rec.team, rec.tgi)], dtype=bool)]
        cur = d[(d.season == s) & (d.week == w)]
        inact = cur[~cur.active][["team", "gsis_id"]]
        c = inact.merge(rec[["team", "gsis_id"]].drop_duplicates(), on=["team", "gsis_id"])
        if c.empty:
            continue
        hist = d[((d.season == s) & (d.week < w)) | (d.season == s - 1)]
        tv = _trail_vol(hist, set(c.gsis_id), s)
        c = c.merge(tv, left_on="gsis_id", right_index=True)
        c = c[(c.vcar >= 5) | (c.vtgt >= 3)]
        if len(c):
            vac.append(c.groupby("team").vcar.sum().rename("vac_car").reset_index().assign(season=s, week=w))
    rows = rows.drop(columns=["vac_car", "x_vac_car"], errors="ignore")
    if vac:
        rows = rows.merge(pd.concat(vac), on=["season", "week", "team"], how="left")
    else:
        rows["vac_car"] = np.nan
    rows["vac_car"] = rows.vac_car.fillna(0.0)
    act = rows[(rows.qrow == 0) & (rows.pos == "RB")]
    tot = act.groupby(["season", "week", "team"]).car_b.sum().rename("_tm_carb")
    rows = rows.merge(tot, left_on=["season", "week", "team"], right_index=True, how="left")
    rows["x_vac_car"] = np.where(rows.pos == "RB", rows.vac_car * rows.car_b.fillna(0) / rows._tm_carb.replace(0, np.nan), 0.0)
    rows["x_vac_car"] = rows.x_vac_car.fillna(0.0)
    return rows.drop(columns=["_tm_carb"])


def add_role_features(df):
    """d_snap, d_tgt, d_car, d_pts3, x_tm for rows with season, week, gsis_id, team, base, snap_b, tgt_b, car_b.
    `base` must be the RAW trailing baseline (the pre-calibration value), exactly as in the training rows."""
    h = E.history_features(df[["season", "week", "gsis_id"]].drop_duplicates(), rz=False)
    df = df.drop(columns=[c for c in h if c not in ("season", "week", "gsis_id")], errors="ignore")
    df = df.merge(h, on=["season", "week", "gsis_id"], how="left")
    df["d_snap"] = (df.off_pct_l2 - df.snap_b).fillna(0.0)
    df["d_tgt"] = (df.targets_l2 - df.tgt_b).fillna(0.0)
    df["d_car"] = (df.carries_l2 - df.car_b).fillna(0.0)
    df["d_pts3"] = (df.half_l3 - df.base).fillna(0.0)
    df["x_tm"] = df.base * (df.last_team.notna() & (df.last_team != df.team)).astype(float)
    return df


def add_ecr_terms(df):
    df["lecr"] = np.log(df.ecr.clip(lower=1))
    df["lecr2"] = df.lecr ** 2
    return df


def train_pool(season, week):
    """Walk-forward training rows for (season, week): seasons 2022..season-1 plus season weeks < week, with the
    Questionable-but-inactive QB rows (actuals 0) that production calibration also trains on."""
    seasons = tuple(range(TRAIN_FROM, season + 1))
    rows = calib.add_extra(calib.add_opp(calib.build_rows(seasons)))
    rows["qrow"] = 0
    qs = tuple(range(max(2023, TRAIN_FROM), season + 1))
    q = calib.build_q_rows(qs)
    if len(q):
        rows = pd.concat([rows, calib.add_extra(calib.add_opp(q)).assign(qrow=1)], ignore_index=True)
    rows = rows[rows.pos.isin(POS) & rows.base.notna() & ((rows.season < season) | (rows.week < week))].copy()
    rows["nk"] = rows.name.map(norm)
    rows = rows.merge(E.ecr_all(), on=["season", "week", "nk", "team", "pos"], how="left")
    rows = add_ecr_terms(rows)
    if VAC_CONTROL:
        rows = add_vac(rows)
    return add_role_features(rows).reset_index(drop=True)


def fit(pool):
    """{pos: (model without ECR, model with ECR terms)}; each is E._ols output or None when too little data."""
    F, co = feats(), {}
    for p in POS:
        t = pool[pool.pos == p]
        cols = F[p]
        co[p] = (E._ols(t, cols), E._ols(t[t.ecr.notna()], cols + ["lecr", "lecr2"]), cols)
    return co


def predict(te, co):
    """Stack projection (before the injury-graph multiplier) for rows `te` that carry the raw features, role features
    and `ecr` (NaN when the player has no published rank). Positions without a fitted model return NaN."""
    out = pd.Series(np.nan, index=te.index)
    te = te.assign(x_vac_car=0.0)      # VAC_CONTROL: training control only, never applied at prediction
    for p in POS:
        tep = te[te.pos == p]
        if len(tep) == 0 or co[p][0] is None:
            continue
        no_ecr, with_ecr, cols = co[p]
        pr = pd.Series(E._pred(tep, no_ecr), index=tep.index)
        if with_ecr is not None:
            has = tep.ecr.notna()
            if has.any():
                pr[tep.index[has]] = E._pred(tep[has], with_ecr)
        out[tep.index] = np.clip(pr.values, 0, None)
    return out


def apply(cur, cur_raw, ecr, season, week, pool=None):
    """Replace ``base`` with the stack projection (see _apply). Never raises: on any error it prints the traceback and
    keeps the previous calibrated baseline, so a weekly run still completes (check the log for '[stack] FAILED')."""
    try:
        return _apply(cur, cur_raw, ecr, season, week, pool)
    except Exception:
        import traceback
        print("[stack] FAILED, falling back to the calibrated baseline:\n" + traceback.format_exc())
        out = cur.copy()
        out["base_cal"], out["stack"], out["ecr"] = out.base, False, np.nan
        return out


def _apply(cur, cur_raw, ecr, season, week, pool=None):
    """Replace ``base`` with the stack projection for QB/RB/WR/TE rows.

    cur      calibrated frame (``calib.apply`` output; base = old calibrated baseline, base_raw = trailing mean).
    cur_raw  the same rows BEFORE calib.apply (``calib.add_features`` output: raw `base` plus all x_* features).
    ecr      DataFrame with columns nk, team, pos, ecr (FantasyPros ``rank_ave`` of the weekly position pages), or None.
    Adds columns: base_cal (old calibrated base), ecr (rank used or NaN), stack (bool).
    """
    cur = cur.copy()
    cur["base_cal"] = cur.base
    cur["stack"] = False
    if not STACK:
        cur["ecr"] = np.nan
        return cur
    raw = cur_raw.copy()
    raw["nk"] = raw.name.map(norm)
    if ecr is not None and len(ecr):
        e = ecr.drop_duplicates(["nk", "team", "pos"])[["nk", "team", "pos", "ecr"]]
        raw = raw.merge(e, on=["nk", "team", "pos"], how="left")
    else:
        raw["ecr"] = np.nan
    raw = add_ecr_terms(raw)
    raw = add_role_features(raw)
    co = fit(train_pool(season, week) if pool is None else pool)
    pr = predict(raw[raw.pos.isin(POS) & raw.base.notna()], co)
    ok = pr.dropna()
    key = raw.loc[ok.index, "gsis_id"]
    m = cur.gsis_id.isin(set(key)) & cur.pos.isin(POS)
    val = dict(zip(key, ok.values))
    cur.loc[m, "base"] = cur.loc[m, "gsis_id"].map(val).values
    cur["stack"] = m
    cur["ecr"] = cur.gsis_id.map(dict(zip(raw.gsis_id, raw.ecr)))
    return cur


def load_ecr(fp_glob, k_path=None):
    """Live ECR from saved FantasyPros weekly pages (the ones week.run already uses). Returns nk, team, pos, ecr."""
    from . import week
    fs = []
    for p in ("qb", "rb", "wr", "te"):
        f = fp_glob.format(p=p)
        if not os.path.exists(f):
            continue
        try:
            df, _, _ = week.parse_fp(f)
        except Exception as ex:                       # unreadable page: skip that position (those rows use the no-ECR model)
            print(f"[stack] could not parse {f}: {ex}")
            continue
        df["pos"] = p.upper()
        fs.append(df)
    if not fs:
        return None
    df = pd.concat(fs)
    df["ecr"] = pd.to_numeric(df.rank_ave, errors="coerce")
    return df[["nk", "team", "pos", "ecr"]].dropna(subset=["ecr"])
