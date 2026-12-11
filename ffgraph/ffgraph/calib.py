"""Calibrated baselines (added Nov 2026 after the Week 8 Rodgers/Cooper retro).

The raw baseline (model.baseline) is a decayed average of half-PPR points. Points-only baselines overreact to
small, efficient samples (e.g. a rookie with 2 TDs on 12 targets). Here the baseline is replaced by a per-position
linear blend of trailing points with trailing *volume* (same weights as the points baseline: last 8 active games,
0.85 decay, prior season x0.6), fit by OLS on walk-forward rows:

  WR/TE : half ~ base + tgt_b + snap_b               (targets + offensive snap share)
  RB    : half ~ base + car_b + tgt_b                (carries + targets; snap share tested, rejected)
  QB    : half ~ base + imp                          (Vegas implied team total = total/2 +/- spread/2)

Nov 2026 (oppd.py, opponent features, README "Opponent features"): kept only where they improved MAE and weekly rank
corr on BOTH holdouts (fit 2023-24 -> test 2025, fit 2022-23 -> test 2024):
  QB    : + base * dvp_epa   (opponent EPA/dropback allowed, rolling prior weeks + prior season x0.5, EB-shrunk)
  RB    : + base * dvp_pts   (opponent half-PPR points allowed to RBs vs league, same window/shrinkage)
  WR/TE : no opponent term (DvP and defensive-injury terms failed at least one holdout). Defensive injuries: rejected.

Each block is kept only if it beat the raw baseline on the 2025 holdout (fit on 2023-24); see KEEP and README.
Production refits on all seasons before the target season plus target-season weeks < week (walk-forward).
"""
import os, numpy as np, pandas as pd
from . import data

# Chosen on the 2025 holdout (fit 2023-24 + 2025 weeks < w) and re-checked on 2024 (fit 2023); README has the table.
# RB snap share was tested and REJECTED (hurt weekly rank corr in both years, no MAE gain over carries+targets).
FEATS = {"WR": ["base", "tgt_b", "snap_b"], "TE": ["base", "tgt_b", "snap_b", "x_imp"],
         "RB": ["base", "car_b", "tgt_b", "x_dvp_pts", "x_imp"], "QB": ["base", "imp", "x_dvp_epa", "x_q", "x_seed"]}
# Dec 1 2026 (Week 12 post-mortem, /workspace/accuracy/week12_review.md): QB adds x_seed = new_starter x (seed - base).
# new_starter = the week's starting QB (pbp first dropback for past games; depth chart / news for the target week)
# who was not his team's starter in either of its last 2 games; seed = his mean half-PPR over all prior starts since
# 2022, shrunk with k=3 toward 14.0. Passed both walk-forward holdouts: QB MAE 2025 6.697 -> 6.615, 2026 wk1-12
# 6.329 -> 6.118, weekly Spearman up in both, pooled gain CI [0.063, 0.203] (accuracy/exp_wk12_qbchange.py).
PRE_WK12_FEATS = {"WR": ["base", "tgt_b", "snap_b"], "TE": ["base", "tgt_b", "snap_b", "x_imp"],
                  "RB": ["base", "car_b", "tgt_b", "x_dvp_pts", "x_imp"], "QB": ["base", "imp", "x_dvp_epa", "x_q"]}
SEED_K, SEED_PRIOR = 3, 14.0
# Dec 8 2026 (Week 13 post-mortem, /workspace/accuracy/week13_review.md): x_seed also applies to a this-week starter whose
# trailing window (his last 8 active games) contains any game he did not start (relief/backup appearances drag the
# points baseline down; e.g. Rudolph W13: base 3.1, seed 13.3, actual 13.6). Walk-forward QB MAE 2025 6.615 -> 6.496,
# 2026 wk1-13 6.151 -> 6.061, weekly Spearman up in both, pooled gain CI [0.03, 0.18] (accuracy/exp_wk13.py, N1).
# SEED_CONTAM = False restores the Week-12 rule (new starters only).
SEED_CONTAM = True
SEED_WINDOW = 8
# Nov 17 2026 (Week 10 post-mortem, /workspace/accuracy/week10_review.md): added x_imp (raw base x team implied-total
# deviation) for RB and TE, and x_q (raw base x listed Questionable on the final injury report) for QB. Each passed
# both walk-forward checks (fit 2023-24 -> 2025; fit 2023-25 -> 2026 wk 1-10) with a pooled bootstrap CI excluding 0.
PRE_WK10_FEATS = {"WR": ["base", "tgt_b", "snap_b"], "TE": ["base", "tgt_b", "snap_b"], "RB": ["base", "car_b", "tgt_b", "x_dvp_pts"],
                  "QB": ["base", "imp", "x_dvp_epa"]}   # production before Nov 17 2026 (out/pre_wk10_review/)
IMP_MEAN = 22.5     # league-average implied team total used to centre x_imp
Q_POS = {"QB"}      # positions whose training rows also include Questionable-but-inactive games (half = 0)
PRE_OPPD_FEATS = {"WR": ["base", "tgt_b", "snap_b"], "TE": ["base", "tgt_b", "snap_b"], "RB": ["base", "car_b", "tgt_b"],
                  "QB": ["base", "imp"]}   # production before Nov 2026 opponent features (out/pre_oppd/)
KEEP = {"WR": True, "TE": True, "RB": True, "QB": True}   # set from the 2025 holdout (README "Calibrated baselines")
CACHE = os.path.join(data.PROC, "calib_rows.parquet")
QCACHE = os.path.join(data.PROC, "calib_qrows.parquet")


_QMEMO = {}


def questionable(season=None, week=None):
    """Final-report Questionable flags from nflverse injuries: DataFrame season, week, gsis_id."""
    if (season, week) in _QMEMO:
        return _QMEMO[(season, week)]
    out = []
    for y in data.SEASONS:
        f = os.path.join(data.RAW, f"injuries_{y}.parquet")
        if os.path.exists(f) and (season is None or y == season):
            i = pd.read_parquet(f, columns=["season", "week", "gsis_id", "report_status"])
            out.append(i[i.report_status == "Questionable"])
    q = pd.concat(out)[["season", "week", "gsis_id"]].drop_duplicates() if out else pd.DataFrame(columns=["season", "week", "gsis_id"])
    q = q if week is None else q[q.week == week]
    _QMEMO[(season, week)] = q
    return q


_STMEMO = {}


def qb_starters():
    """Past starting QBs: season, week, team, starter (gsis), st_half. Starter = passer on the team's first QB
    dropback of the game (regular season pbp), so mid-game relievers are not counted as starters."""
    if "st" in _STMEMO:
        return _STMEMO["st"]
    fs = []
    for y in data.SEASONS:
        f = os.path.join(data.RAW, f"play_by_play_{y}.parquet")
        if not os.path.exists(f):
            continue
        p = pd.read_parquet(f, columns=["season", "week", "season_type", "game_id", "play_id", "posteam", "qb_dropback", "passer_player_id"])
        p = p[(p.season_type == "REG") & (p.qb_dropback == 1) & p.passer_player_id.notna()].sort_values(["game_id", "play_id"])
        fs.append(p.drop_duplicates(["game_id", "posteam"])[["season", "week", "posteam", "passer_player_id"]])
    st = pd.concat(fs).rename(columns={"posteam": "team", "passer_player_id": "starter"})
    pts = pd.read_parquet(os.path.join(data.PROC, "ptg.parquet"), columns=["season", "week", "gsis_id", "half"])
    pts = pts.drop_duplicates(["season", "week", "gsis_id"]).rename(columns={"gsis_id": "starter", "half": "st_half"})
    st = st.merge(pts, on=["season", "week", "starter"], how="left")
    st["ord"] = st.season * 100 + st.week
    _STMEMO["st"] = st.sort_values("ord").reset_index(drop=True)
    return _STMEMO["st"]


def depth_qb1(season):
    """Latest nflverse/ESPN depth chart QB1 and QB2 per team for `season`: {team: [qb1_gsis, qb2_gsis]}."""
    f = os.path.join(data.RAW, f"depth_charts_{season}.parquet")
    if not os.path.exists(f):
        return {}
    dc = pd.read_parquet(f)
    if "dt" not in dc or "pos_abb" not in dc:
        return {}
    q = dc[(dc.pos_abb == "QB") & dc.gsis_id.notna()]
    q = q[q.dt == q.groupby("team").dt.transform("max")].sort_values(["team", "pos_rank"])
    return {t: list(g.gsis_id) for t, g in q.groupby("team")}


def _qb_active_games():
    """{gsis_id: sorted array of ord (season*100+week)} for every active QB game in ptg (2022+)."""
    if "act" in _STMEMO:
        return _STMEMO["act"]
    a = pd.read_parquet(os.path.join(data.PROC, "ptg.parquet"), columns=["season", "week", "gsis_id", "pos", "active"])
    a = a[a.active & (a.pos == "QB")].drop_duplicates(["season", "week", "gsis_id"])
    a["ord"] = a.season * 100 + a.week
    _STMEMO["act"] = {g: np.sort(x.ord.values) for g, x in a.groupby("gsis_id")}
    return _STMEMO["act"]


def _contaminated(g, o, st_keys, act_by_qb):
    """True if any of QB g's last SEED_WINDOW active games before ord o was a game he did not start."""
    a = act_by_qb.get(g)
    if a is None:
        return False
    a = a[a < o][-SEED_WINDOW:]
    return any((x // 100, x % 100, g) not in st_keys for x in a)


def add_seed(df, qb_start=None):
    """x_seed for QB rows (0 elsewhere). qb_start: {team: starter gsis} for weeks with no pbp yet (target week)."""
    df["x_seed"] = 0.0
    m = (df.pos == "QB") & df.base.notna()
    if not m.any():
        return df
    st = qb_starters()
    key = {(a, b, c): g for a, b, c, g in zip(st.season, st.week, st.team, st.starter)}
    by_team = {t: g for t, g in st.groupby("team")}
    by_qb = {q: g for q, g in st.groupby("starter")}
    st_keys = set(zip(st.season, st.week, st.starter))
    act_by_qb = _qb_active_games() if SEED_CONTAM else {}
    qb_start = qb_start or {}
    vals = []
    for s, w, t, g, b in zip(df.loc[m, "season"], df.loc[m, "week"], df.loc[m, "team"], df.loc[m, "gsis_id"], df.loc[m, "base"]):
        o = s * 100 + w
        starter = key.get((s, w, t), qb_start.get(t))
        if starter != g:
            vals.append(0.0); continue
        tt = by_team.get(t)
        prev = set(tt[tt.ord < o].tail(2).starter) if tt is not None else set()
        if g in prev and not (SEED_CONTAM and _contaminated(g, o, st_keys, act_by_qb)):
            vals.append(0.0); continue
        h = by_qb.get(g)
        h = h[h.ord < o] if h is not None else None
        n = 0 if h is None else len(h)
        mu = float(h.st_half.fillna(0).mean()) if n else 0.0
        vals.append((n * mu + SEED_K * SEED_PRIOR) / (n + SEED_K) - b)
    df.loc[m, "x_seed"] = vals
    return df


def add_extra(df, qids=None, qb_start=None):
    """x_imp = raw base x (implied team total - 22.5)/22.5 ; x_q = raw base x Questionable flag; x_seed (QB, see FEATS).
    qids: optional extra gsis_ids known Questionable (e.g. ESPN feed at run time) for the rows' week.
    qb_start: optional {team: gsis} announced starters for the target week (default: none -> x_seed 0 there)."""
    df = df.copy()
    df["x_imp"] = df.base * (df.imp - IMP_MEAN) / IMP_MEAN
    q = questionable()
    key = set(zip(q.season, q.week, q.gsis_id))
    flag = np.array([(s, w, g) in key for s, w, g in zip(df.season, df.week, df.gsis_id)], dtype=bool)
    if qids:
        flag |= df.gsis_id.isin(set(qids)).values
    df["q"] = flag.astype(float)
    df["x_q"] = df.base * df.q
    return add_seed(df, qb_start)


def implied_totals():
    s = pd.read_parquet(os.path.join(data.RAW, "schedules.parquet"))
    s = s[s.game_type == "REG"]
    h = s.assign(team=s.home_team, imp=s.total_line / 2 + s.spread_line / 2)
    a = s.assign(team=s.away_team, imp=s.total_line / 2 - s.spread_line / 2)
    v = pd.concat([h, a])[["season", "week", "team", "imp"]]
    v["team"] = v.team.replace({"LAR": "LA"})
    return v


def trailing(hist, ids, season, n=8, decay=0.85, prior_season_w=0.6):
    """Volume baselines with exactly the weights of model.baseline."""
    a = hist[hist.active & hist.gsis_id.isin(ids)].sort_values(["gsis_id", "season", "week"])
    a = a.groupby("gsis_id").tail(n).copy()
    a["w"] = decay ** a.groupby("gsis_id").cumcount(ascending=False)
    a.loc[a.season < season, "w"] *= prior_season_w
    a["off_pct"] = a.off_pct.fillna(0)
    for c in ["targets", "carries", "off_pct"]:
        a["w_" + c] = a.w * a[c].fillna(0)
    g = a.groupby("gsis_id")[["w", "w_targets", "w_carries", "w_off_pct"]].sum()
    return pd.DataFrame(dict(tgt_b=g.w_targets / g.w, car_b=g.w_carries / g.w, snap_b=g.w_off_pct / g.w))


def add_opp(df):   # NOTE: drops/recomputes every x_* column; call add_extra afterwards
    """Attach opponent features (oppd.py: dvp_*, out_*, x_* = raw base x feature); missing -> 0 (= league average).
    Needs calib rows for 2022.. (EB constants are estimated on 2022-23)."""
    from . import oppd
    f = oppd.build(build_rows(tuple(data.SEASONS)))
    df = oppd.attach(df, f)
    xc = [c for c in df if c.startswith("x_")]
    df[xc] = df[xc].fillna(0)
    return df


def add_features(cur, hist, season, week, imp=None, opp=False, qids=None, qb_start=None):
    """cur: rows for (season, week) with gsis_id, team, pos, base. Returns cur with tgt_b, car_b, snap_b, imp
    (+ opponent features if opp=True; must use the raw base, i.e. call before apply)."""
    imp = implied_totals() if imp is None else imp
    t = trailing(hist, set(cur.gsis_id), season)
    cur = cur.drop(columns=[c for c in ["tgt_b", "car_b", "snap_b", "imp"] if c in cur], errors="ignore")
    cur = cur.merge(t, left_on="gsis_id", right_index=True, how="left")
    iw = imp[(imp.season == season) & (imp.week == week)].drop_duplicates("team").set_index("team").imp
    cur["imp"] = cur.team.map(iw)
    if "season" not in cur: cur["season"] = season
    if "week" not in cur: cur["week"] = week
    cur = add_opp(cur) if opp else cur      # oppd.attach drops x_* columns, so extras go on afterwards
    return add_extra(cur, qids, qb_start)


def build_rows(seasons=(2023, 2024, 2025, 2026), force=False):
    """Walk-forward training rows: every active QB/RB/WR/TE game with its pre-game base and volume baselines."""
    from . import model
    if os.path.exists(CACHE) and not force:
        r = pd.read_parquet(CACHE)
        if set(seasons) <= set(r.season.unique()):
            return r[r.season.isin(seasons)]
    d, _ = data.build()
    imp = implied_totals()
    out = []
    for s in seasons:
        for w in range(1, 19):
            hist = d[((d.season == s) & (d.week < w)) | (d.season == s - 1)]
            tg = d[(d.season == s) & (d.week == w) & d.active & d.pos.isin(list(FEATS))]
            if len(tg) == 0 or not hist.active.any():   # e.g. 2022 week 1: no 2021 history cached
                continue
            b, _ = model.baseline(hist, season=s)
            t = tg[["season", "week", "team", "gsis_id", "name", "pos", "half"]].merge(b, left_on="gsis_id", right_index=True)
            out.append(add_features(t, hist, s, w, imp))
    r = pd.concat(out, ignore_index=True)
    r.to_parquet(CACHE)
    return r


def build_q_rows(seasons=(2023, 2024, 2025, 2026), force=False):
    """Walk-forward rows for Q_POS players listed Questionable who ended up INACTIVE (half = 0). Kept out of
    calib_rows.parquet (and therefore out of the oppd DvP inputs); appended only when fitting Q_POS blocks."""
    from . import model
    if os.path.exists(QCACHE) and not force:
        r = pd.read_parquet(QCACHE)
        if set(seasons) <= set(r.season.unique()):
            return r[r.season.isin(seasons)]
    d, _ = data.build()
    imp = implied_totals()
    q = questionable()
    out = []
    for s in seasons:
        for w in range(1, 19):
            qs = set(q[(q.season == s) & (q.week == w)].gsis_id)
            tg = d[(d.season == s) & (d.week == w) & ~d.active & d.pos.isin(list(Q_POS)) & d.gsis_id.isin(qs)]
            if len(tg) == 0:
                continue
            hist = d[((d.season == s) & (d.week < w)) | (d.season == s - 1)]
            b, _ = model.baseline(hist, season=s)
            t = tg[["season", "week", "team", "gsis_id", "name", "pos", "half"]].merge(b, left_on="gsis_id", right_index=True)
            if len(t):
                t["half"] = 0.0
                out.append(add_features(t, hist, s, w, imp))
    r = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    r.to_parquet(QCACHE)
    return r


def _X(df, cols):
    return np.column_stack([np.ones(len(df))] + [df[c].values for c in cols])


def fit(rows, min_base=0.0):
    """OLS per position on rows with a baseline. Returns {pos: (cols, coef)}."""
    co = {}
    for p, cols in FEATS.items():
        q = rows[(rows.pos == p) & rows.base.notna() & (rows.base >= min_base)].dropna(subset=cols)
        if len(q) < 200:
            continue
        co[p] = (cols, np.linalg.lstsq(_X(q, cols), q.half.values, rcond=None)[0], q[cols].mean().to_dict())
    return co


def apply(cur, co, keep=None):
    """Adds base_raw and replaces base with the calibrated baseline where the position block is kept."""
    keep = KEEP if keep is None else keep
    cur = cur.copy()
    cur["base_raw"] = cur.base
    for p, (cols, b, mu) in co.items():
        if not keep.get(p):
            continue
        m = (cur.pos == p) & cur.base.notna()
        if not m.any():
            continue
        q = cur.loc[m].copy()
        for c in cols:   # missing feature (e.g. no Vegas line yet) -> training mean
            q[c] = q[c].fillna(mu[c])
        cur.loc[m, "base"] = np.clip(_X(q, cols) @ b, 0, None)
    return cur


def fit_for(season, week):
    """Production fit: all seasons >= 2023 before `season` + `season` weeks < week."""
    r = add_extra(add_opp(build_rows(tuple(range(2023, season + 1)))))
    qr = build_q_rows(tuple(range(2023, season + 1)))
    if len(qr):
        r = pd.concat([r, add_extra(add_opp(qr))], ignore_index=True)
    r = r[(r.season < season) | (r.week < week)]
    return fit(r)


# ---------------------------------------------------------------------------------------------------------------
# Kicker calibration (Dec 8 2026, Week 13 post-mortem, /workspace/accuracy/week13_review.md, exp_wk13_k.py K1).
# Production K was the raw trailing points baseline. A walk-forward OLS half ~ base (n_games >= 3) shrinks it toward
# the league mean: K MAE 2025 4.078 -> 3.882, 2026 wk1-13 3.938 -> 3.781, pooled gain CI [0.071, 0.281]; ranks
# unchanged (monotone). Adding Vegas implied total (x_imp) helped Spearman but not 2026 MAE, so it was not kept.
K_CALIB = True
K_MIN_GAMES = 3
KCACHE = os.path.join(data.PROC, "calib_krows.parquet")


def build_k_rows(seasons=(2023, 2024, 2025, 2026), force=False):
    from . import model
    if os.path.exists(KCACHE) and not force:
        r = pd.read_parquet(KCACHE)
        if set(seasons) <= set(r.season.unique()):
            return r[r.season.isin(seasons)]
    d, _ = data.build()
    out = []
    for s in seasons:
        for w in range(1, 19):
            cur = d[(d.season == s) & (d.week == w) & (d.pos == "K") & d.active]
            if cur.empty:
                continue
            hist = d[((d.season == s) & (d.week < w)) | (d.season == s - 1)]
            b, _ = model.baseline(hist, season=s)
            out.append(cur[["season", "week", "team", "gsis_id", "name", "half"]].merge(b, left_on="gsis_id", right_index=True))
    r = pd.concat(out, ignore_index=True)
    r.to_parquet(KCACHE)
    return r


def fit_k(season, week):
    r = build_k_rows(tuple(range(2023, season + 1)))
    r = r[(r.n_games >= K_MIN_GAMES) & r.base.notna() & ((r.season < season) | (r.week < week))]
    return np.linalg.lstsq(_X(r, ["base"]), r.half.values, rcond=None)[0]


def apply_k(cur, season, week):
    """Replace base for K rows with >= K_MIN_GAMES baseline games by the calibrated value (base_raw keeps the raw)."""
    if not K_CALIB:
        return cur
    cur = cur.copy()
    if "base_raw" not in cur:
        cur["base_raw"] = cur.base
    m = (cur.pos == "K") & cur.base.notna() & (cur.n_games >= K_MIN_GAMES)
    if m.any():
        b = fit_k(season, week)
        cur.loc[m, "base"] = np.clip(_X(cur.loc[m], ["base"]) @ b, 0, None)
    return cur
