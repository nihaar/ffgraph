"""Injury-impact dependency graph: roles, with/without edge estimation (empirical Bayes), projection adjuster."""
import numpy as np, pandas as pd

WIN = 6            # trailing team games used to define roles
C = 2.0            # smoothing constant for log ratios (half-PPR pts)
KEY_ABSENT = ["QB1", "RB1", "RB2", "WR1", "WR2", "WR3", "TE1", "OL"]   # node roles whose absence propagates
BENEF = ["QB1", "RB1", "RB2", "WR1", "WR2", "WR3", "TE1", "K1",       # roles that receive deltas
         "RB3", "WR4", "TE2"]                                           # fallback (depth) roles, see fallback_roles
ROLE_SLOTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "K": 1, "OL": 5}
MAX_LOG = np.log(1.8)  # cap on total multiplicative adjustment (both directions)
# model variants (chosen on a 2024 walk-forward validation, then evaluated on 2025 holdout)
CONFIG = dict(same_season=True,      # with/without splits computed within a team-season (controls drift/aging)
              absent_roles=KEY_ABSENT,  # which absent-node types propagate
              min_prior_z=0.0,       # zero-out role priors whose |prior|/se < z
              calib=None)            # per absent-role scale on log-adjustments (from out-of-sample calibration slopes)


def assign_roles(d):
    """Role of each rostered player at each team game, using ONLY the prior WIN team games (no leakage).
    QB/RB/WR/TE ranked by trailing usage, OL top-5 by trailing offensive snaps, K by kick attempts."""
    d = d.copy()
    out = []
    for team, g in d.groupby("team"):
        u = g.pivot_table(index="tgi", columns="gsis_id", values="usage", aggfunc="sum").fillna(0)
        u = u.reindex(range(int(g.tgi.max()) + 1), fill_value=0)
        tr = u.rolling(WIN, min_periods=1).sum().shift(1).fillna(0)
        trs = tr.stack().rename("trail").reset_index()
        trs["team"] = team
        out.append(trs)
    tr = pd.concat(out)
    d = d.merge(tr, on=["team", "tgi", "gsis_id"], how="left")
    d["trail"] = d.trail.fillna(0)
    d["role"] = None
    on_team = ~d.status.isin(["CUT", "RET", "TRD", "TRC", "TRT", "EXE"])  # still with club
    elig = on_team & (d.trail > 0) & d.pos.isin(list(ROLE_SLOTS))
    e = d[elig].copy()
    e["rk"] = e.groupby(["team", "tgi", "pos"]).trail.rank(ascending=False, method="first")
    e = e[e.rk <= e.pos.map(ROLE_SLOTS)]
    # minimal trailing involvement so a 1-snap guy isn't "WR3"; OL must average 30+ snaps
    mins = {"QB": 25, "RB": 8, "WR": 6, "TE": 5, "K": 2, "OL": 60}
    e = e[e.trail >= e.pos.map(mins)]
    e["role"] = np.where(e.pos == "OL", "OL", e.pos + e.rk.astype(int).astype(str))
    d.loc[e.index, "role"] = e.role
    d["key_absent"] = d.role.isin(KEY_ABSENT) & ~d.active & d.played
    return d


FALLBACK_SLOT = {"RB": "RB3", "WR": "WR4", "TE": "TE2"}   # own labels -> own (ridge-shrunk) edge weights
FALLBACK_MIN = {"RB": 8, "WR": 6, "TE": 5}     # same trailing-usage minimums as assign_roles


def fallback_roles(cur, out_ids=()):
    """Role-less skill players with real trailing usage (e.g. WR4 by usage, or a rookie whose usage is recent) get
    a depth role (RB3/WR4/TE2) as a BENEFICIARY role so absence and return edges reach them. Not applied to OUT
    players, so it never creates new absence sources. Marks role_fallback=True."""
    cur = cur.copy()
    m = (cur.role.isna() & cur.pos.isin(list(FALLBACK_SLOT)) & ~cur.gsis_id.isin(set(out_ids))
         & (cur.trail >= cur.pos.map(FALLBACK_MIN).fillna(np.inf)))
    cur["role_fallback"] = m
    cur.loc[m, "role"] = cur.loc[m, "pos"].map(FALLBACK_SLOT)
    return cur


def _within_var(d):
    """Within-player variance of log(pts+C) by position (sampling noise for EB)."""
    a = d[d.active & d.pos.isin(["QB", "RB", "WR", "TE", "K"])].copy()
    a["lp"] = np.log(a.half.clip(lower=0) + C)
    v = a.groupby(["gsis_id", "season"]).filter(lambda x: len(x) >= 4).groupby(["gsis_id", "season", "pos"]).lp.var()
    return v.groupby(level="pos").mean().to_dict()


def fit_edges(d, cfg=None):
    """d: role-assigned player-team-game history (already restricted to the training window).
    Returns (pairs, priors): pairs = per (team, A, B) with/without splits + EB posterior log-multiplier."""
    cfg = {**CONFIG, **(cfg or {})}
    sig2 = _within_var(d)
    absent_ids = d.loc[d.key_absent, ["team", "gsis_id"]].drop_duplicates()
    A = d.merge(absent_ids, on=["team", "gsis_id"])
    A = A[A.active | A.key_absent][["team", "tgi", "gsis_id", "active", "key_absent", "role", "pos"]]
    A = A.rename(columns={"gsis_id": "A", "active": "A_played", "role": "A_role", "pos": "A_pos"})
    B = d[d.active & d.pos.isin(["QB", "RB", "WR", "TE", "K"])][["team", "tgi", "gsis_id", "half", "role", "pos", "name"]]
    B = B.rename(columns={"gsis_id": "B", "role": "B_role", "pos": "B_pos", "name": "B_name"})
    m = A.merge(B, on=["team", "tgi"])
    m = m[m.A != m.B]
    m["lp"] = np.log(m.half.clip(lower=0) + C)
    m = m.merge(d[["team", "tgi", "season"]].drop_duplicates(["team", "tgi"]), on=["team", "tgi"])
    gk = ["team", "A", "B"] + (["season"] if cfg["same_season"] else [])
    wo = m[m.key_absent]
    # roles in the pair are taken from games where A was absent (B role is its trailing role then)
    wo_g = wo.groupby(gk).agg(
        n_wo=("half", "size"), pts_wo=("half", "mean"), lp_wo=("lp", "mean"),
        A_role=("A_role", lambda s: s.mode().iat[0] if s.notna().any() else None),
        B_role=("B_role", lambda s: s.mode().iat[0] if s.notna().any() else None),
        B_pos=("B_pos", "first"), B_name=("B_name", "first"), A_pos=("A_pos", "first"))
    w_g = m[m.A_played].groupby(gk).agg(n_w=("half", "size"), pts_w=("half", "mean"), lp_w=("lp", "mean"))
    p = wo_g.join(w_g, how="inner").reset_index()
    p = p[(p.n_w >= 3) & p.A_role.notna() & p.B_role.isin(BENEF) & p.B_pos.isin(list(sig2))]
    p.loc[p.A_pos == "OL", "A_role"] = "OL"
    p = p[p.A_role.isin(cfg["absent_roles"])]
    p["obs"] = np.log((p.pts_wo.clip(lower=0) + C) / (p.pts_w.clip(lower=0) + C))
    p["v"] = p.B_pos.map(sig2) * (1 / p.n_wo + 1 / p.n_w)
    if cfg["same_season"]:  # combine per-season within-splits into one pair estimate (inverse-variance)
        p["wt"] = 1 / p.v
        p["obs_w"] = p.obs * p.wt
        agg = p.groupby(["team", "A", "B"]).agg(obs_w=("obs_w", "sum"), wt=("wt", "sum"), n_wo=("n_wo", "sum"),
                                                 n_w=("n_w", "sum"), pts_wo=("pts_wo", "mean"), pts_w=("pts_w", "mean"),
                                                 A_role=("A_role", "last"), B_role=("B_role", "last"),
                                                 B_pos=("B_pos", "first"), B_name=("B_name", "first"),
                                                 A_pos=("A_pos", "first"), last_season=("season", "max")).reset_index()
        agg["obs"] = agg.obs_w / agg.wt; agg["v"] = 1 / agg.wt
        p = agg.drop(columns=["obs_w", "wt"])
    # empirical-Bayes prior per (A_role -> B_role): DerSimonian-Laird random-effects mean + tau^2
    pri = []
    for (ar, br), g in p.groupby(["A_role", "B_role"]):
        w = 1 / g.v
        mu_fe = (w * g.obs).sum() / w.sum()
        Q = (w * (g.obs - mu_fe) ** 2).sum()
        k = len(g)
        tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0.0
        wr = 1 / (g.v + tau2)
        mu = (wr * g.obs).sum() / wr.sum()
        se = np.sqrt(1 / wr.sum())
        # shrink the role prior itself toward 0 when thin (k small): extra precision-weight on 0
        mu = mu * k / (k + 5)
        if abs(mu) / se < cfg["min_prior_z"]:
            mu = 0.0
        pri.append(dict(A_role=ar, B_role=br, k=k, prior=mu, prior_se=se, tau2=max(tau2, 0.005),
                        mean_pts_w=g.pts_w.mean(), mean_pts_wo=g.pts_wo.mean()))
    pri = pd.DataFrame(pri)
    p = p.merge(pri[["A_role", "B_role", "prior", "tau2"]], on=["A_role", "B_role"], how="left")
    p["prior"] = p.prior.fillna(0); p["tau2"] = p.tau2.fillna(0.005)
    p["post"] = (p.obs / p.v + p.prior / p.tau2) / (1 / p.v + 1 / p.tau2)
    p["shrink"] = (1 / p.tau2) / (1 / p.v + 1 / p.tau2)  # weight on prior
    return p, pri


def baseline(d, upto_tgi=None, n=8, decay=0.85, prior_season_w=0.6, season=None):
    """Trailing-weighted half-PPR average over a player's last n active games before the cutoff.
    d must be restricted to history (games before the target week). Returns per gsis_id: base, n_games, plus
    the list of (team, tgi, weight) used, for the 'fraction of baseline games with A present' term."""
    a = d[d.active & d.pos.isin(["QB", "RB", "WR", "TE", "K"])].sort_values(["gsis_id", "season", "week"])
    a = a.groupby("gsis_id").tail(n).copy()
    a["k"] = a.groupby("gsis_id").cumcount(ascending=False)
    a["w"] = decay ** a.k
    if season is not None:
        a.loc[a.season < season, "w"] *= prior_season_w
    b = a.groupby("gsis_id").apply(lambda g: pd.Series(dict(base=np.average(g.half, weights=g.w), n_games=len(g))),
                                   include_groups=False)
    return b, a[["gsis_id", "team", "tgi", "w"]]


def adjust(cur, out_ids, pairs, pri, hist, base_games, cfg=None):
    """cur: current-week frame with gsis_id, team, role (trailing), base. out_ids: set of gsis_ids ruled out.
    For each OUT player A that holds a key role on his team, each active teammate B gets factor
       m / (f + (1-f) m), m = exp(posterior log-multiplier), f = weighted share of B's baseline games A played in.
    Log-factors from multiple absences add, capped at +-MAX_LOG."""
    cur = cur.copy()
    cur["log_adj"] = 0.0
    cur["drivers"] = ""
    pidx = pairs.set_index(["team", "A", "B"])
    pr = pri.set_index(["A_role", "B_role"]).prior.to_dict() if len(pri) else {}
    played = hist[hist.active][["gsis_id", "team", "tgi"]]
    present = set(zip(played.gsis_id, played.team, played.tgi))
    cfg = {**CONFIG, **(cfg or {})}
    outs = cur[cur.gsis_id.isin(out_ids) & cur.role.isin(cfg["absent_roles"])]
    recs = []
    for _, a in outs.iterrows():
        mates = cur[(cur.team == a.team) & (cur.gsis_id != a.gsis_id) & ~cur.gsis_id.isin(out_ids) & cur.role.isin(BENEF)]
        for i, b in mates.iterrows():
            key = (a.team, a.gsis_id, b.gsis_id)
            if key in pidx.index:
                lm = float(pidx.loc[key, "post"]); src = "pair"
                if not np.isfinite(lm):
                    lm = pr.get((a.role, b.role), 0.0); src = "prior"
            else:
                lm = pr.get((a.role, b.role), 0.0); src = "prior"
            bg = base_games[base_games.gsis_id == b.gsis_id]
            if len(bg) == 0:
                continue
            pres = np.array([(a.gsis_id, t, g) in present for t, g in zip(bg.team, bg.tgi)])
            f = float((bg.w * pres).sum() / bg.w.sum())
            m = np.exp(lm)
            fac = np.log(m / (f + (1 - f) * m))
            if cfg.get("calib") is not None:
                fac *= cfg["calib"].get(a.role, 0.0)
            cur.loc[i, "log_adj"] += fac
            recs.append(dict(team=a.team, A=a.gsis_id, A_name=a["name"], A_role=a.role, B=b.gsis_id, B_name=b["name"],
                             B_role=b.role, log_mult=lm, src=src, f_present=f, log_factor=fac))
            if abs(fac) > 0.02:
                cur.loc[i, "drivers"] += f"{a['name']}({a.role}) {np.exp(fac)-1:+.0%}; "
    cur["log_adj"] = cur.log_adj.clip(-MAX_LOG, MAX_LOG)
    cur["adj"] = cur.base * np.exp(cur.log_adj)
    return cur, pd.DataFrame(recs)


def primary_roles(hist, cur, window=17, min_games=3):
    """'Primary' (healthy-depth-chart) role: rank by usage per ACTIVE game over the team's last `window` games.
    Unlike trailing roles, a starter who has missed the last few weeks keeps his role here."""
    out = {}
    for team, g in hist.groupby("team"):
        last = sorted(g.tgi.unique())[-window:]
        h = g[g.tgi.isin(last) & g.active & g.pos.isin(list(ROLE_SLOTS))]
        u = h.groupby(["gsis_id", "pos"]).agg(u=("usage", "mean"), n=("usage", "size")).reset_index()
        roster = cur[(cur.team == team) & ~cur.status.isin(["CUT", "RET", "TRD", "TRC", "TRT", "EXE"])].gsis_id
        u = u[u.gsis_id.isin(set(roster)) & (u.n >= min_games)]
        u["rk"] = u.groupby("pos").u.rank(ascending=False, method="first")
        u = u[u.rk <= u.pos.map(ROLE_SLOTS)]
        for _, r in u.iterrows():
            out[r.gsis_id] = "OL" if r.pos == "OL" else f"{r.pos}{int(r.rk)}"
    return out


RETURN_ROLES = ["QB1", "RB1", "WR1", "TE1"]   # only 'star returns' are propagated (untested, keep it narrow)


def return_edges(cur, out_ids, prim, hist, base_games):
    """Players who are back (not OUT) but missed some of a teammate's baseline games: the teammate's baseline is
    partly an 'A-absent' sample, so undo that share. Returns rows with f_present; contribution = -beta*(1-f).
    NOTE: not covered by the backtest (backtest only propagates absences)."""
    played = hist[hist.active][["gsis_id", "team", "tgi"]]
    present = set(zip(played.gsis_id, played.team, played.tgi))
    recs = []
    As = cur[cur.gsis_id.map(prim).isin(RETURN_ROLES) & ~cur.gsis_id.isin(out_ids)]
    for _, a in As.iterrows():
        mates = cur[(cur.team == a.team) & (cur.gsis_id != a.gsis_id) & ~cur.gsis_id.isin(out_ids) & cur.role.isin(BENEF)]
        for _, b in mates.iterrows():
            bg = base_games[base_games.gsis_id == b.gsis_id]
            if len(bg) == 0:
                continue
            pres = np.array([(a.gsis_id, t, g) in present for t, g in zip(bg.team, bg.tgi)])
            f = float((bg.w * pres).sum() / bg.w.sum())
            if 1 - f > 0.05:
                recs.append(dict(team=a.team, A=a.gsis_id, A_name=a["name"], A_role=prim[a.gsis_id], B=b.gsis_id,
                                 B_name=b["name"], B_role=b.role, f_present=f))
    return pd.DataFrame(recs)


def load_roles():
    """Cached role-assigned player-game table (data/proc/roles.parquet); built on first use."""
    import os
    from . import data
    f = os.path.join(data.PROC, "roles.parquet")
    d, _ = data.build()                      # also resets caches if the scoring config changed
    if not os.path.exists(f):
        assign_roles(d).to_parquet(f)
    return pd.read_parquet(f)
