"""v2: trait-conditioned, player-specific edge weights with hierarchical (ridge) partial pooling.

For a teammate B of player A, the effect on log(B pts) of A being absent is
    beta(A,B) = beta_role[A_role>B_role] + sum_k gamma_k[A_role>B_pos] * z_k(A)        # league prior by trait
              + u_A[A>B_pos] + v_AB[A>B]                                              # player / pair specific
with Gaussian priors (sd TAU_*) -> ridge. Trait z_k(A) = A's trailing 17-game profile, standardized within role.
The projection uses x = absent_now - (absent share of B's baseline games), so the SAME beta handles
  absence (x = f_present) and return of a player whose absence is baked into B's baseline (x = -(1-f_present)).
Unlike v1, the backtest trains and evaluates both absence and return rows.
"""
import os
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from . import data, model, traits

C = 2.0
TAU = {"R": 0.10, "T": 0.05, "A": 0.07, "P": 0.07}
ZCAP = 2.5
_PROF = None


def prof_table():
    """Cumulative-through-each-game trailing profile (last 17 games INCLUDING the game), looked up strictly before."""
    global _PROF
    if _PROF is None:
        pg = traits.player_games()
        pg = pg.sort_values(["gsis_id", "season", "week"]).copy()
        roll = pg.groupby("gsis_id")[traits.SUMS].rolling(17, min_periods=1).sum().reset_index(level=0, drop=True)
        pr = traits.derive(pd.concat([pg[["gsis_id", "season", "week"]], roll], axis=1))
        pr["t"] = (pr.season * 100 + pr.week).astype("int64")
        _PROF = pr.sort_values("t")
    return _PROF


def norms(prof, upto_season=2024):
    """League mean/sd of each trait among qualified profiles (fixed on seasons <= upto_season)."""
    p = prof[prof.season <= upto_season]
    out = {}
    for tr, (den, mn) in traits.MIN_DEN.items():
        x = p.loc[p[den] >= mn, tr]
        out[tr] = (float(x.mean()), float(x.std()))
    return out


NORMS = None


def attach_traits(r):
    """r: rows with A, season, week. Adds z_<trait> for A (profile strictly before that week)."""
    global NORMS
    prof = prof_table()
    if NORMS is None:
        NORMS = norms(prof)
    r = r.copy()
    r["t"] = (r.season * 100 + r.week).astype("int64")
    r["_i"] = np.arange(len(r))
    dens = sorted({d for d, _ in traits.MIN_DEN.values()})
    cols = ["gsis_id", "t"] + list(traits.MIN_DEN) + dens
    m = pd.merge_asof(r.sort_values("t"), prof[cols].rename(columns={"gsis_id": "A"}).drop_duplicates(),
                      on="t", by="A", allow_exact_matches=False, suffixes=("", "_prof"))
    for tr, (den, mn) in traits.MIN_DEN.items():
        mu, sd = NORMS[tr]
        z = ((m[tr] - mu) / sd).clip(-ZCAP, ZCAP)
        m["z_" + tr] = z.where(m[den] >= mn)
    return m.sort_values("_i").drop(columns=["_i", "t"] + list(traits.MIN_DEN) + dens)


def long_feats(r, use=("R", "T", "A", "P")):
    """r: edge rows with season, week, A, B, A_role, B_role, x. Returns long (season, week, B, feat, val)."""
    r = r.copy()
    r["B_pos"] = r.B_role.str.replace(r"\d", "", regex=True)
    out = []
    if "R" in use:
        out.append(r.assign(feat="R:" + r.A_role + ">" + r.B_role, val=r.x))
    if "T" in use:
        for (ar, bp), trs in traits.EDGE_TRAITS.items():
            for tr in ([trs] if isinstance(trs, str) else trs):
                s = r[(r.A_role == ar) & (r.B_pos == bp)]
                z = s.get("z_" + tr)
                if z is None: continue
                s = s.assign(feat=f"T:{ar}>{bp}:{tr}", val=s.x * z.fillna(0))
                out.append(s[s.val != 0])
    if "A" in use:
        out.append(r.assign(feat="A:" + r.A + ">" + r.B_pos, val=r.x))
    if "P" in use:
        out.append(r.assign(feat="P:" + r.A + ">" + r.B, val=r.x))
    f = pd.concat(out, ignore_index=True)
    return f[["season", "week", "B", "feat", "val"]]


def fit(bt, edges, use=("R", "T", "A", "P"), tau=None, with_se=False):
    tau = {**TAU, **(tau or {})}
    bt = bt.copy()
    bt["y"] = np.log((bt.half.clip(lower=0) + C) / (bt.base.clip(lower=0) + C))
    lf = long_feats(edges, use)
    keys = lf[["season", "week", "B"]].drop_duplicates()
    aff = bt.merge(keys.rename(columns={"B": "gsis_id"}), on=["season", "week", "gsis_id"], how="left", indicator=True)
    u = aff[aff._merge == "left_only"].groupby("pos").y.mean()
    rows = aff[aff._merge == "both"].copy()
    rows["yd"] = rows.y - rows.pos.map(u).fillna(0)
    sig2 = float((bt.y - bt.pos.map(u).fillna(0)).var())
    rows["ri"] = np.arange(len(rows))
    lf = lf.merge(rows[["season", "week", "gsis_id", "ri"]].rename(columns={"gsis_id": "B"}), on=["season", "week", "B"])
    lf = lf.groupby(["ri", "feat"], as_index=False).val.sum()
    feats = pd.Index(sorted(lf.feat.unique()))
    X = sp.csr_matrix((lf.val.values, (lf.ri.values, feats.get_indexer(lf.feat))), shape=(len(rows), len(feats)))
    lam = np.array([sig2 / tau[f[0]] ** 2 for f in feats])
    A = (X.T @ X + sp.diags(lam)).tocsc()
    beta = spsolve(A, X.T @ rows.yd.values)
    out = pd.DataFrame(dict(feat=feats, beta=beta, n=np.asarray((X != 0).sum(axis=0)).ravel())).set_index("feat")
    if with_se:
        Ad = A.toarray(); out["se"] = np.sqrt(np.diag(sig2 * np.linalg.inv(Ad)))
    return out


def predict_log(edges, beta, use=("R", "T", "A", "P")):
    lf = long_feats(edges, use)
    lf["contrib"] = lf.val * lf.feat.map(beta.beta).fillna(0)
    return lf


def apply(cur, edges, beta, cap=np.log(1.8), use=("R", "T", "A", "P")):
    """cur: rows with gsis_id, base. edges: rows incl. x (absence: f; return: -(1-f)), season, week."""
    cur = cur.copy()
    if len(edges) == 0:
        cur["log_adj"] = 0.0; cur["adj"] = cur.base; cur["drivers"] = ""; return cur, edges
    lf = predict_log(edges, beta, use)
    s = lf.groupby("B").contrib.sum()
    cur["log_adj"] = cur.gsis_id.map(s).fillna(0).clip(-cap, cap)
    cur["adj"] = cur.base * np.exp(cur.log_adj)
    # per-edge contribution (sum over feature levels) for drivers
    e = edges.copy()
    e["_k"] = np.arange(len(e))
    lf2 = long_feats(e.assign(B=e._k.astype(str)), use)       # reuse feature builder keyed by edge
    lf2["contrib"] = lf2.val * lf2.feat.map(beta.beta).fillna(0)
    ce = lf2.groupby("B").contrib.sum()
    e["contrib"] = e._k.astype(str).map(ce).fillna(0).values
    lab = np.where(e.kind == "return", e.A_role + "-back", e.A_role)
    e["lab"] = lab
    dr = e[e.contrib.abs() > 0.01].groupby("B").apply(
        lambda g: "; ".join(f"{a}({ar}) {np.exp(c)-1:+.0%}" for a, ar, c in zip(g.A_name, g.lab, g.contrib)), include_groups=False)
    cur["drivers"] = cur.gsis_id.map(dr).fillna("") if len(dr) else ""
    return cur, e.drop(columns=["_k"])


def return_edges(cur, out_ids, prim, hist, base_games, roles=tuple(model.RETURN_ROLES) + ("RB2", "WR2", "WR3", "OL")):
    """A (primary role, active now) missed some of B's baseline games played FOR THIS TEAM while A was on the roster."""
    played = set(zip(*[hist.loc[hist.active, c] for c in ["gsis_id", "team", "tgi"]]))
    onroster = set(zip(*[hist.loc[~hist.status.isin(["CUT", "RET", "TRD", "TRC", "TRT", "EXE"]), c] for c in ["gsis_id", "team", "tgi"]]))
    recs = []
    As = cur[cur.gsis_id.map(prim).isin(roles) & ~cur.gsis_id.isin(out_ids)]
    bgg = {k: g for k, g in base_games.groupby("gsis_id")}
    for _, a in As.iterrows():
        mates = cur[(cur.team == a.team) & (cur.gsis_id != a.gsis_id) & ~cur.gsis_id.isin(out_ids) & cur.role.isin(model.BENEF)]
        for _, b in mates.iterrows():
            bg = bgg.get(b.gsis_id)
            if bg is None: continue
            on = np.array([(a.gsis_id, t, g) in onroster and t == a.team for t, g in zip(bg.team, bg.tgi)])
            if on.sum() == 0: continue
            pres = np.array([(a.gsis_id, t, g) in played for t, g in zip(bg.team, bg.tgi)])
            w = bg.w.values
            f = float((w * pres * on).sum() / (w * on).sum())
            if 1 - f > 0.05:
                Arole = prim[a.gsis_id]
                recs.append(dict(team=a.team, A=a.gsis_id, A_name=a["name"], A_role=Arole, B=b.gsis_id, B_name=b["name"],
                                 B_role=b.role, f_present=f))
    return pd.DataFrame(recs)
