"""Residual-calibrated edge weights (the model used for production projections).

Why: raw with/without splits (model.fit_edges) are confounded (absences cluster late in season, correlated injuries,
role drift), and the 2024 walk-forward showed they over-adjust. Here each edge weight beta[A_role -> B_role] is learned
directly as the average log-deviation of B's actual half-PPR from B's trailing baseline when A is out, relative to
unaffected players at the same position, scaled by f (share of B's baseline games A actually played in).
Ridge shrinkage toward 0 = empirical-Bayes prior of 'no effect' with effect sd tau.
"""
import numpy as np, pandas as pd

C = 2.0
TAU = 0.10      # prior sd of an edge effect (log scale)
# Nov 17 2026 (Week 10 post-mortem): graph edges are NOT applied to QB targets. On affected QB rows the v1 adjustment
# raised MAE vs the unadjusted baseline in both walk-forward tests (2025: +0.151 [0.05, 0.26]; 2026 wk1-10: +0.171
# [0.01, 0.34]) and lowered weekly Spearman (2025 .447 -> .441; 2026 .461 -> .452). See README "Week 10 review".
NO_GRAPH_POS = {"QB"}


def design(bt, recs):
    bt = bt.copy()
    bt["y"] = np.log((bt.half.clip(lower=0) + C) / (bt.base.clip(lower=0) + C))
    r = recs.dropna(subset=["log_factor"]).copy()
    r["feat"] = r.A_role + ">" + r.B_role
    X = r.pivot_table(index=["season", "week", "B"], columns="feat", values="f_present", aggfunc="sum").fillna(0)
    bt = bt.set_index(["season", "week", "gsis_id"])
    X.index.names = ["season", "week", "gsis_id"]
    X = X.reindex(bt.index).fillna(0)
    return bt, X


def fit(bt, recs):
    bt, X = design(bt, recs)
    u = bt[X.sum(axis=1) == 0].groupby("pos").y.mean()      # unaffected baseline drift by position
    yd = bt.y - bt.pos.map(u).fillna(0)
    sig2 = float(yd.var())
    lam = sig2 / TAU ** 2
    A = X.values
    beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ yd.values)
    n = (A > 0).sum(axis=0)
    se = np.sqrt(np.diag(sig2 * np.linalg.inv(A.T @ A + lam * np.eye(A.shape[1]))))
    return pd.DataFrame(dict(feat=X.columns, beta=beta, se=se, n=n)).set_index("feat")


def apply(cur, recs, beta, cap=np.log(1.8), ret=None):
    """recs: absence edges (A out). ret: optional return edges (A back after missing part of B's baseline)."""
    cur = cur.copy()
    r = recs.dropna(subset=["log_factor"]).copy() if len(recs) else pd.DataFrame()
    if len(r):
        r["feat"] = r.A_role + ">" + r.B_role
        r["contrib"] = r.feat.map(beta.beta).fillna(0) * r.f_present
    if ret is not None and len(ret):
        q = ret.copy(); q["feat"] = q.A_role + ">" + q.B_role
        q["contrib"] = -q.feat.map(beta.beta).fillna(0) * (1 - q.f_present)
        q["A_role"] = q.A_role + "-back"
        r = pd.concat([r, q], ignore_index=True)
    if len(r) == 0:
        cur["log_adj"] = 0.0; cur["adj"] = cur.base; cur["drivers"] = ""; return cur
    s = r.groupby("B").contrib.sum()
    cur["log_adj"] = cur.gsis_id.map(s).fillna(0).clip(-cap, cap)
    if "pos" in cur:
        cur.loc[cur.pos.isin(NO_GRAPH_POS), "log_adj"] = 0.0
    cur["adj"] = cur.base * np.exp(cur.log_adj)
    dr = r[r.contrib.abs() > 0.01].groupby("B").apply(
        lambda g: "; ".join(f"{a}({ar}) {np.exp(c)-1:+.0%}" for a, ar, c in zip(g.A_name, g.A_role, g.contrib)),
        include_groups=False)
    cur["drivers"] = cur.gsis_id.map(dr).fillna("")
    if "pos" in cur:
        cur.loc[cur.pos.isin(NO_GRAPH_POS), "drivers"] = ""
    return cur
