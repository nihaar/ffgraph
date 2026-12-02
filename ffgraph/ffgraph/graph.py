"""Export the dependency graph (nodes + edges with weights and mechanism splits) for a given week."""
import numpy as np, pandas as pd
from . import model, data

MECH_COLS = ["tgt_share", "adot", "epa_tgt", "rush_epa", "gl_carries", "sack_rate", "hit_rate", "epa_db"]


def mech_splits(hist, pairs):
    """With/without means of mechanism stats for B, for every (team, A, B) pair that has a 'without' sample."""
    mech = data.pbp_mech()
    keyp = pairs[["team", "A", "B"]].drop_duplicates()
    A = hist.merge(keyp[["team", "A"]].drop_duplicates(), left_on=["team", "gsis_id"], right_on=["team", "A"])
    A = A[A.active | A.key_absent][["team", "tgi", "season", "week", "A", "key_absent"]]
    B = hist[hist.active][["team", "tgi", "gsis_id"]].rename(columns={"gsis_id": "B"})
    m = A.merge(B, on=["team", "tgi"]).merge(keyp, on=["team", "A", "B"])
    m = m.merge(mech, left_on=["season", "week", "team", "B"], right_on=["season", "week", "team", "gsis_id"], how="left")
    g = m.groupby(["team", "A", "B", "key_absent"])[MECH_COLS].mean().unstack("key_absent")
    g.columns = [f"{c}_{'wo' if k else 'w'}" for c, k in g.columns]
    return g.reset_index()


def export(cur, pairs, pri, hist, out_prefix):
    """cur: current week frame with roles. Writes nodes/edges CSV for every team."""
    pidx = pairs.set_index(["team", "A", "B"])
    prior = pri.set_index(["A_role", "B_role"])
    nodes = cur[cur.role.notna()][["team", "gsis_id", "name", "pos", "role", "base"]].copy()
    edges = []
    for team, g in nodes.groupby("team"):
        As = g[g.role.isin(model.KEY_ABSENT)]
        Bs = g[g.role.isin(model.BENEF)]
        for _, a in As.iterrows():
            for _, b in Bs.iterrows():
                if a.gsis_id == b.gsis_id:
                    continue
                pr = prior.loc[(a.role, b.role)] if (a.role, b.role) in prior.index else None
                e = dict(team=team, A=a.gsis_id, A_name=a["name"], A_role=a.role, B=b.gsis_id, B_name=b["name"],
                         B_role=b.role, prior_log_mult=float(pr.prior) if pr is not None else 0.0)
                k = (team, a.gsis_id, b.gsis_id)
                if k in pidx.index:
                    r = pidx.loc[k]
                    e.update(n_with=int(r.n_w), n_without=int(r.n_wo), pts_with=r.pts_w, pts_without=r.pts_wo,
                             obs_log_mult=r.obs, post_log_mult=r.post, weight_on_prior=r.shrink)
                else:
                    e.update(n_with=np.nan, n_without=0, post_log_mult=e["prior_log_mult"], weight_on_prior=1.0)
                e["mult_if_A_out"] = float(np.exp(e["post_log_mult"]))
                edges.append(e)
    edges = pd.DataFrame(edges)
    ms = mech_splits(hist, pairs[pairs.team.isin(nodes.team.unique())])
    edges = edges.merge(ms, on=["team", "A", "B"], how="left")
    nodes.to_csv(out_prefix + "_nodes.csv", index=False)
    edges.to_csv(out_prefix + "_edges.csv", index=False)
    return nodes, edges
