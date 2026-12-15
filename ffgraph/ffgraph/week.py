"""Weekly run: current injury report -> OUT set -> graph-adjusted projections -> compare to FantasyPros ECR."""
import os, re, json, glob, sys, warnings, datetime
import numpy as np, pandas as pd, requests
from . import resid2, data, model, graph, resid, backtest, calib, stack, config, fetch
from .names import norm, FP_TEAM
warnings.filterwarnings("ignore")
OUT = os.path.join(data.ROOT, "out")
ESPN_TEAM = {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
                 "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
                 "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
                 "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
                 "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
                 "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
                 "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
                 "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS"}
OUT_STATUSES = {"Out", "Injured Reserve", "Doubtful", "Suspension", "Physically Unable to Perform"}
TOPN = {"QB": 24, "RB": 48, "WR": 60, "TE": 24, "K": 24}


def espn_injuries(path=None):
    if path is None:
        r = requests.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries", timeout=30)
        r.raise_for_status()
        path = os.path.join(data.RAW, f"espn_injuries_{datetime.datetime.now():%Y%m%d_%H%M}.json")
        open(path, "w").write(r.text)
    j = json.load(open(path))
    rows = []
    for t in j["injuries"]:
        for x in t["injuries"]:
            a = x["athlete"]
            rows.append(dict(team_name=t["displayName"], name=a["displayName"], nk=norm(a["displayName"]),
                             pos=a.get("position", {}).get("abbreviation"), status=x["status"], date=x["date"],
                             comment=x.get("shortComment", "")))
    return pd.DataFrame(rows), path


def parse_fp(path):
    h = open(path).read()
    m = re.search(r"var ecrData = (\{.*?\});\s*\n", h, re.S)
    d = json.loads(m.group(1))
    df = pd.DataFrame(d["players"])
    df["team"] = df.player_team_id.replace(FP_TEAM)
    df["nk"] = df.player_name.map(norm)
    return df, d.get("scoring"), d.get("last_updated")


def ensure_backtests(seasons=(2023, 2024, 2025)):
    """Walk-forward backtests for completed seasons are training data for the edge weights. They are derived from
    nflverse data and your scoring config, so they are generated on first use (a few minutes) and cached in out/."""
    for s in seasons:
        need = [f"backtest_{s}_v1_season_all_{x}.csv" for x in ("rows", "edges_applied")]
        if not all(os.path.exists(os.path.join(OUT, n)) for n in need):
            print(f"[week] building {s} walk-forward backtest (first run only)...", flush=True)
            backtest.run(season=s, weeks=range(1, 19), cfg=dict(same_season=True), tag="_v1_season_all")


def train_betas(season, week):
    """Edge weights trained on walk-forward residuals: 2024, 2025 full seasons + current season weeks < week."""
    tag = "_v1_season_all"
    os.makedirs(OUT, exist_ok=True)
    ensure_backtests()
    f = os.path.join(OUT, f"backtest_{season}{tag}_rows.csv")
    need = True
    if os.path.exists(f):
        need = pd.read_csv(f, usecols=["week"]).week.max() < week - 1
    if need:
        backtest.run(season=season, weeks=range(1, week), cfg=dict(same_season=True), tag=tag)
    bts, rcs = [], []
    for s in (2024, 2025, season):
        b = pd.read_csv(os.path.join(OUT, f"backtest_{s}{tag}_rows.csv")); r = pd.read_csv(os.path.join(OUT, f"backtest_{s}{tag}_edges_applied.csv"))
        if s == season:
            b = b[b.week < week]; r = r[r.week < week]
        r["season"] = s; bts.append(b); rcs.append(r)
    beta = resid.fit(pd.concat(bts), pd.concat(rcs))
    beta.to_csv(os.path.join(OUT, f"edge_betas_{season}_w{week:02d}.csv"))
    return beta


V2_USE = ("R", "T", "A", "P")
FALLBACK_ROLES = False  # model.fallback_roles: tested, did NOT hold on the 2025 holdout (README "Fallback roles")
BENCH_RESPECT_STARTER = True   # Week-14 fix: the backup-QB bench rule never zeroes the week's expected starter


def backup_qb_bench(adj, prim, out_ids, qb_start):
    """Boolean mask of `adj` rows zeroed by the backup-QB bench rule: a QB who is this week's QB1 by role but is not
    the team's primary (healthy-season) QB1, while that primary QB1 is active. With BENCH_RESPECT_STARTER the week's
    depth-chart / announced starter (`qb_start`, the same signal x_seed uses) is never benched.
    Week-14 fix (Dec 15 2026): W14 IND: Richardson (started, 26.5 pts) was zeroed because primary_roles named Riley
    Leonard (no 2026 snaps) QB1. Historical check 2023-26 (accuracy/qb_bench_check_wk14.py): wrong benches 57 -> 9 of 101.
    """
    back_qb1 = {t for t, g in adj.gsis_id.groupby(adj.team) for x in g if prim.get(x) == "QB1" and x not in out_ids}
    bench = (adj.pos == "QB") & (adj.role == "QB1") & (adj.gsis_id.map(prim) != "QB1") & adj.team.isin(back_qb1)
    if BENCH_RESPECT_STARTER:
        bench &= adj.gsis_id != adj.team.map(qb_start)
    return bench


def train_betas_v2(season, week):
    from . import backtest_v2
    f = os.path.join(OUT, f"backtest_{season}_v2_edges.csv")
    force = (not os.path.exists(f)) or pd.read_csv(f, usecols=["week"]).week.max() < week - 1
    if force:
        for x in [f, f.replace(".csv", "_raw.csv")]:
            if os.path.exists(x): os.remove(x)
    tr = [backtest_v2.prepare(s) for s in (2023, 2024, 2025)] + [backtest_v2.prepare(season, range(1, week))]
    bt = pd.concat([x[0] for x in tr]); e = pd.concat([x[1] for x in tr])
    beta = resid2.fit(bt, e, use=V2_USE)
    beta.to_csv(os.path.join(OUT, f"edge_betas_v2_{season}_w{week:02d}.csv"))
    return beta


def run(season=None, week=8, espn_path=None, extra_out=(), tag="", fp_glob=None, k_path=None, ecr=True):
    """fp_glob/k_path: saved FantasyPros pages ({p} = qb/rb/wr/te). Default: fetch current-week pages at runtime
    (data/raw/fp/). If they are unavailable (or ecr=False) the run still produces model projections, without ECR columns."""
    season = season or config.default_season()
    d, tg = data.build()
    r = model.assign_roles(d)
    hist = r[(r.season < season) | ((r.season == season) & (r.week < week))]
    pairs, pri = model.fit_edges(hist)
    base, bg = model.baseline(hist, season=season)
    cur = r[(r.season == season) & (r.week == week)].copy()
    cur = cur.merge(base, left_on="gsis_id", right_index=True, how="left")
    # calibrated baseline (calib.py): points blended with targets/snaps (WR/TE), carries/targets (RB), Vegas implied
    # team total (QB); fit walk-forward on 2023..season-1 + this season's weeks < week. Raw points baseline = base_raw.
    # + opponent terms (oppd.py, Nov 2026): QB base*opp EPA/dropback allowed, RB base*opp RB points allowed (shrunk DvP)
    # injuries first: ESPN "Questionable" feeds the QB x_q term (Nov 17 2026) together with nflverse report_status
    inj, epath = espn_injuries(espn_path)
    cur["nk"] = cur.name.map(norm)
    q_ids = set(inj.loc[inj.status == "Questionable"].assign(team=inj.team_name.map(ESPN_TEAM))
                .merge(cur[["team", "nk", "gsis_id"]], on=["team", "nk"]).gsis_id)
    # target-week starting QB per team (calib x_seed, Dec 2026): depth-chart QB1, or QB2 when QB1 is Out/Doubtful/IR
    # on the ESPN feed; data/raw/qb_starters_<season>_w<WW>.json ({team: gsis_id}) overrides (announced starters).
    inj_out = set(inj.loc[inj.status.isin(OUT_STATUSES)].assign(team=inj.team_name.map(ESPN_TEAM))
                  .merge(cur[["team", "nk", "gsis_id"]], on=["team", "nk"]).gsis_id)
    qb_start = {}
    for t, ids in calib.depth_qb1(season).items():
        healthy = [g for g in ids if g not in inj_out and g not in set(cur.loc[cur.status == "RES", "gsis_id"])]
        if healthy:
            qb_start[t] = healthy[0]
    ov = os.path.join(data.RAW, f"qb_starters_{season}_w{week:02d}.json")
    if os.path.exists(ov):
        qb_start.update(json.load(open(ov)))
    ecr_tried = False
    if fp_glob is None and ecr:
        ecr_tried = True
        paths = fetch.fetch_fp(week)
        if paths:
            fp_glob = os.path.join(fetch.FP_DIR, f"week{week:02d}_{{p}}.html"); k_path = paths["k"]
    live_ecr = stack.load_ecr(fp_glob) if (stack.STACK and fp_glob) else None
    if stack.STACK and live_ecr is None:
        print("[week] WARNING: no FantasyPros ECR pages found; stack runs without the ECR terms (model-only fit)")
    # Dec 2026 production stack (ACCURACY.md, experiments 1a + 4): ECR base + learned blend + role-change features.
    # `cur_f` = raw trailing base + x_* features; calib.apply gives the previous calibrated baseline (kept as base_cal);
    # stack.apply then replaces `base` for QB/RB/WR/TE. K keeps calib.apply_k below; the graph multiplies base later.
    cur_f = calib.add_features(cur, hist, season, week, opp=True, qids=q_ids, qb_start=qb_start)
    cur = calib.apply(cur_f, calib.fit_for(season, week))
    cur = stack.apply(cur, cur_f, live_ecr, season, week)
    cur = calib.apply_k(cur, season, week)   # kicker calibration (Dec 8 2026, Week 13 review)
    # map ESPN injury rows to gsis via normalized name restricted to team's current roster
    cur["nk"] = cur.name.map(norm)
    espn_team = ESPN_TEAM
    inj["team"] = inj.team_name.map(espn_team)
    inj = inj.merge(cur[["team", "nk", "gsis_id"]], on=["team", "nk"], how="left")
    nfl_inj = pd.read_parquet(os.path.join(data.RAW, f"injuries_{season}.parquet"))
    nfl_inj = nfl_inj[(nfl_inj.week == week) & nfl_inj.report_status.isin(["Out", "Doubtful"])]
    out_ids = set(inj.loc[inj.status.isin(OUT_STATUSES), "gsis_id"].dropna()) | set(nfl_inj.gsis_id)
    out_ids |= set(cur.loc[cur.status == "RES", "gsis_id"])       # reserve lists (IR/PUP/NFI) on weekly roster
    out_ids |= set(extra_out)
    status = inj.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id").set_index("gsis_id").status
    cur["inj_status"] = cur.gsis_id.map(status)
    cur["is_out"] = cur.gsis_id.isin(out_ids)
    teams_on_bye = set(cur.team) - set(tg[(tg.season == season) & (tg.week == week)].team)
    # OUT players who already lost their trailing role (multi-week absence) get their primary (healthy) role, so
    # teammates whose baselines still contain games WITH them are adjusted (scaled by f).
    prim = model.primary_roles(hist, cur)
    cur["primary_role"] = cur.gsis_id.map(prim)
    fill = cur.is_out & cur.role.isna() & cur.primary_role.isin(model.KEY_ABSENT)
    cur.loc[fill, "role"] = cur.loc[fill, "primary_role"]
    if FALLBACK_ROLES:   # role-less active skill players with real usage -> last slot, so edges reach them
        cur = model.fallback_roles(cur, out_ids)
    sk = cur[(cur.pos.isin(["QB", "RB", "WR", "TE", "K"]) & (cur.base.notna() | cur.role.notna() | cur.is_out))
             | (cur.is_out & cur.role.notna())]
    raw, recs = model.adjust(sk, out_ids, pairs, pri, hist, bg)   # raw with/without-split graph (diagnostic)
    beta = train_betas(season, week)
    ret = model.return_edges(sk, out_ids, prim, hist, bg)
    adj1 = resid.apply(sk, recs, beta, ret=ret)                  # v1: role-pair residual model
    # v2 (production): trait-conditioned + player/pair-specific edges, absences and returns, hierarchical ridge
    beta2 = train_betas_v2(season, week)
    ab = recs.dropna(subset=["log_factor"]).assign(kind="absence") if len(recs) else pd.DataFrame()
    if len(ab): ab["x"] = ab.f_present
    rt = resid2.return_edges(sk, out_ids, prim, hist, bg).assign(kind="return")
    if len(rt): rt["x"] = -(1 - rt.f_present)
    e2 = pd.concat([ab, rt], ignore_index=True).assign(season=season, week=week)
    e2 = resid2.attach_traits(e2)
    adj2, e2 = resid2.apply(sk, e2, beta2, use=V2_USE)
    # Production stays v1: v2 did not beat v1 on the 2025 holdout (README). v2 reported alongside as adj_v2.
    adj = adj1.copy(); adj["adj_v2"] = adj2.adj.values; adj["drivers_v2"] = adj2.drivers.values
    adj["raw_split_adj"] = raw.adj.values
    adj.loc[adj.is_out, ["adj", "adj_v2", "raw_split_adj"]] = 0.0
    # backup QB who started during the starter's absence goes back to the bench when the primary QB1 is active
    bench = backup_qb_bench(adj, prim, out_ids, qb_start)
    adj.loc[bench, ["adj", "adj_v2", "raw_split_adj"]] = 0.0
    adj.loc[bench, "drivers"] = "benched: primary QB1 active"
    if len(recs):
        recs["feat"] = recs.A_role + ">" + recs.B_role
        recs["beta"] = recs.feat.map(beta.beta).fillna(0)
        recs["contrib_log"] = recs.beta * recs.f_present
    # graph export
    if not tag:
        graph.export(cur, pairs, pri, hist, os.path.join(OUT, f"graph_{season}_w{week:02d}"))
        pri.to_csv(os.path.join(OUT, f"role_priors_{season}_w{week:02d}.csv"), index=False)
    # FantasyPros ECR compare
    fps = []
    if fp_glob is None and ecr and not ecr_tried:
        paths = fetch.fetch_fp(week)
        if paths:
            fp_glob = os.path.join(fetch.FP_DIR, f"week{week:02d}_{{p}}.html"); k_path = paths["k"]
    if fp_glob is None or k_path is None:
        print("[week] no expert (ECR) data: outputs contain model projections only")
        # model-only: one row per modelled player, ECR columns left empty
        fp = adj[["name", "nk", "team", "pos"]].rename(columns={"name": "player_name"}).drop_duplicates(["nk", "team", "pos"])
        for c in ["rank_ecr", "pos_rank", "r2p_pts", "rank_std"]:
            fp[c] = np.nan
        fp["player_opponent"] = None; fp["scoring"] = None
    else:
        for p in ["qb", "rb", "wr", "te"]:
            df, sc, lu = parse_fp(fp_glob.format(p=p)); df["pos"] = p.upper(); df["scoring"] = sc; fps.append(df)
        df, sc, lu = parse_fp(k_path); df["pos"] = "K"; df["scoring"] = sc; fps.append(df)
        fp = pd.concat(fps)
    fp = fp[["player_name", "nk", "team", "pos", "rank_ecr", "pos_rank", "r2p_pts", "player_opponent", "scoring", "rank_std"]]
    played_games = tg[(tg.season == season) & (tg.week == week) & tg.played].team
    adj["game_already_played"] = adj.team.isin(set(played_games))
    m = fp.merge(adj[["game_already_played", "gsis_id", "name", "nk", "team", "pos", "role", "base", "base_raw", "D", "dvp_pts", "dvp_epa", "n_games", "adj", "adj_v2", "drivers_v2", "raw_split_adj", "log_adj", "drivers",
                      "inj_status", "is_out"]].rename(columns={"game_already_played": "already_played"}), on=["nk", "team", "pos"], how="left")
    m["ecr_pos_rank"] = m.groupby("pos").rank_ecr.rank(method="first")
    has = m.adj.notna()
    m.loc[has, "graph_pos_rank"] = m[has].groupby("pos").adj.rank(ascending=False, method="first")
    m.loc[has, "base_pos_rank"] = m[has].groupby("pos").base.rank(ascending=False, method="first")
    m.loc[has, "v2_pos_rank"] = m[has].groupby("pos").adj_v2.rank(ascending=False, method="first")
    m["rank_diff"] = m.ecr_pos_rank - m.graph_pos_rank        # + = graph likes him more than ECR
    m["graph_rank_move"] = m.base_pos_rank - m.graph_pos_rank  # how much the injury graph alone moved him
    m["adj_delta_pts"] = m.adj - m.base
    m["in_top"] = (m.ecr_pos_rank <= m.pos.map(TOPN)) | (m.graph_pos_rank <= m.pos.map(TOPN))
    m["flag"] = m.in_top & (m.rank_diff.abs() >= 6)
    m.to_csv(os.path.join(OUT, f"week{week:02d}_{season}{tag}_vs_ecr.csv"), index=False)
    adj.to_csv(os.path.join(OUT, f"week{week:02d}_{season}{tag}_projections.csv"), index=False)
    recs.to_csv(os.path.join(OUT, f"week{week:02d}_{season}{tag}_edges_applied_v1.csv"), index=False)
    e2.to_csv(os.path.join(OUT, f"week{week:02d}_{season}{tag}_edges_applied.csv"), index=False)
    if len(ret):
        ret["feat"] = ret.A_role + ">" + ret.B_role; ret["beta"] = ret.feat.map(beta.beta).fillna(0)
        ret["contrib_log"] = -ret.beta * (1 - ret.f_present)
    ret.to_csv(os.path.join(OUT, f"week{week:02d}_{season}{tag}_return_edges.csv"), index=False)
    outs_df = cur[cur.is_out & cur.role.notna()][["team", "name", "pos", "role", "primary_role", "inj_status", "status"]]
    outs_df.to_csv(os.path.join(OUT, f"week{week:02d}_{season}{tag}_key_outs.csv"), index=False)
    unmatched = m[m.adj.isna() & (m.ecr_pos_rank <= m.pos.map(TOPN))][["player_name", "team", "pos", "rank_ecr"]]
    unmatched.to_csv(os.path.join(OUT, f"week{week:02d}_{season}{tag}_ecr_unmatched.csv"), index=False)
    return m, adj, recs, outs_df, unmatched, epath


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=None, help="default: season from config.yaml")
    ap.add_argument("--week", type=int, default=8)
    ap.add_argument("--espn", default=None, help="saved ESPN injuries JSON; default = fetch live")
    ap.add_argument("--fp", default=None, help="saved FantasyPros pages, e.g. 'mypages/wk{week}_{{p}}.html' ({p}: qb/rb/wr/te); default: fetch at runtime")
    ap.add_argument("--k", default=None, help="saved FantasyPros kicker page")
    ap.add_argument("--no-ecr", action="store_true", help="skip expert ranks entirely")
    ap.add_argument("--out", nargs="*", default=[], help="extra gsis_ids to force OUT (scenario)")
    ap.add_argument("--lamar-out", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    extra = list(a.out) + (["00-0034796"] if a.lamar_out else [])
    tag = a.tag or ("_lamar_out" if a.lamar_out else ("_scenario" if a.out else ""))
    m, adj, recs, outs, un, epath = run(season=a.season, week=a.week, extra_out=extra, tag=tag, espn_path=a.espn,
                                        fp_glob=a.fp.format(week=a.week) if a.fp else None,
                                        k_path=a.k.format(week=a.week) if a.k else None, ecr=not a.no_ecr)
    print("injury file:", epath, "| key outs:", len(outs), "| unmatched ECR top:", len(un))
