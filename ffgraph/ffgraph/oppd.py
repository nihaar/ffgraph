"""Opponent features (Nov 2026): defense-vs-position (DvP) and opponent defensive injuries.

Everything is computed from information available before each game:
  * DvP for defense D at (season s, week w) uses D's games in season s weeks < w (weight 1) plus season s-1 (weight
    WP), as a deviation from the league mean over the same window, shrunk toward 0 (league average) with an
    empirical-Bayes constant k = sigma^2 / tau^2 estimated on 2022-23 only (method of moments on team-season means).
  * Metrics per (defense game, pos):
      oe   log((pts allowed to pos + 2) / (sum of those players' pre-game raw baselines + 2))  (schedule-adjusted)
      pts  half-PPR points allowed to the position / league mean - 1                          (raw)
      epa  EPA per dropback allowed (QB/WR/TE) or EPA per designed run allowed (RB)
  * Regression term: base * dvp (multiplicative: a tough defense costs a stud more points than a scrub).
  * Defensive injuries: key defenders = trailing defensive snap share >= 0.6 over the team's last 6 current-season
    games; absent = 0 defensive snaps that game (known from the inactive list). out_g = sum over absent key
    defenders in group g (CB, S, LB, DL incl. EDGE) of share x f, f = share of the team's last 4 games he played
    (so a long-term absence already in the DvP window counts ~0). Week 1 has no flags (no current-season window).
    League effect: OLS terms base*out_g. Team-specific with/without deviation shrunk with an EB constant from
    2022-23; if between-team variance is not distinguishable from 0, the team term is identically 0.
"""
import os, numpy as np, pandas as pd
from . import data

POS = ["QB", "RB", "WR", "TE"]
GROUPS = {"CB": {"CB", "DB"}, "S": {"FS", "SS", "S", "SAF"}, "LB": {"LB", "ILB", "MLB", "OLB"},
          "DL": {"DE", "DT", "NT", "DL", "EDGE"}}
WP = 0.5          # prior-season weight in the DvP window
EB_YEARS = (2022, 2023)
CACHE = os.path.join(data.PROC, "oppd.parquet")


def teamgames():
    tg = pd.read_parquet(os.path.join(data.PROC, "teamgames.parquet"))
    return tg[["season", "week", "team", "opp", "tgi", "played"]]


def def_games(rows):
    """Per (season, week, D=defense, pos) metrics of games already played."""
    tg = teamgames()
    r = rows.merge(tg[["season", "week", "team", "opp"]], on=["season", "week", "team"])
    r = r[r.base.notna()]
    g = r.groupby(["season", "week", "opp", "pos"]).agg(s_half=("half", "sum"), s_base=("base", "sum")).reset_index()
    g["oe"] = np.log((g.s_half.clip(lower=0) + 2) / (g.s_base.clip(lower=0) + 2))
    d = pd.read_parquet(os.path.join(data.PROC, "ptg.parquet"), columns=["season", "week", "team", "opp", "pos", "half", "active"])
    d = d[d.active & d.pos.isin(POS)]
    pa = d.groupby(["season", "week", "opp", "pos"]).half.sum().rename("pts").reset_index()
    mu = pa[pa.season.isin(EB_YEARS)].groupby("pos").pts.mean()       # fixed 2022-23 scale (no future info)
    pa["pts"] = pa.pts / pa.pos.map(mu) - 1
    ep = []
    for y in data.SEASONS:
        p = pd.read_parquet(os.path.join(data.RAW, f"play_by_play_{y}.parquet"),
                            columns=["season", "week", "defteam", "season_type", "qb_dropback", "qb_scramble", "rush_attempt",
                                     "qb_kneel", "epa"])
        p = p[(p.season_type == "REG") & p.epa.notna()]
        db = p[p.qb_dropback == 1].groupby(["season", "week", "defteam"]).epa.mean().rename("db")
        ru = p[(p.rush_attempt == 1) & (p.qb_scramble != 1) & (p.qb_kneel != 1)].groupby(["season", "week", "defteam"]).epa.mean().rename("ru")
        ep.append(pd.concat([db, ru], axis=1).reset_index())
    ep = pd.concat(ep).rename(columns={"defteam": "opp"})
    ep["opp"] = ep.opp.replace({"LAR": "LA"})
    out = g.merge(pa, on=["season", "week", "opp", "pos"], how="outer").merge(ep, on=["season", "week", "opp"], how="left")
    out["epa"] = np.where(out.pos == "RB", out.ru, out.db)
    return out.rename(columns={"opp": "D"})[["season", "week", "D", "pos", "oe", "pts", "epa", "s_base"]]


def eb_k(g, col, years=EB_YEARS):
    """k = sigma^2/tau^2 from team-season means (method of moments)."""
    x = g[g.season.isin(years)].dropna(subset=[col])
    ts = x.groupby(["season", "D"])[col].agg(["mean", "var", "size"])
    sig2 = ts["var"].mean()
    tau2 = ts["mean"].var() - (ts["var"] / ts["size"]).mean()
    return (sig2 / tau2 if tau2 > 0 else np.inf), float(sig2), float(tau2)


def roll(g, col, k, seasons, wp=WP):
    """Shrunk pre-game estimate for every (season, week 1-18, D)."""
    out = []
    for s in seasons:
        for w in range(1, 19):
            win = g[((g.season == s - 1) | ((g.season == s) & (g.week < w)))].dropna(subset=[col])
            if not len(win):
                continue
            wt = np.where(win.season == s, 1.0, wp)
            m = np.average(win[col], weights=wt)
            t = pd.DataFrame(dict(D=win.D.values, wx=wt * (win[col].values - m), w=wt)).groupby("D").sum()
            est = t.wx / (t.w + k) if np.isfinite(k) else t.wx * 0
            out.append(pd.DataFrame(dict(season=s, week=w, D=t.index, est=est.values)))
    return pd.concat(out, ignore_index=True)


# ---------------- defensive injuries ----------------
def def_snaps():
    pl = pd.read_parquet(os.path.join(data.RAW, "players.parquet"))
    pfr = pl.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    s = pd.concat([pd.read_parquet(os.path.join(data.RAW, f"snap_counts_{y}.parquet")) for y in data.SEASONS])
    s = s[s.game_type == "REG"]
    grp = {p: g for g, ps in GROUPS.items() for p in ps}
    s["grp"] = s.position.map(grp)
    s = s[s.grp.notna()].copy()
    s["gsis_id"] = s.pfr_player_id.map(pfr).fillna(s.pfr_player_id)   # pfr id is a fine key if unmapped
    s["team"] = s.team.replace({"LAR": "LA"})
    return s[["season", "week", "team", "gsis_id", "player", "grp", "defense_snaps", "defense_pct"]]


def key_defenders(sn, tg, season, week, team, n_share=6, n_f=4):
    """Key defenders of `team` before (season, week) from current-season games only."""
    gms = tg[(tg.team == team) & (tg.season == season) & (tg.week < week) & tg.played].sort_values("week")
    if not len(gms):
        return pd.DataFrame(columns=["gsis_id", "player", "grp", "share", "f"])
    w6, w4 = gms.week.tail(n_share).tolist(), gms.week.tail(n_f).tolist()
    x = sn[(sn.team == team) & (sn.season == season) & sn.week.isin(w6) & (sn.defense_snaps > 0)]
    k = x.groupby("gsis_id").agg(player=("player", "first"), grp=("grp", "first"), share=("defense_pct", "mean"),
                                 n4=("week", lambda v: v.isin(w4).sum()))
    k["f"] = k.n4 / len(w4)
    k = k[(k.share >= 0.6) & (k.f > 0)]
    return k.reset_index()[["gsis_id", "player", "grp", "share", "f"]]


def injury_table(seasons):
    """Per (season, week, D): out_CB, out_S, out_LB, out_DL from actual 0-snap absences (backtest)."""
    sn, tg = def_snaps(), teamgames()
    rows = []
    for (s, w, t), _ in tg[tg.season.isin(seasons) & tg.played].groupby(["season", "week", "team"]):
        k = key_defenders(sn, tg, s, w, t)
        played = set(sn[(sn.season == s) & (sn.week == w) & (sn.team == t) & (sn.defense_snaps > 0)].gsis_id)
        a = k[~k.gsis_id.isin(played)]
        d = dict(season=s, week=w, D=t)
        for gname in GROUPS:
            q = a[a.grp == gname]
            d["out_" + gname] = float((q.share * q.f).sum())
        d["outs"] = "; ".join(a.player + " (" + a.grp + ")")
        rows.append(d)
    return pd.DataFrame(rows)


def team_inj_dev(g, inj, seasons, k_inj, wp=WP):
    """Team-specific with/without deviation of oe when group g is out (vs the league with/without gap), shrunk
    with neff/(neff+k_inj). Returns (season, week, D, pos, dev_<g>); all 0 when k_inj is infinite."""
    x = g.merge(inj, on=["season", "week", "D"], how="inner").dropna(subset=["oe"])
    out = []
    for s in seasons:
        for w in range(1, 19):
            win = x[(x.season == s - 1) | ((x.season == s) & (x.week < w))]
            if not len(win):
                continue
            win = win.assign(wt=np.where(win.season == s, 1.0, wp))
            win = win.assign(woe=win.wt * win.oe)
            r = win[["D", "pos"]].drop_duplicates().set_index(["D", "pos"])
            for gname in GROUPS:
                c = "out_" + gname
                o = win[win[c] > 0.3]; n = win[win[c] == 0]
                if not np.isfinite(k_inj) or not len(o):
                    r["dev_" + gname] = 0.0
                    continue
                lo = o.groupby("pos").woe.sum() / o.groupby("pos").wt.sum()
                ln = n.groupby("pos").woe.sum() / n.groupby("pos").wt.sum()
                so = o.groupby(["D", "pos"])[["woe", "wt"]].sum(); sn = n.groupby(["D", "pos"])[["woe", "wt"]].sum()
                j = so.join(sn, lsuffix="_o", rsuffix="_n", how="inner")
                p_ = j.index.get_level_values("pos")
                diff = j.woe_o / j.wt_o - j.woe_n / j.wt_n - (lo.reindex(p_).values - ln.reindex(p_).values)
                neff = 1 / (1 / j.wt_o + 1 / j.wt_n)
                r["dev_" + gname] = (diff * neff / (neff + k_inj)).reindex(r.index).fillna(0)
            out.append(r.reset_index().assign(season=s, week=w))
    return pd.concat(out, ignore_index=True)


def inj_k(g, inj, years=EB_YEARS):
    """Between-team variance of with/without oe differences (team-season level) vs sampling variance."""
    x = g.merge(inj, on=["season", "week", "D"]).dropna(subset=["oe"])
    x = x[x.season.isin(years)]
    rep = {}
    for gname in GROUPS:
        c = "out_" + gname
        for p in POS:
            z = x[x.pos == p]
            d, v = [], []
            for _, t in z.groupby(["season", "D"]):
                o, n = t[t[c] > 0.3].oe, t[t[c] == 0].oe
                if len(o) >= 2 and len(n) >= 2:
                    d.append(o.mean() - n.mean()); v.append(o.var() / len(o) + n.var() / len(n))
            d, v = np.array(d), np.array(v)
            tau2 = d.var(ddof=1) - v.mean() if len(d) > 3 else np.nan
            rep[(gname, p)] = dict(n_team_seasons=len(d), tau2=float(tau2), mean_sampling_var=float(v.mean()) if len(v) else np.nan)
    tau = np.nanmedian([r["tau2"] for r in rep.values()])   # median cell: robust, heavier shrink than mean
    sig2 = x.groupby(["season", "D", "pos"]).oe.var().mean()
    k = sig2 / tau if tau > 0 else np.inf
    return k, rep


def build(rows, force=False):
    """Feature table keyed (season, week, D, pos) for every scheduled game incl. upcoming weeks."""
    if os.path.exists(CACHE) and not force:
        return pd.read_parquet(CACHE)
    seasons = sorted(rows.season.unique())
    g = def_games(rows)
    ks, feats = {}, []
    for p in POS:
        gp = g[g.pos == p]
        for col in ["oe", "pts", "epa"]:
            k, s2, t2 = eb_k(gp, col)
            ks[(p, col)] = dict(k=k, sig2=s2, tau2=t2)
            feats.append(roll(gp, col, k, seasons).assign(pos=p, feat="dvp_" + col))
    f = pd.concat(feats).pivot_table(index=["season", "week", "D", "pos"], columns="feat", values="est").reset_index()
    inj = injury_table(seasons)
    k_inj, rep = inj_k(g, inj)
    dev = team_inj_dev(g, inj, seasons, k_inj)
    f = f.merge(inj, on=["season", "week", "D"], how="left").merge(dev, on=["season", "week", "D", "pos"], how="left")
    for c in [c for c in f if c.startswith("out_") or c.startswith("dev_")]:
        f[c] = f[c].fillna(0)
    f.attrs = {}
    f.to_parquet(CACHE)
    pd.DataFrame([dict(pos=p, metric=c, **v) for (p, c), v in ks.items()]).to_csv(os.path.join(data.ROOT, "out", "oppd_eb_k.csv"), index=False)
    pd.DataFrame([dict(group=a, pos=b, **v) for (a, b), v in rep.items()]).assign(k_inj=k_inj).to_csv(
        os.path.join(data.ROOT, "out", "oppd_inj_tau.csv"), index=False)
    g.to_parquet(os.path.join(data.PROC, "def_games.parquet"))
    return f


def attach(cur, f, season=None, week=None):
    """Adds dvp_*, out_*, dev_* and interaction columns to player rows (needs season, week, team, pos, base)."""
    tg = teamgames()
    cur = cur.drop(columns=[c for c in cur if c.startswith(("dvp_", "out_", "dev_", "x_")) or c in ("D", "outs")], errors="ignore")
    cur = cur.merge(tg[["season", "week", "team", "opp"]].rename(columns={"opp": "D"}), on=["season", "week", "team"], how="left")
    cur = cur.merge(f, on=["season", "week", "D", "pos"], how="left")
    b = cur.base
    for c in ["dvp_oe", "dvp_pts", "dvp_epa"]:
        cur["x_" + c] = b * cur[c].fillna(0)
    tot = 0
    for gname in GROUPS:
        o = cur["out_" + gname].fillna(0)
        cur["x_out_" + gname] = b * o
        tot = tot + o
        cur["x_team_" + gname] = b * o * cur.get("dev_" + gname, 0).fillna(0) if ("dev_" + gname) in cur else 0.0
    cur["x_out_all"] = b * tot
    cur["x_team_all"] = sum(cur["x_team_" + gname] for gname in GROUPS)
    return cur
