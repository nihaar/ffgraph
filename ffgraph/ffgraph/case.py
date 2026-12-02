"""Case study: RB production with vs without a (mobile) QB1, per game, with box counts + opponent run D.
Also a league-wide scan of every team-season where the primary QB missed games, and a trait meta-regression."""
import os, json
import numpy as np, pandas as pd
from . import data, traits

OUT = os.path.join(data.ROOT, "out")
C = 2.0


def game_table():
    d = pd.read_parquet(os.path.join(data.PROC, "ptg.parquet"))
    pg = traits.player_games()
    runs = pd.read_parquet(os.path.join(data.PROC, "runs.parquet"))
    dr = pd.read_parquet(os.path.join(data.PROC, "def_rush.parquet"))
    # opponent run defense: season rush EPA/carry allowed on designed runs, leave-this-game-out
    s = dr.groupby(["season", "team"])[["def_rush_epa_sum", "def_rushes", "def_box_sum", "def_box_n"]].sum()
    dr = dr.join(s, on=["season", "team"], rsuffix="_tot")
    dr["opp_rush_epa_allowed_loo"] = (dr.def_rush_epa_sum_tot - dr.def_rush_epa_sum) / (dr.def_rushes_tot - dr.def_rushes)
    dr["opp_box_loo"] = (dr.def_box_sum_tot - dr.def_box_sum) / (dr.def_box_n_tot - dr.def_box_n)
    lg = dr.groupby("season").apply(lambda g: g.def_rush_epa_sum.sum() / g.def_rushes.sum(), include_groups=False)
    dr["opp_rush_epa_allowed_rel"] = dr.opp_rush_epa_allowed_loo - dr.season.map(lg)
    tg = pd.read_parquet(os.path.join(data.PROC, "teamgames.parquet"))
    tg = tg.merge(dr[["season", "week", "team", "opp_rush_epa_allowed_rel", "opp_box_loo"]].rename(columns={"team": "opp"}),
                  on=["season", "week", "opp"], how="left")
    return d, pg, runs, tg


def qb_starter(pg):
    pos = pd.read_parquet(os.path.join(data.RAW, "players.parquet")).set_index("gsis_id").position
    q = pg[(pg.dropbacks > 0) & (pg.gsis_id.map(pos) == "QB")].copy()
    q["inv"] = q.dropbacks + q.designed_runs_nosneak
    q = q.sort_values("inv", ascending=False)
    st = q.drop_duplicates(["season", "week", "team"])[["season", "week", "team", "gsis_id"]].rename(columns={"gsis_id": "qb_starter"})
    tot = q.groupby(["season", "week", "team"]).inv.sum().rename("team_qb_inv")
    return st, q, tot


def rb_game_rows(d, pg, runs, tg, rb, team, seasons):
    """Per game rows for RB `rb` on `team` (designed carries only)."""
    r = runs[(runs.rusher_player_id == rb) & (runs.posteam == team) & (runs.designed == 1) & runs.season.isin(seasons)]
    g = r.groupby(["season", "week"]).agg(carries=("epa", "size"), ypc=("rushing_yards", "mean"), rush_epa=("epa", "mean"),
                                          box=("box", "mean"), box8=("box", lambda s: (s >= 8).mean()),
                                          light=("box", lambda s: (s <= 6).mean())).reset_index()
    pts = d[(d.gsis_id == rb) & (d.team == team) & d.season.isin(seasons) & d.active][["season", "week", "half", "targets", "off_pct"]]
    g = pts.merge(g, on=["season", "week"], how="left")
    ngs = traits.ngs_weekly()[0]
    ngs = ngs[ngs.gsis_id == rb][["season", "week", "rush_yards_over_expected", "expected_rush_yards", "rush_attempts"]]
    ngs["ryoe_att"] = ngs.rush_yards_over_expected / ngs.rush_attempts
    ngs["xry_att"] = ngs.expected_rush_yards / ngs.rush_attempts
    g = g.merge(ngs[["season", "week", "ryoe_att", "xry_att"]], on=["season", "week"], how="left")
    g = g.merge(tg[tg.team == team][["season", "week", "opp", "spread_line", "opp_rush_epa_allowed_rel"]], on=["season", "week"], how="left")
    return g


def henry_lamar():
    d, pg, runs, tg = game_table()
    st, q, tot = qb_starter(pg)
    pl = pd.read_parquet(os.path.join(data.RAW, "players.parquet")).set_index("gsis_id").display_name
    LAMAR, HENRY = "00-0034796", "00-0032764"
    g = rb_game_rows(d, pg, runs, tg, HENRY, "BAL", [2024, 2025, 2026])
    g = g.merge(st[st.team == "BAL"], on=["season", "week"], how="left")
    g["qb"] = g.qb_starter.map(pl)
    lj = q[(q.gsis_id == LAMAR)][["season", "week", "inv"]].rename(columns={"inv": "lamar_inv"})
    g = g.merge(lj, on=["season", "week"], how="left").merge(tot.reset_index().query("team=='BAL'")[["season", "week", "team_qb_inv"]],
                                                              on=["season", "week"], how="left")
    g["lamar_share"] = (g.lamar_inv / g.team_qb_inv).fillna(0)
    inj = pd.concat([pd.read_parquet(os.path.join(data.RAW, f"injuries_{y}.parquet")) for y in (2024, 2025, 2026)])
    inj = inj[inj.gsis_id == LAMAR][["season", "week", "report_status", "practice_status"]]
    g = g.merge(inj, on=["season", "week"], how="left")
    g["lamar_state"] = np.select([g.lamar_share < 0.05, g.lamar_share < 0.9,
                                  g.practice_status.str.contains("Limited|Did Not", na=False) | g.report_status.notna()],
                                 ["out", "partial", "played_limited_week"], "played")
    g = g.sort_values(["season", "week"])
    return g


def summarize(g, by):
    f = lambda x: pd.Series(dict(games=len(x), carries=x.carries.sum(), half_pts=x.half.mean(),
                                 ypc=np.average(x.ypc.fillna(0), weights=x.carries.fillna(0)) if x.carries.sum() else np.nan,
                                 rush_epa=np.average(x.rush_epa.fillna(0), weights=x.carries.fillna(0)) if x.carries.sum() else np.nan,
                                 box=x.box.mean(), box8_rate=x.box8.mean(), ryoe_att=x.ryoe_att.mean(), xry_att=x.xry_att.mean(),
                                 targets=x.targets.mean(), opp_rushD_rel=x.opp_rush_epa_allowed_rel.mean(), spread=x.spread_line.mean()))
    return g.groupby(by).apply(f, include_groups=False)


def league_scan():
    """Every team-season (2022-26): primary QB (most dropbacks+runs) and primary RB (most designed carries);
    RB per-game production in games the primary QB started vs games he did not play at all."""
    d, pg, runs, tg = game_table()
    st, q, tot = qb_starter(pg)
    pl = pd.read_parquet(os.path.join(data.RAW, "players.parquet")).set_index("gsis_id").display_name
    rows = []
    qs = q.groupby(["season", "team", "gsis_id"]).inv.sum().reset_index().sort_values("inv", ascending=False)
    pq = qs.drop_duplicates(["season", "team"])
    prof = pg.groupby(["season", "gsis_id"])[traits.SUMS].sum().reset_index()
    prof = traits.derive(prof).set_index(["season", "gsis_id"])
    rr = runs[runs.designed == 1].groupby(["season", "posteam", "rusher_player_id"]).size().reset_index(name="n")
    rr = rr.sort_values("n", ascending=False).drop_duplicates(["season", "posteam"])
    played = tg[tg.played][["season", "week", "team"]]
    for _, x in pq.iterrows():
        rb = rr[(rr.season == x.season) & (rr.posteam == x.team)]
        if not len(rb): continue
        rb = rb.rusher_player_id.iat[0]
        g = rb_game_rows(d, pg, runs, tg, rb, x.team, [x.season])
        qi = q[(q.gsis_id == x.gsis_id) & (q.team == x.team) & (q.season == x.season)][["week", "inv"]]
        g = g.merge(qi, on="week", how="left").merge(st[(st.team == x.team) & (st.season == x.season)][["week", "qb_starter"]], on="week", how="left")
        g["state"] = np.where(g.inv.fillna(0) == 0, "without", np.where(g.qb_starter == x.gsis_id, "with", "partial"))
        g = g[(g.state != "partial") & ~((g.state == "without") & (g.week >= 18))]   # wk18 absences = resting starters
        if (g.state == "without").sum() < 1 or (g.state == "with").sum() < 3: continue
        # QB trait from his own games that season (with games only)
        tr = prof.loc[(x.season, x.gsis_id)]
        for stt, h in g.groupby("state"):
            rows.append(dict(season=x.season, team=x.team, qb=pl.get(x.gsis_id), rb=pl.get(rb), qb_id=x.gsis_id, rb_id=rb,
                             state=stt, games=len(h), half=h.half.mean(), lhalf=np.log(h.half.clip(lower=0) + C).mean(),
                             carries=h.carries.sum(),
                             ypc=(h.ypc * h.carries).sum() / max(h.carries.sum(), 1), rush_epa=(h.rush_epa * h.carries).sum() / max(h.carries.sum(), 1),
                             box=h.box.mean(), box8=h.box8.mean(), opp_d=h.opp_rush_epa_allowed_rel.mean(),
                             qb_rush_rate=tr.qb_rush_rate, qb_epa_db=tr.qb_epa_db))
    s = pd.DataFrame(rows)
    w = s.pivot_table(index=["season", "team", "qb", "rb", "qb_rush_rate", "qb_epa_db"], columns="state",
                      values=["games", "half", "lhalf", "carries", "ypc", "rush_epa", "box", "box8", "opp_d"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w["d_log_pts"] = w.lhalf_without - w.lhalf_with
    w["d_ypc"] = w.ypc_without - w.ypc_with
    w["d_rush_epa"] = w.rush_epa_without - w.rush_epa_with
    w["d_box"] = w.box_without - w.box_with
    w["d_box8"] = w.box8_without - w.box8_with
    w["d_opp"] = w.opp_d_without - w.opp_d_with
    return w


def meta(w, y, x="qb_rush_rate"):
    """Weighted LS of y (without - with) on QB trait; weights = harmonic mean of game counts."""
    w = w.dropna(subset=[y, x])
    wt = 1 / (1 / w.games_without + 1 / w.games_with)
    X = np.c_[np.ones(len(w)), (w[x] - w[x].mean()) / w[x].std()]
    W = np.diag(wt)
    b = np.linalg.solve(X.T @ W @ X, X.T @ W @ w[y].values)
    res = w[y].values - X @ b
    s2 = (wt * res ** 2).sum() / (len(w) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ W @ X)))
    return dict(y=y, x=x, n_pairs=len(w), intercept=b[0], intercept_se=se[0], slope_per_sd=b[1], slope_se=se[1],
                trait_mean=float(w[x].mean()), trait_sd=float(w[x].std()))


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    g = henry_lamar()
    g.to_csv(os.path.join(OUT, "case_henry_lamar_games.csv"), index=False)
    cols = ["season", "week", "opp", "qb", "lamar_state", "lamar_share", "carries", "ypc", "rush_epa", "box", "box8", "ryoe_att",
            "xry_att", "half", "targets", "opp_rush_epa_allowed_rel", "spread_line"]
    print(g[cols].round(2).to_string())
    print(summarize(g, "lamar_state").round(3).to_string())
    print(summarize(g.assign(yr=g.season), ["yr", "lamar_state"]).round(3).to_string())
    w = league_scan()
    w.to_csv(os.path.join(OUT, "case_league_qb_absence_rb.csv"), index=False)
    print(len(w))
    res = [meta(w, y) for y in ["d_log_pts", "d_ypc", "d_rush_epa", "d_box", "d_box8", "d_opp"]]
    res += [meta(w, y, "qb_epa_db") for y in ["d_log_pts", "d_ypc", "d_rush_epa", "d_box", "d_box8", "d_opp"]]
    print(pd.DataFrame(res).round(3).to_string())
    json.dump(res, open(os.path.join(OUT, "case_league_meta.json"), "w"), indent=1, default=float)
    mob = w[w.qb_rush_rate >= 0.12].sort_values("qb_rush_rate", ascending=False)
    print(mob[["season", "team", "qb", "rb", "qb_rush_rate", "games_with", "games_without", "half_with", "half_without", "ypc_with",
               "ypc_without", "rush_epa_with", "rush_epa_without", "box_with", "box_without", "box8_with", "box8_without",
               "opp_d_with", "opp_d_without"]].round(2).to_string())
