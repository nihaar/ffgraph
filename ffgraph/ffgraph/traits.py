"""Player trait profiles (what makes each player 'special') from nflverse pbp + FTN charting + participation + NGS.

Per player-game counting stats -> trailing profiles (last N active games strictly BEFORE a given week; no leakage).
Sources / coverage:
  pbp (2022-2026): dropbacks, scrambles, designed QB runs, rush EPA, aDOT, air yards, targets, sacks, EPA/dropback
  FTN charting (2022-2026): defenders in box on every run (n_defense_box), QB sneaks, play action, RPO
  participation (2022-2025 only; NOT published for 2026): time_to_throw, was_pressure, defenders_in_box
  NGS weekly (2022-2026, qualifiers only): rush yards over expected, expected rush yards/att (blocking/YBC proxy),
                                          receiver cushion/separation, QB time-to-throw
NOT available anywhere in nflverse: slot/wide alignment (slot rate), true yards-before-contact, PFF block grades.
"""
import os
import numpy as np, pandas as pd
from . import data

RAW, PROC = data.RAW, data.PROC
YEARS = [2022, 2023, 2024, 2025, 2026]


def _pbp(y):
    cols = ["game_id", "play_id", "season", "week", "posteam", "defteam", "season_type", "play_type", "pass_attempt",
            "sack", "qb_hit", "qb_dropback", "qb_scramble", "qb_kneel", "rush_attempt", "passer_player_id",
            "rusher_player_id", "receiver_player_id", "air_yards", "epa", "rushing_yards", "yardline_100", "down",
            "wp", "two_point_attempt"]
    p = pd.read_parquet(os.path.join(RAW, f"play_by_play_{y}.parquet"), columns=cols)
    p = p[(p.season_type == "REG") & (p.two_point_attempt != 1)]
    f = pd.read_parquet(os.path.join(RAW, f"ftn_charting_{y}.parquet"),
                        columns=["nflverse_game_id", "nflverse_play_id", "n_defense_box", "is_qb_sneak", "is_rpo",
                                 "is_play_action"])
    f = f.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
    f["play_id"] = f.play_id.astype(float)
    p = p.merge(f.drop_duplicates(["game_id", "play_id"]), on=["game_id", "play_id"], how="left")
    pf = os.path.join(RAW, f"pbp_participation_{y}.parquet")
    if os.path.exists(pf):
        pa = pd.read_parquet(pf, columns=["nflverse_game_id", "play_id", "time_to_throw", "was_pressure"])
        pa = pa.rename(columns={"nflverse_game_id": "game_id"})
        p = p.merge(pa.drop_duplicates(["game_id", "play_id"]), on=["game_id", "play_id"], how="left")
    else:
        p["time_to_throw"] = np.nan; p["was_pressure"] = np.nan
    return p


def player_games(force=False):
    """Per (season, week, team, gsis_id) trait numerators/denominators."""
    cache = os.path.join(PROC, "traits_pg.parquet")
    if os.path.exists(cache) and not force:
        return pd.read_parquet(cache)
    out, team_out, rb_runs = [], [], []
    for y in YEARS:
        p = _pbp(y)
        k = ["season", "week", "posteam"]
        db = p[p.qb_dropback == 1].copy()
        db["passer_player_id"] = db.passer_player_id.fillna(db.rusher_player_id)   # scrambles carry rusher id only
        db["pr"] = db.was_pressure.astype(float)
        db["ps"] = np.where(db.pr == 1, db.sack, np.nan)
        qb = db.groupby(k + ["passer_player_id"]).agg(
            dropbacks=("qb_dropback", "size"), scrambles=("qb_scramble", "sum"), sacks=("sack", "sum"),
            epa_db_sum=("epa", "sum"), ttt_sum=("time_to_throw", "sum"), ttt_n=("time_to_throw", "count"),
            press=("pr", "sum"), press_n=("pr", "count"), press_sacks=("ps", "sum")).reset_index()
        qb = qb.rename(columns={"passer_player_id": "gsis_id"})
        pa = p[(p.pass_attempt == 1) & (p.sack != 1) & p.air_yards.notna()]
        ad = pa.groupby(k + ["passer_player_id"]).agg(att=("air_yards", "size"), ay_sum=("air_yards", "sum"),
                                                      deep=("air_yards", lambda s: (s >= 20).sum())).reset_index()
        ad = ad.rename(columns={"passer_player_id": "gsis_id"})
        ru = p[(p.rush_attempt == 1) & p.rusher_player_id.notna() & (p.qb_kneel != 1)].copy()
        ru["designed"] = (ru.qb_scramble != 1).astype(int)
        ru["sneak"] = ru.is_qb_sneak.fillna(False).astype(int)
        ru["box"] = ru.n_defense_box.where(ru.n_defense_box > 0)
        ru["box8"] = (ru.box >= 8).astype(float).where(ru.box.notna())
        ru["gl"] = (ru.yardline_100 <= 5).astype(int)
        ru["stuff"] = (ru.rushing_yards <= 0).astype(int)
        rr = ru.groupby(k + ["rusher_player_id"]).agg(
            rushes=("rush_attempt", "size"), designed_runs=("designed", "sum"), sneaks=("sneak", "sum"),
            rush_epa_sum=("epa", "sum"), rush_yds=("rushing_yards", "sum"), box_sum=("box", "sum"),
            box_n=("box", "count"), box8=("box8", "sum"), gl_carries=("gl", "sum"), stuffs=("stuff", "sum")
        ).reset_index().rename(columns={"rusher_player_id": "gsis_id"})
        rr["designed_runs_nosneak"] = rr.designed_runs - rr.sneaks
        tg = p[(p.pass_attempt == 1) & p.receiver_player_id.notna() & (p.sack != 1)]
        rc = tg.groupby(k + ["receiver_player_id"]).agg(targets=("epa", "size"), rec_ay=("air_yards", "sum"),
                                                        epa_tgt_sum=("epa", "sum")).reset_index()
        rc = rc.rename(columns={"receiver_player_id": "gsis_id"})
        # team totals for shares
        tt = p.groupby(k).agg(team_db=("qb_dropback", "sum"), team_sacks=("sack", "sum"), team_hits=("qb_hit", "sum"),
                              team_press=("was_pressure", lambda s: s.astype(float).sum()),
                              team_press_n=("was_pressure", "count")).reset_index()
        t2 = tg.groupby(k).agg(team_targets=("epa", "size"), team_ay=("air_yards", lambda s: s.clip(lower=0).sum())).reset_index()
        rbru = ru[ru.designed == 1]
        t3 = rbru.groupby(k).agg(team_designed_runs=("rush_attempt", "size"), team_box_sum=("box", "sum"),
                                 team_box_n=("box", "count"), team_rush_epa_sum=("epa", "sum")).reset_index()
        # defense-allowed rushing (opponent run D), designed runs only
        dd = rbru.groupby(["season", "week", "defteam"]).agg(def_rush_epa_sum=("epa", "sum"), def_rushes=("epa", "size"),
                                                             def_box_sum=("box", "sum"), def_box_n=("box", "count")).reset_index()
        m = qb.merge(ad, on=k + ["gsis_id"], how="outer").merge(rr, on=k + ["gsis_id"], how="outer").merge(
            rc, on=k + ["gsis_id"], how="outer")
        m = m.merge(tt, on=k, how="left").merge(t2, on=k, how="left").merge(t3, on=k, how="left")
        out.append(m); team_out.append(dd)
        rb_runs.append(ru[["game_id", "play_id", "season", "week", "posteam", "defteam", "rusher_player_id", "designed",
                           "box", "epa", "rushing_yards", "down", "wp", "is_rpo", "is_play_action"]])
    m = pd.concat(out).rename(columns={"posteam": "team"})
    num = m.select_dtypes("number").columns
    m[num] = m[num].fillna(0)
    m.to_parquet(cache)
    pd.concat(team_out).rename(columns={"defteam": "team"}).to_parquet(os.path.join(PROC, "def_rush.parquet"))
    pd.concat(rb_runs).to_parquet(os.path.join(PROC, "runs.parquet"))
    return m


def ngs_weekly():
    r = pd.read_parquet(os.path.join(RAW, "ngs_rushing.parquet"))
    r = r[(r.season_type == "REG") & (r.week > 0)][["season", "week", "player_gsis_id", "rush_attempts", "expected_rush_yards",
                                                    "rush_yards_over_expected", "percent_attempts_gte_eight_defenders"]]
    w = pd.read_parquet(os.path.join(RAW, "ngs_receiving.parquet"))
    w = w[(w.season_type == "REG") & (w.week > 0)][["season", "week", "player_gsis_id", "targets", "avg_cushion", "avg_separation"]]
    q = pd.read_parquet(os.path.join(RAW, "ngs_passing.parquet"))
    q = q[(q.season_type == "REG") & (q.week > 0)][["season", "week", "player_gsis_id", "attempts", "avg_time_to_throw"]]
    return r.rename(columns={"player_gsis_id": "gsis_id"}), w.rename(columns={"player_gsis_id": "gsis_id"}), \
        q.rename(columns={"player_gsis_id": "gsis_id"})


SUMS = ["dropbacks", "scrambles", "designed_runs_nosneak", "rushes", "rush_epa_sum", "rush_yds", "box_sum", "box_n", "box8",
        "sacks", "epa_db_sum", "att", "ay_sum", "deep", "ttt_sum", "ttt_n", "press", "press_n", "press_sacks", "targets",
        "rec_ay", "epa_tgt_sum", "team_targets", "team_ay", "team_designed_runs", "gl_carries", "stuffs"]


def profiles(pg=None, n=17):
    """Trailing (last n games the player recorded any involvement, strictly before each game) trait profile,
    keyed so that profile at (season, week) uses games < (season, week). Returns rows for every player-game + 'next'."""
    pg = player_games() if pg is None else pg
    pg = pg.sort_values(["gsis_id", "season", "week"]).copy()
    g = pg.groupby("gsis_id")[SUMS]
    roll = g.rolling(n, min_periods=1).sum().reset_index(level=0, drop=True)
    roll = roll.groupby(pg.gsis_id).shift(1)         # strictly prior games
    pr = pd.concat([pg[["gsis_id", "season", "week", "team"]], roll], axis=1)
    pr["n_prof_games"] = pg.groupby("gsis_id").cumcount()
    return derive(pr)


def derive(s):
    s = s.copy()
    eps = 1e-9
    s["qb_rush_rate"] = (s.scrambles + s.designed_runs_nosneak) / (s.dropbacks + s.designed_runs_nosneak + eps)
    s["qb_designed_rate"] = s.designed_runs_nosneak / (s.dropbacks + s.designed_runs_nosneak + eps)
    s["qb_scramble_rate"] = s.scrambles / (s.dropbacks + eps)
    s["qb_epa_db"] = s.epa_db_sum / (s.dropbacks + eps)
    s["qb_adot"] = s.ay_sum / (s.att + eps)
    s["qb_sack_rate"] = s.sacks / (s.dropbacks + eps)
    s["qb_p2s"] = s.press_sacks / (s.press + eps)             # pressure-to-sack (lower = better sack avoidance)
    s["qb_ttt"] = s.ttt_sum / (s.ttt_n + eps)
    s["rush_epa"] = s.rush_epa_sum / (s.rushes + eps)
    s["ypc"] = s.rush_yds / (s.rushes + eps)
    s["box_avg"] = s.box_sum / (s.box_n + eps)
    s["box8_rate"] = s.box8 / (s.box_n + eps)
    s["rush_share"] = s.rushes / (s.team_designed_runs + eps)
    s["tgt_share"] = s.targets / (s.team_targets + eps)
    s["ay_share"] = s.rec_ay / (s.team_ay + eps)
    s["adot_rec"] = s.rec_ay / (s.targets + eps)
    s["stuff_rate"] = s.stuffs / (s.rushes + eps)
    for c, d in [("qb_ttt", "ttt_n"), ("qb_p2s", "press"), ("box_avg", "box_n")]:
        s.loc[s[d] < 1, c] = np.nan
    return s


# which trait conditions which edge (A role -> B roles); value = trait column on A's trailing profile
EDGE_TRAITS = {
    ("QB1", "RB"): ["qb_rush_rate", "qb_epa_db"],   # mobile QB (box/option channel) and QB quality (scoring/script)
    ("QB1", "WR"): "qb_epa_db",        # QB quality drop -> pass catchers
    ("QB1", "TE"): "qb_epa_db",
    ("QB1", "K"): "qb_epa_db",
    ("RB1", "RB"): "rush_share",       # bigger workhorse -> bigger vacuum for RB2
    ("WR1", "WR"): "tgt_share",        # target-share vacuum
    ("WR1", "TE"): "tgt_share",
    ("WR2", "WR"): "tgt_share",
    ("TE1", "WR"): "tgt_share",
}
MIN_DEN = {"qb_rush_rate": ("dropbacks", 100), "qb_epa_db": ("dropbacks", 100), "rush_share": ("rushes", 40),
           "tgt_share": ("targets", 25)}

if __name__ == "__main__":
    pg = player_games(force=True)
    print(pg.shape, pg.season.value_counts().sort_index().to_dict())
