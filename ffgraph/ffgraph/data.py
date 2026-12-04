"""Download + assemble nflverse data into a player-team-game table."""
import os, glob, json, subprocess
import numpy as np, pandas as pd
from . import config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "proc")
REL = "https://github.com/nflverse/nflverse-data/releases/download"
SEASONS = [2022, 2023, 2024, 2025, 2026]
OL_POS = {"T", "G", "C", "OT", "OG", "OL", "OC"}
SKILL = {"QB", "RB", "WR", "TE", "K"}


def download(seasons=SEASONS, refresh_current=True):
    os.makedirs(RAW, exist_ok=True)
    files = []
    for y in seasons:
        files += [f"stats_player/stats_player_week_{y}", f"snap_counts/snap_counts_{y}",
                  f"injuries/injuries_{y}", f"pbp/play_by_play_{y}",
                  f"weekly_rosters/roster_weekly_{y}", f"depth_charts/depth_charts_{y}",
                  f"ftn_charting/ftn_charting_{y}"]                   # used by traits.py
        if y < 2026:                                                  # participation is not published for 2026
            files.append(f"pbp_participation/pbp_participation_{y}")
    files += ["players/players", "schedules/games", "nextgen_stats/ngs_passing", "nextgen_stats/ngs_receiving",
              "nextgen_stats/ngs_rushing"]
    for f in files:
        out = os.path.join(RAW, os.path.basename(f).replace("games", "schedules") + ".parquet")
        cur = str(max(seasons)) in f or "players" in f or "games" in f or "ngs_" in f
        if os.path.exists(out) and not (refresh_current and cur):
            continue
        subprocess.run(["curl", "-sfL", "-o", out, f"{REL}/{f}.parquet"], check=True)
    # FantasyPros archived ECR (DynastyProcess) -- used only for 2025 backtest comparison
    out = os.path.join(RAW, "db_fpecr.parquet")
    if not os.path.exists(out):
        subprocess.run(["curl", "-sfL", "-o", out,
                        "https://github.com/dynastyprocess/data/raw/master/files/db_fpecr.parquet"], check=False)


def league_points(st):
    """League-scored fantasy points per player-game (non-kickers), from the scoring block in config.yaml.

    Starts from nflverse's ``fantasy_points`` (standard scoring) and adds the difference for every stat whose league
    value differs from nflverse's, so the default half-PPR config reproduces the original ``fantasy_points + 0.5*rec``.
    The column is still called ``half`` throughout the codebase for historical reasons; it holds *your* league's points.
    """
    w = config.scoring_weights()
    f = lambda c: st[c].fillna(0) if c in st else 0
    D = config.NFLVERSE_DEFAULTS
    pts = st.fantasy_points.fillna(0) + w["reception"] * f("receptions")
    pts = pts + (w["pass_yd"] - D["pass_yd"]) * f("passing_yards") + (w["pass_td"] - D["pass_td"]) * f("passing_tds")
    pts = pts + (w["pass_int"] - D["pass_int"]) * f("passing_interceptions")
    pts = pts + (w["rush_yd"] - D["rush_yd"]) * f("rushing_yards") + (w["rush_td"] - D["rush_td"]) * f("rushing_tds")
    pts = pts + (w["rec_yd"] - D["rec_yd"]) * f("receiving_yards") + (w["rec_td"] - D["rec_td"]) * f("receiving_tds")
    lost = f("sack_fumbles_lost") + f("rushing_fumbles_lost") + f("receiving_fumbles_lost")
    pts = pts + (w["fumble_lost"] - D["fumble_lost"]) * lost
    if w["te_reception_bonus"]:
        pts = pts + w["te_reception_bonus"] * f("receptions") * (st.position == "TE")
    return pts


def _check_scoring_cache():
    """Processed tables (and backtests derived from them) bake in the scoring; reset them if the config changed."""
    sig_path = os.path.join(PROC, "scoring.json")
    sig = config.scoring_signature()
    os.makedirs(PROC, exist_ok=True)
    if os.path.exists(sig_path):
        old = json.load(open(sig_path))
    else:   # legacy cache from before configurable scoring: it was half-PPR
        old = config.scoring_signature({"scoring": {"preset": "half", "overrides": {}}}) if glob.glob(
            os.path.join(PROC, "*.parquet")) else sig
    if old != sig:
        print("scoring config changed; clearing processed caches and backtest outputs")
        for f in glob.glob(os.path.join(PROC, "*.parquet")):
            os.remove(f)
        for f in glob.glob(os.path.join(ROOT, "out", "backtest_*")) + glob.glob(os.path.join(ROOT, "out", "edge_betas_*")):
            os.remove(f)
    json.dump(sig, open(sig_path, "w"))


def _rd(name):
    return pd.read_parquet(os.path.join(RAW, name + ".parquet"))


def kicker_points(s):
    """ESPN-style standard kicker scoring."""
    f = lambda c: s[c].fillna(0) if c in s else 0
    made_short = f("fg_made_0_19") + f("fg_made_20_29") + f("fg_made_30_39")
    pts = (3 * made_short + 4 * f("fg_made_40_49") + 5 * (f("fg_made_50_59") + f("fg_made_60_"))
           + f("pat_made") - f("fg_missed") - f("pat_missed"))
    return pts


def load_schedule():
    sc = _rd("schedules")
    sc = sc[(sc.season.isin(SEASONS)) & (sc.game_type == "REG")].copy()
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        t = sc[["game_id", "season", "week", "gameday", f"{side}_team", f"{opp}_team", "result",
                "spread_line", "total_line"]].copy()
        t.columns = ["game_id", "season", "week", "gameday", "team", "opp", "result", "spread_line", "total_line"]
        t["home"] = side == "home"
        rows.append(t)
    tg = pd.concat(rows, ignore_index=True)
    tg["played"] = tg.result.notna()
    tg = tg.sort_values(["team", "season", "week"]).reset_index(drop=True)
    tg["tgi"] = tg.groupby("team").cumcount()  # team game index (chronological, across seasons)
    return tg


def build(force=False):
    """Returns player-team-game table (one row per rostered player per team game)."""
    _check_scoring_cache()
    cache = os.path.join(PROC, "ptg.parquet")
    if os.path.exists(cache) and not force:
        return pd.read_parquet(cache), pd.read_parquet(os.path.join(PROC, "teamgames.parquet"))
    tg = load_schedule()
    players = _rd("players")
    pfr2gsis = players.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id

    st, sn, ro = [], [], []
    for y in SEASONS:
        s = _rd(f"stats_player_week_{y}"); s = s[s.season_type == "REG"]
        st.append(s)
        x = _rd(f"snap_counts_{y}"); x = x[x.game_type == "REG"]
        sn.append(x)
        r = _rd(f"roster_weekly_{y}"); r = r[r.game_type == "REG"]
        ro.append(r)
    st = pd.concat(st); sn = pd.concat(sn); ro = pd.concat(ro)
    rmap = ro.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    sn["gsis_id"] = sn.pfr_player_id.map(pfr2gsis).fillna(sn.pfr_player_id.map(rmap))
    sn = sn.dropna(subset=["gsis_id"])
    sn = sn.groupby(["season", "week", "team", "gsis_id"], as_index=False).agg(
        off_snaps=("offense_snaps", "sum"), off_pct=("offense_pct", "max"), st_snaps=("st_snaps", "sum"),
        snap_pos=("position", "first"))

    st = st.rename(columns={"player_id": "gsis_id"})
    st["half"] = league_points(st)
    kp = kicker_points(st)
    st.loc[st.position == "K", "half"] = kp[st.position == "K"]
    st["k_att"] = st.fg_att.fillna(0) + st.pat_att.fillna(0)
    keep = ["season", "week", "team", "gsis_id", "half", "attempts", "carries", "targets", "receptions",
            "passing_epa", "rushing_epa", "receiving_epa", "receiving_air_yards", "sacks_suffered", "k_att",
            "fg_att", "pat_att"]
    st = st[keep]

    ro = ro[["season", "week", "team", "gsis_id", "full_name", "position", "status"]].dropna(subset=["gsis_id"])
    ro = ro.drop_duplicates(["season", "week", "team", "gsis_id"])
    # union of roster rows + anyone who appeared in stats / snaps
    keys = pd.concat([ro[["season", "week", "team", "gsis_id"]], st[["season", "week", "team", "gsis_id"]],
                      sn[["season", "week", "team", "gsis_id"]]]).drop_duplicates()
    d = keys.merge(tg[["season", "week", "team", "game_id", "tgi", "played", "opp", "home"]], on=["season", "week", "team"])
    d = d.merge(ro, on=["season", "week", "team", "gsis_id"], how="left")
    d = d.merge(st, on=["season", "week", "team", "gsis_id"], how="left")
    d = d.merge(sn, on=["season", "week", "team", "gsis_id"], how="left")
    pinfo = players.set_index("gsis_id")
    d["name"] = d.full_name.fillna(d.gsis_id.map(pinfo.display_name))
    pos = d.position.fillna(d.gsis_id.map(pinfo.position)).fillna(d.snap_pos)
    pos = pos.replace({"OT": "T", "OG": "G", "OC": "C", "HB": "RB", "FB": "RB", "PK": "K"})
    d["pos"] = np.where(pos.isin(list(OL_POS)), "OL", pos)
    for c in ["half", "attempts", "carries", "targets", "receptions", "k_att", "off_snaps", "st_snaps"]:
        d[c] = d[c].fillna(0)
    appeared = (d.off_snaps > 0) | (d.attempts + d.carries + d.targets > 0)
    d["active"] = np.where(d.pos == "K", (d.k_att > 0) | (d.st_snaps > 0), appeared)
    d.loc[~d.played, "active"] = False
    # usage metric used for role ranking
    d["usage"] = np.select([d.pos == "QB", d.pos == "RB", d.pos.isin(["WR", "TE"]), d.pos == "OL", d.pos == "K"],
                           [d.attempts + d.carries, d.carries + d.targets, d.targets, d.off_snaps, d.k_att], 0)
    d.to_parquet(cache); tg.to_parquet(os.path.join(PROC, "teamgames.parquet"))
    return d, tg


def pbp_mech():
    """Per player-game mechanism metrics from play-by-play."""
    cache = os.path.join(PROC, "mech.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    cols = ["game_id", "season", "week", "posteam", "season_type", "play_type", "pass_attempt", "sack", "qb_hit",
            "passer_player_id", "receiver_player_id", "rusher_player_id", "air_yards", "epa", "yardline_100",
            "qb_dropback", "rush_attempt"]
    out = []
    for y in SEASONS:
        p = pd.read_parquet(os.path.join(RAW, f"play_by_play_{y}.parquet"), columns=cols)
        p = p[p.season_type == "REG"]
        db = p[p.qb_dropback == 1]
        q = db.groupby(["season", "week", "posteam", "passer_player_id"]).agg(
            dropbacks=("qb_dropback", "size"), sacks=("sack", "sum"), qb_hits=("qb_hit", "sum"), epa_db=("epa", "mean")
        ).reset_index().rename(columns={"passer_player_id": "gsis_id"})
        tgt = p[(p.pass_attempt == 1) & p.receiver_player_id.notna() & (p.sack != 1)]
        team_t = tgt.groupby(["season", "week", "posteam"]).size().rename("team_targets")
        r = tgt.groupby(["season", "week", "posteam", "receiver_player_id"]).agg(
            tg=("epa", "size"), adot=("air_yards", "mean"), epa_tgt=("epa", "mean")).reset_index()
        r = r.merge(team_t.reset_index(), on=["season", "week", "posteam"])
        r["tgt_share"] = r.tg / r.team_targets
        r = r.rename(columns={"receiver_player_id": "gsis_id"}).drop(columns=["tg", "team_targets"])
        ru = p[(p.rush_attempt == 1) & p.rusher_player_id.notna()]
        ru = ru.assign(gl=(ru.yardline_100 <= 5).astype(int)).groupby(
            ["season", "week", "posteam", "rusher_player_id"]).agg(rush_epa=("epa", "mean"), gl_carries=("gl", "sum")
        ).reset_index().rename(columns={"rusher_player_id": "gsis_id"})
        m = q.merge(r, on=["season", "week", "posteam", "gsis_id"], how="outer").merge(
            ru, on=["season", "week", "posteam", "gsis_id"], how="outer")
        out.append(m)
    m = pd.concat(out).rename(columns={"posteam": "team"})
    m["sack_rate"] = m.sacks / m.dropbacks
    m["hit_rate"] = m.qb_hits / m.dropbacks
    m.to_parquet(cache)
    return m
