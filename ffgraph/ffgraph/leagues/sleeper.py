"""Sleeper adapter. Sleeper's API is public and read-only: https://docs.sleeper.com/ (no auth, please stay well under
1000 calls/min). The full player database is ~5 MB; it is cached in data/raw/sleeper_players.json for a day."""
import json, os, time
import requests
from .. import data
from .base import LeagueAdapter

API = "https://api.sleeper.app/v1"
POS = {"QB", "RB", "WR", "TE", "K", "DEF"}
TEAM_FIX = {"WAS": "WAS", "JAC": "JAX", "LAR": "LA"}   # Sleeper -> nflverse abbreviations


def _get(path):
    r = requests.get(API + path, timeout=60)
    r.raise_for_status()
    return r.json()


def players_db(max_age=86400):
    os.makedirs(data.RAW, exist_ok=True)
    p = os.path.join(data.RAW, "sleeper_players.json")
    if os.path.exists(p) and time.time() - os.path.getmtime(p) < max_age:
        return json.load(open(p))
    db = _get("/players/nfl")
    json.dump(db, open(p, "w"))
    return db


def pick_roster(rosters, users, team_id):
    """team_id may be a roster_id, a user_id, or a username/display_name."""
    team_id = str(team_id)
    for r in rosters:
        if str(r.get("roster_id")) == team_id or str(r.get("owner_id")) == team_id:
            return r, {u["user_id"]: u for u in users}.get(r.get("owner_id"))
    for u in users:
        if team_id.lower() in (str(u.get("username", "")).lower(), str(u.get("display_name", "")).lower()):
            for r in rosters:
                if r.get("owner_id") == u["user_id"]:
                    return r, u
    raise ValueError(f"team_id {team_id!r} not found in this Sleeper league (use roster_id, user_id or username)")


def build_roster(roster, user, db):
    players = []
    for pid in (roster.get("players") or []):
        pl = db.get(pid) or {}
        pos = pl.get("position")
        if pos not in POS:
            continue
        name = pl.get("full_name") or f"{pl.get('first_name', '')} {pl.get('last_name', '')}".strip() or pid
        team = pl.get("team") or "FA"
        players.append([name, TEAM_FIX.get(team, team), "DST" if pos == "DEF" else pos])
    label = ((user or {}).get("metadata") or {}).get("team_name") or (user or {}).get("display_name") or "Sleeper team"
    return {"team": label, "players": sorted(players, key=lambda x: (x[2], x[0]))}


class SleeperAdapter(LeagueAdapter):
    def get_roster(self, cfg):
        lg = cfg["league"]
        if not lg.get("league_id"):
            raise ValueError("set league.league_id in config.yaml (the number in your Sleeper league URL)")
        rosters = _get(f"/league/{lg['league_id']}/rosters")
        users = _get(f"/league/{lg['league_id']}/users")
        roster, user = pick_roster(rosters, users, lg.get("team_id"))
        out = build_roster(roster, user, players_db())
        if lg.get("name") and lg["name"] != "My Team":
            out["team"] = lg["name"]
        return out
