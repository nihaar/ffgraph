"""ESPN adapter (unofficial API, as used by the espn.com site).

Private leagues need two cookies from your logged-in browser, passed via environment variables (never via files in
the repo): ESPN_S2 and ESPN_SWID. See .env.example for how to find them. Public leagues work without them.

NOTE: this adapter was written against ESPN's documented-by-community response shape and is unit-tested against a
fixture, but has not been run against a live league by the author. Reports of breakage are welcome.
"""
import os
import requests
from .base import LeagueAdapter

URL = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}/segments/0/leagues/{league_id}"
POS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}
PRO_TEAM = {1: "ATL", 2: "BUF", 3: "CHI", 4: "CIN", 5: "CLE", 6: "DAL", 7: "DEN", 8: "DET", 9: "GB", 10: "TEN", 11: "IND",
            12: "KC", 13: "LV", 14: "LA", 15: "MIA", 16: "MIN", 17: "NE", 18: "NO", 19: "NYG", 20: "NYJ", 21: "PHI",
            22: "ARI", 23: "PIT", 24: "LAC", 25: "SF", 26: "SEA", 27: "TB", 28: "WAS", 29: "CAR", 30: "JAX", 33: "BAL",
            34: "HOU"}


def fetch(league_id, season, cookies=None):
    r = requests.get(URL.format(season=season, league_id=league_id), params=[("view", "mRoster"), ("view", "mTeam")],
                     cookies=cookies or {}, timeout=60)
    if r.status_code in (401, 403):
        raise PermissionError("ESPN returned %d: this looks like a private league. Set ESPN_S2 and ESPN_SWID "
                              "(see .env.example)." % r.status_code)
    r.raise_for_status()
    return r.json()


def build_roster(league_json, team_id):
    for t in league_json["teams"]:
        if str(t["id"]) == str(team_id):
            players = []
            for e in t["roster"]["entries"]:
                p = e["playerPoolEntry"]["player"]
                pos = POS.get(p.get("defaultPositionId"))
                if pos:
                    players.append([p["fullName"], PRO_TEAM.get(p.get("proTeamId"), "FA"), pos])
            name = t.get("name") or ((t.get("location", "") + " " + t.get("nickname", "")).strip()) or f"Team {team_id}"
            return {"team": name, "players": sorted(players, key=lambda x: (x[2], x[0]))}
    raise ValueError(f"teamId {team_id} not found in league (ids: {[t['id'] for t in league_json['teams']]})")


class EspnAdapter(LeagueAdapter):
    def get_roster(self, cfg):
        lg = cfg["league"]
        s2, swid = os.environ.get("ESPN_S2"), os.environ.get("ESPN_SWID")
        cookies = {"espn_s2": s2, "SWID": swid} if s2 and swid else None
        j = fetch(lg["league_id"], lg["season"], cookies)
        return build_roster(j, lg["team_id"])
