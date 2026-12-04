"""League adapters: pull *your roster* from a fantasy platform into ffgraph's roster.json.

    python -m ffgraph.leagues            # uses league.platform from config.yaml, writes the roster file

Adapter interface (see base.py): ``get_roster(cfg) -> {"team": str, "players": [[name, nfl_team, pos], ...]}``.
Implemented: manual (hand-edited roster.json), sleeper (public API, no auth), espn (private leagues via cookies in env vars).
Yahoo: TODO (needs OAuth; contributions welcome, implement ``LeagueAdapter`` in yahoo.py).
"""
import json, os, sys
from .. import config
from .base import LeagueAdapter


def get_adapter(platform):
    platform = (platform or "manual").lower()
    if platform == "manual":
        from .manual import ManualAdapter as A
    elif platform == "sleeper":
        from .sleeper import SleeperAdapter as A
    elif platform == "espn":
        from .espn import EspnAdapter as A
    elif platform == "yahoo":
        raise NotImplementedError("Yahoo is not implemented yet (TODO). Use platform: manual with a hand-written roster.json.")
    else:
        raise ValueError(f"unknown platform {platform!r}; expected manual | sleeper | espn")
    return A()


def sync(cfg=None, write=True):
    cfg = cfg or config.load()
    roster = get_adapter(cfg["league"]["platform"]).get_roster(cfg)
    if write and cfg["league"]["platform"] != "manual":
        path = config.roster_path(cfg)
        with open(path, "w") as f:
            json.dump(roster, f, indent=1)
        print(f"wrote {len(roster['players'])} players for {roster['team']!r} to {path}")
    return roster


if __name__ == "__main__":
    r = sync()
    for n, t, p in r["players"]:
        print(f"{p:3} {t:4} {n}")
