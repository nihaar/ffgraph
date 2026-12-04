import json
from .. import config
from .base import LeagueAdapter


class ManualAdapter(LeagueAdapter):
    """Read the roster file named by roster_path (default ffgraph/roster.json; falls back to roster.example.json)."""
    def get_roster(self, cfg):
        return load_roster_file(config.roster_path(cfg))


def load_roster_file(path):
    import os
    if not os.path.exists(path):
        alt = os.path.join(os.path.dirname(path), "roster.example.json")
        if not os.path.exists(alt):
            raise FileNotFoundError(f"no roster file at {path}; copy ffgraph/roster.example.json to ffgraph/roster.json")
        path = alt
    return json.load(open(path))
