class LeagueAdapter:
    """Return the user's roster in ffgraph's roster format.

    {"team": "Display name", "players": [["Joe Burrow", "CIN", "QB"], ...]}   # [name, NFL team abbr (nflverse), position]
    Positions: QB RB WR TE K (DST rows may be included; the model ignores them).
    """
    def get_roster(self, cfg):
        raise NotImplementedError
