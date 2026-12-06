"""Offline tests for config, scoring and league adapters (no network).  Run: python -m unittest discover -s tests"""
import os, sys, unittest, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ffgraph"))
import pandas as pd
from ffgraph import config, data
from ffgraph.leagues import sleeper, espn, get_adapter


def use_config(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); f.write(text); f.close()
    os.environ["FFGRAPH_CONFIG"] = f.name
    config._cache.clear()


class ScoringTests(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("FFGRAPH_CONFIG", None); config._cache.clear()

    def frame(self):
        return pd.DataFrame({"position": ["QB", "TE", "RB"], "fantasy_points": [20.0, 10.0, 12.0], "receptions": [0, 6, 3],
                             "passing_tds": [3, 0, 0], "passing_yards": [300, 0, 0], "passing_interceptions": [1, 0, 0]})

    def test_default_is_half_ppr(self):
        use_config("scoring: {preset: half}")
        self.assertEqual(list(data.league_points(self.frame())), [20.0, 13.0, 13.5])

    def test_ppr_pass_td_and_te_premium(self):
        use_config("scoring: {preset: ppr, overrides: {pass_td: 6, te_reception_bonus: 0.5}}")
        self.assertEqual(list(data.league_points(self.frame())), [26.0, 19.0, 15.0])

    def test_bad_override_rejected(self):
        use_config("scoring: {overrides: {nope: 1}}")
        with self.assertRaises(ValueError):
            config.load()


class AdapterTests(unittest.TestCase):
    def test_sleeper(self):
        rosters = [{"roster_id": 1, "owner_id": "u1", "players": ["10", "11", "12"]}]
        users = [{"user_id": "u1", "username": "alice", "display_name": "Alice", "metadata": {"team_name": "Alices"}}]
        db = {"10": {"full_name": "A QB", "position": "QB", "team": "KC"}, "11": {"first_name": "B", "last_name": "WR", "position": "WR", "team": "JAC"},
              "12": {"full_name": "Some LB", "position": "LB", "team": "KC"}}
        r, u = sleeper.pick_roster(rosters, users, "alice")
        out = sleeper.build_roster(r, u, db)
        self.assertEqual(out, {"team": "Alices", "players": [["A QB", "KC", "QB"], ["B WR", "JAX", "WR"]]})

    def test_espn(self):
        j = {"teams": [{"id": 3, "name": "Team Three", "roster": {"entries": [
            {"playerPoolEntry": {"player": {"fullName": "X Back", "defaultPositionId": 2, "proTeamId": 33}}},
            {"playerPoolEntry": {"player": {"fullName": "Def", "defaultPositionId": 16, "proTeamId": 7}}}]}}]}
        self.assertEqual(espn.build_roster(j, 3), {"team": "Team Three", "players": [["Def", "DEN", "DST"], ["X Back", "BAL", "RB"]]})

    def test_yahoo_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            get_adapter("yahoo")


if __name__ == "__main__":
    unittest.main()
