"""Offline tests for the Week-14 backup-QB bench fix (week.backup_qb_bench / BENCH_RESPECT_STARTER)."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ffgraph"))
import pandas as pd
from ffgraph import week


def frame(rows):
    return pd.DataFrame(rows, columns=["gsis_id", "team", "pos", "role"])


class BenchTests(unittest.TestCase):
    def setUp(self):
        self.old = week.BENCH_RESPECT_STARTER
        week.BENCH_RESPECT_STARTER = True

    def tearDown(self):
        week.BENCH_RESPECT_STARTER = self.old

    def test_week14_ind_announced_starter_is_not_benched(self):
        # W14 IND: Richardson started (depth-chart starter) but primary_roles named Leonard the primary QB1.
        adj = frame([("richardson", "IND", "QB", "QB1"), ("leonard", "IND", "QB", "QB2")])
        prim = {"leonard": "QB1", "richardson": "QB2"}
        bench = week.backup_qb_bench(adj, prim, set(), {"IND": "richardson"})
        self.assertFalse(bench.any())
        week.BENCH_RESPECT_STARTER = False          # old rule: the bug
        self.assertEqual(list(adj.gsis_id[week.backup_qb_bench(adj, prim, set(), {"IND": "richardson"})]), ["richardson"])

    def test_true_backup_still_benched_when_primary_qb1_active(self):
        # Backup started while the primary QB1 was hurt; primary is back and is the announced starter -> backup benched.
        adj = frame([("starter", "TB", "QB", "QB2"), ("backup", "TB", "QB", "QB1")])
        prim = {"starter": "QB1", "backup": "QB2"}
        bench = week.backup_qb_bench(adj, prim, set(), {"TB": "starter"})
        self.assertEqual(list(adj.gsis_id[bench]), ["backup"])

    def test_no_bench_when_primary_qb1_is_out(self):
        adj = frame([("backup", "TB", "QB", "QB1"), ("starter", "TB", "QB", None)])
        prim = {"starter": "QB1", "backup": "QB2"}
        self.assertFalse(week.backup_qb_bench(adj, prim, {"starter"}, {"TB": "backup"}).any())

    def test_team_without_known_starter_keeps_old_behaviour(self):
        adj = frame([("x", "ARI", "QB", "QB1"), ("y", "ARI", "QB", "QB2")])
        prim = {"y": "QB1"}
        self.assertEqual(list(adj.gsis_id[week.backup_qb_bench(adj, prim, set(), {})]), ["x"])


if __name__ == "__main__":
    unittest.main()
