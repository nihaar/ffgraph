"""Offline tests for the experiment harness metrics (synthetic data, no downloads)."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ffgraph"))
import numpy as np, pandas as pd
from ffgraph import experiments as E


def frame(seed=0, n_weeks=6, per=12):
    rng = np.random.default_rng(seed)
    rows = []
    for s in (2023, 2024, 2025, 2026):
        for w in range(1, n_weeks + 1):
            for p in E.POS:
                for i in range(per):
                    truth = rng.uniform(2, 20)
                    rows.append(dict(season=s, week=w, pos=p, half=truth + rng.normal(0, 3),
                                     good=truth, bad=truth + rng.normal(0, 6), ecr=0.0))
    return pd.DataFrame(rows)


class HarnessTests(unittest.TestCase):
    def test_keep_rule_accepts_clear_win_and_rejects_loss(self):
        df = frame()
        self.assertTrue(E.compare(df, "bad", "good")["keep"])
        self.assertFalse(E.compare(df, "good", "bad")["keep"])

    def test_cluster_boot_brackets_mean(self):
        df = frame(); df["g"] = (df.half - df.bad).abs() - (df.half - df.good).abs()
        lo, hi = E.cluster_boot(df, "g", n=500)
        self.assertLess(lo, df.g.mean()); self.assertGreater(hi, df.g.mean()); self.assertGreater(lo, 0)

    def test_startsit_perfect_and_rank_column(self):
        df = frame(); df["oracle"] = df.half
        self.assertEqual(E.startsit(df, "oracle")["hit"], 1.0)
        df["r"] = (-df.half).groupby([df.season, df.week, df.pos]).rank()
        self.assertEqual(E.startsit(df, None, rank_col="r")["hit"], 1.0)
        self.assertGreater(E.startsit(df, "good")["hit"], E.startsit(df, "bad")["hit"] - 0.05)

    def test_plan_specs_only_add_features(self):
        s = dict(E.BASE_SPEC)
        for eid, _, mk in E.plan():
            c = mk(s)
            for p in E.POS:
                self.assertTrue(set(s["feats"][p]) <= set(c["feats"][p]), eid)


if __name__ == "__main__":
    unittest.main()
