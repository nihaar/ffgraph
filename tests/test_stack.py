"""Offline tests for the production stack (ffgraph/stack.py): feature sets, ECR / no-ECR prediction, rollback switch."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ffgraph"))
import numpy as np, pandas as pd
from ffgraph import calib, stack


def synth(n=4000, seed=0):
    """Training-like frame: every column stack.feats() needs, plus ecr/lecr and a half target driven by base and ECR."""
    rng = np.random.default_rng(seed)
    cols = set(c for p in stack.POS for c in stack.feats()[p])
    d = pd.DataFrame({c: rng.normal(0, 1, n) for c in cols})
    d["base"] = rng.uniform(2, 20, n)
    d["pos"] = rng.choice(stack.POS, n)
    d["ecr"] = rng.uniform(1, 60, n)
    d["half"] = 0.8 * d.base - 2.0 * np.log(d.ecr) + 6 + rng.normal(0, 1, n)
    return stack.add_ecr_terms(d)


class StackTests(unittest.TestCase):
    def test_feats_extend_production_feats(self):
        f = stack.feats()
        for p in stack.POS:
            self.assertEqual(f[p][:len(calib.FEATS[p])], calib.FEATS[p])
            self.assertTrue(set(stack.ROLE_X[p]) <= set(f[p]))
        self.assertIn("x_seed", f["QB"])        # N1 / new-starter seed stays a QB feature

    def test_predict_uses_ecr_when_present_and_falls_back(self):
        d = synth()
        tr, te = d.iloc[:3600], d.iloc[3600:].copy()
        co = stack.fit(tr)
        p_with = stack.predict(te, co)
        te2 = te.copy(); te2["ecr"] = np.nan
        p_without = stack.predict(te2, co)
        self.assertTrue(p_with.notna().all() and p_without.notna().all())
        self.assertGreaterEqual(p_with.min(), 0)
        err_with = (te.half - p_with).abs().mean(); err_without = (te.half - p_without).abs().mean()
        self.assertLess(err_with, err_without)      # ECR is informative in the synthetic data

    def test_rollback_switch_returns_old_base(self):
        cur = pd.DataFrame({"gsis_id": ["a", "b"], "pos": ["WR", "K"], "base": [10.0, 8.0]})
        old = stack.STACK
        try:
            stack.STACK = False
            out = stack.apply(cur, cur, None, 2026, 14)
        finally:
            stack.STACK = old
        self.assertEqual(list(out.base), [10.0, 8.0])
        self.assertFalse(out["stack"].any())
        self.assertEqual(list(out.base_cal), [10.0, 8.0])

    def test_vac_control_is_training_only(self):
        """N5c (Week 14 review): x_vac_car is an RB training feature, but predict() must ignore its value."""
        if not stack.VAC_CONTROL:
            self.skipTest("FFGRAPH_VAC=0")
        self.assertIn("x_vac_car", stack.feats()["RB"])
        for p in ("QB", "WR", "TE"):
            self.assertNotIn("x_vac_car", stack.feats()[p])
        d = synth(); d["x_vac_car"] = 3.0
        co = stack.fit(d.iloc[:3600])
        te = d.iloc[3600:].copy()
        p0 = stack.predict(te, co)
        te["x_vac_car"] = 25.0
        pd.testing.assert_series_equal(p0, stack.predict(te, co))


if __name__ == "__main__":
    unittest.main()
