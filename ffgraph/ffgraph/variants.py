"""Variant sweep: tune on 2024 walk-forward (validation), report 2025 (holdout)."""
import sys, json, os, warnings
warnings.filterwarnings("ignore")
from . import backtest, model
ALL = model.KEY_ABSENT
VARIANTS = {
    "v0_pooled_all": dict(same_season=False, absent_roles=ALL, min_prior_z=0),
    "v1_season_all": dict(same_season=True, absent_roles=ALL, min_prior_z=0),
    "v2_season_z2": dict(same_season=True, absent_roles=ALL, min_prior_z=2),
    "v3_season_noOL": dict(same_season=True, absent_roles=[r for r in ALL if r != "OL"], min_prior_z=0),
    "v4_season_core": dict(same_season=True, absent_roles=["QB1", "RB1", "WR1", "TE1"], min_prior_z=0),
    "v5_season_core_z2": dict(same_season=True, absent_roles=["QB1", "RB1", "WR1", "TE1"], min_prior_z=2),
    # calibration slopes per absent role measured on the 2024 walk-forward of v1 (clipped to [0,1]); test on 2025 only
    "v6_season_calib2024": dict(same_season=True, absent_roles=ALL, min_prior_z=0,
                                calib={"OL": 0.05, "QB1": 0.0, "RB1": 0.55, "RB2": 0.40, "TE1": 0.36, "WR1": 0.32,
                                       "WR2": 0.0, "WR3": 0.0}),
}
if __name__ == "__main__":
    season = int(sys.argv[1]); name = sys.argv[2]
    bt, recs = backtest.run(season=season, cfg=VARIANTS[name], tag="_" + name)
    res = backtest.metrics(bt, recs, season)
    json.dump(res, open(os.path.join(backtest.OUT, f"variant_{season}_{name}.json"), "w"), indent=2, default=float)
    a = res["affected"]
    print(name, season, a["n"], round(a["mae_baseline"], 3), round(a["mae_graph"], 3), round(a["mae_improvement"], 3),
          [round(x, 3) for x in a["mae_improvement_ci95"]], round(a["bias_graph"], 2),
          round(res["spearman_pos_week_all"]["rho_baseline"], 4), round(res["spearman_pos_week_all"]["rho_graph"], 4))
