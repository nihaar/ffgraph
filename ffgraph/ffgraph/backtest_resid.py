"""Walk-forward test of the residual-calibrated model on 2025 (trained on 2024 + 2025 weeks < w only)."""
import os, json, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from . import backtest, resid
OUT = backtest.OUT

def load(season, tag="_v1_season_all"):
    bt = pd.read_csv(os.path.join(OUT, f"backtest_{season}{tag}_rows.csv")); bt["drivers"] = bt.drivers.fillna("")
    rc = pd.read_csv(os.path.join(OUT, f"backtest_{season}{tag}_edges_applied.csv")); rc["season"] = season
    return bt, rc

if __name__ == "__main__":
    # --from2022: train on every completed season from 2022 (needs backtest.run(2022, ...) rows) instead of 2024-25;
    # used by ffgraph.experiments so 2023/2024 can be holdouts. Outputs get a "_from2022" suffix.
    from2022 = "--from2022" in sys.argv
    argv = [a for a in sys.argv if a != "--from2022"]
    test = int(argv[1]) if len(argv) > 1 else 2025
    tag = argv[2] if len(argv) > 2 else "_v1_season_all"     # e.g. _v1_fb (fallback-role variant)
    sfx = "" if tag == "_v1_season_all" else tag
    if from2022:
        sfx += "_from2022"
        train_seasons = [s for s in range(2022, test) if os.path.exists(os.path.join(OUT, f"backtest_{s}{tag}_rows.csv"))]
    else:
        train_seasons = [s for s in (2024, 2025) if s < test]
    tr = [load(s, tag) for s in train_seasons]
    bt_t, rc_t = load(test, tag)
    outs, recs_out = [], []
    for w in sorted(bt_t.week.unique()):
        b_tr = pd.concat([x[0] for x in tr] + [bt_t[bt_t.week < w]]); r_tr = pd.concat([x[1] for x in tr] + [rc_t[rc_t.week < w]])
        beta = resid.fit(b_tr, r_tr)
        cur = bt_t[bt_t.week == w].drop(columns=["adj", "log_adj", "drivers"])
        rw = rc_t[rc_t.week == w]
        a = resid.apply(cur, rw, beta)
        outs.append(a)
    bt = pd.concat(outs, ignore_index=True)
    bt["affected"] = bt.affected.astype(bool)
    bt.to_csv(os.path.join(OUT, f"backtest_{test}{sfx}_resid_rows.csv"), index=False)
    res = backtest.metrics(bt, rc_t, test)
    json.dump(res, open(os.path.join(OUT, f"backtest_{test}{sfx}_resid_metrics.json"), "w"), indent=2, default=float)
    a = res["affected"]
    print("resid", test, a["n"], round(a["mae_baseline"], 3), round(a["mae_graph"], 3), round(a["mae_improvement"], 3),
          [round(x, 3) for x in a["mae_improvement_ci95"]], round(a["bias_graph"], 2),
          round(res["spearman_pos_week_all"]["rho_baseline"], 4), round(res["spearman_pos_week_all"]["rho_graph"], 4))
    print(json.dumps({k: res[k] for k in ["by_A_role", "by_pos", "spearman_affected_by_pos", "ecr_affected", "spearman_vs_ecr_same_players"]}, indent=1, default=float))
    beta = resid.fit(pd.concat([x[0] for x in tr] + [bt_t]), pd.concat([x[1] for x in tr] + [rc_t]))
    print(beta.sort_values("beta").round(3).to_string())
