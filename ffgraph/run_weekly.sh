#!/usr/bin/env bash
# Usage: ./run_weekly.sh <season> <week> [--espn saved.json]   (FantasyPros pages at /workspace/fp<week>_{qb,rb,wr,te}.html + /workspace/k<week>.html)
set -euo pipefail
cd "$(dirname "$0")"
S=${1:-2026}; W=${2:-8}; shift 2 || true
export PYTHONPATH=.
python3 - <<PY
from ffgraph import data, model
import os
data.download()                                   # refreshes current-season nflverse files
for f in ["ptg.parquet", "teamgames.parquet", "mech.parquet", "roles.parquet", "calib_rows.parquet", "oppd.parquet", "def_games.parquet"]:
    p = os.path.join(data.PROC, f)
    if os.path.exists(p): os.remove(p)
d, tg = data.build(force=True)
model.assign_roles(d).to_parquet(os.path.join(data.PROC, "roles.parquet"))
from ffgraph import calib; calib.build_rows(tuple(range(2022, $S + 1)), force=True)   # calibrated-baseline training rows (2022 for oppd EB)
from ffgraph import oppd; oppd.build(calib.build_rows(tuple(range(2022, $S + 1))), force=True)   # opponent DvP features
PY
rm -f out/backtest_${S}_v1_season_all_rows.csv out/backtest_${S}_v2_edges*.csv   # force re-train of current-season residuals (v1+v2)
python3 -m ffgraph.week --season $S --week $W "$@"
python3 -m ffgraph.week --season $S --week $W --lamar-out "$@"   # example scenario; edit/remove as needed
python3 -m ffgraph.report
