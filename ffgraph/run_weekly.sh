#!/usr/bin/env bash
# Usage: ./run_weekly.sh <season> <week> [extra ffgraph.week flags, e.g. --espn saved.json | --no-ecr]
#
# Refreshes nflverse data, rebuilds processed tables, fetches current-week FantasyPros ranks (if available for <week>),
# runs the projections and writes out/week<WW>_<season>_report.md.
# Optional scenario run: SCENARIO_OUT="<gsis_id> <gsis_id>" ./run_weekly.sh 2026 13  (force those players OUT, extra run tagged _scenario)
set -euo pipefail
cd "$(dirname "$0")"
S=${1:-2026}; W=${2:-8}; shift 2 || true
export PYTHONPATH=.
python3 - <<PY
from ffgraph import data, model
import os
data.download()                                   # refreshes current-season nflverse files
data._check_scoring_cache()                       # reset caches if scoring in config.yaml changed
for f in ["ptg.parquet", "teamgames.parquet", "mech.parquet", "roles.parquet", "calib_rows.parquet", "oppd.parquet", "def_games.parquet"]:
    p = os.path.join(data.PROC, f)
    if os.path.exists(p): os.remove(p)
d, tg = data.build(force=True)
model.assign_roles(d).to_parquet(os.path.join(data.PROC, "roles.parquet"))
from ffgraph import calib; calib.build_rows(tuple(range(2022, $S + 1)), force=True)   # calibrated-baseline training rows (2022 for oppd EB)
from ffgraph import oppd; oppd.build(calib.build_rows(tuple(range(2022, $S + 1))), force=True)   # opponent DvP features
PY
mkdir -p out
rm -f out/backtest_${S}_v1_season_all_rows.csv out/backtest_${S}_v2_edges*.csv   # force re-train of current-season residuals (v1+v2)
python3 -m ffgraph.week --season $S --week $W "$@"
if [ -n "${SCENARIO_OUT:-}" ]; then
  python3 -m ffgraph.week --season $S --week $W --out $SCENARIO_OUT "$@"   # tagged _scenario
fi
python3 -m ffgraph.report --season $S --week $W
