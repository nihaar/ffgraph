set -e
cd /workspace/ffgraph
export PYTHONPATH=.
python3 - <<PY
from ffgraph import data, model
import os
for f in ["ptg.parquet", "teamgames.parquet", "mech.parquet", "roles.parquet", "calib_rows.parquet", "oppd.parquet", "def_games.parquet"]:
    p = os.path.join(data.PROC, f)
    if os.path.exists(p): os.remove(p)
d, tg = data.build(force=True)
model.assign_roles(d).to_parquet(os.path.join(data.PROC, "roles.parquet"))
from ffgraph import calib; calib.build_rows(tuple(range(2022, 2027)), force=True)
from ffgraph import oppd; oppd.build(calib.build_rows(tuple(range(2022, 2027))), force=True)
print("REBUILD DONE")
PY
