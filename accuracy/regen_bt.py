import warnings; warnings.filterwarnings("ignore")
from ffgraph import backtest
for s in (2023,):
    backtest.run(season=s, weeks=range(1, 19), cfg=dict(same_season=True), tag="_v1_season_all")
    print("done", s, flush=True)
