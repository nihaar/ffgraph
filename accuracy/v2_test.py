import sys, json, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,'/workspace/ffgraph')
from ffgraph import backtest_v2 as b
import pandas as pd
cf={k:b.CFGS[k] for k in ["v2_role_trait","v2_full"]}
for test,tr,wk in [(2026,[2023,2024,2025],range(1,11)),(2025,[2023,2024],range(1,19))]:
    p=b.walk(test,tr,cf,weeks=wk); p.to_csv(f'/workspace/accuracy/v2_preds_{test}.csv',index=False)
    print(test,"DONE",flush=True)
