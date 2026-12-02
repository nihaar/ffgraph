import pandas as pd, numpy as np
preds=pd.read_pickle('exp_preds.pkl')
r=pd.read_parquet('exp_rows.parquet')
def boot(x,n=2000,seed=1):
    rng=np.random.default_rng(seed); x=np.asarray(x); m=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(n)]
    return round(float(np.percentile(m,2.5)),3),round(float(np.percentile(m,97.5)),3)
for name,p in [('E_imp_skill','RB'),('E_imp_skill','TE'),('E_imp_skill','WR'),('D2_questionable_simple','QB'),('D2_questionable_simple','TE'),('D_questionable','QB'),('F_team_change','RB'),('F_team_change','WR'),('D2_questionable_simple','RB'),('D2_questionable_simple','WR')]:
    g=[]
    for t in (2025,2026):
    	base='D0_prod_on_qpop' if name.startswith('D') else 'prod'
    	b=preds[(t,base,p)]; pr=preds[(t,name,p)]; h=r.loc[pr.index].half.fillna(0)
    	g.append((h-b).abs()-(h-pr).abs())
    g=pd.concat(g); print(name,p,len(g),round(g.mean(),4),boot(g))
