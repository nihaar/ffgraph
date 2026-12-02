"""Season-to-date 2026 (weeks 1-12) walk-forward production model (exp_wk12_preds 'prod') vs FP ECR (DynastyProcess
Friday scrape; rank->points map fit on 2025 + 2026 weeks < w). Same style as season_vs_ecr.py."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/workspace/accuracy'); sys.path.insert(0,'/workspace/ffgraph')
from scipy.stats import spearmanr
from ecr import ecr, ecr_map, ecr_pts
from ffgraph.names import norm
preds=pd.read_pickle('exp_wk12_preds.pkl'); r=pd.read_parquet('exp_wk12_rows_feat.parquet')
M=pd.concat([r.loc[preds[(2026,'prod',p)].index,['season','week','team','gsis_id','name','pos','half']].assign(pred=preds[(2026,'prod',p)].values) for p in ['QB','RB','WR','TE']])
M['nk']=M.name.map(norm)
E=pd.concat([ecr(2025),ecr(2026)])
d=pd.read_parquet('/workspace/ffgraph/data/proc/ptg.parquet'); d['nk']=d.name.map(norm)
tr=E.merge(d[['season','week','nk','team','half','active']],on=['season','week','nk','team']); tr=tr[tr.active]
out=[]
for w in range(1,13):
    mp=ecr_map(tr[(tr.season==2025)|((tr.season==2026)&(tr.week<w))])
    e=E[(E.season==2026)&(E.week==w)].copy(); e['ecr_pts']=ecr_pts(e,mp); out.append(e)
E26=pd.concat(out)
X=M.merge(E26[['week','nk','team','pos','ecr','ecr_pts']],on=['week','nk','team','pos'])
ES=pd.read_csv('espn_proj_2026_wk1_12.csv',dtype={'gsis_id':str})[['week','gsis_id','espn_proj']]
X=X.merge(ES,on=['week','gsis_id'],how='left')
def summ(X):
    res=[]
    for pos,g in X.groupby('pos'):
        bl=0.5*g.pred+0.5*g.ecr_pts
        rw=lambda f: np.nanmean([spearmanr(f(x),x.half)[0] for _,x in g.groupby('week') if len(x)>=8])
        res.append(dict(pos=pos,n=len(g),mae_model=round((g.pred-g.half).abs().mean(),3),mae_ecr=round((g.ecr_pts-g.half).abs().mean(),3),mae_blend=round((bl-g.half).abs().mean(),3),
          bias_model=round((g.pred-g.half).mean(),2),bias_ecr=round((g.ecr_pts-g.half).mean(),2),rho_model=round(rw(lambda x:x.pred),3),rho_ecr=round(rw(lambda x:-x.ecr),3),rho_blend=round(rw(lambda x:0.5*x.pred+0.5*x.ecr_pts),3),
          n_espn=int(g.espn_proj.notna().sum()),mae_model_on_espn=round((g.pred-g.half)[g.espn_proj.notna()].abs().mean(),3),mae_ecr_on_espn=round((g.ecr_pts-g.half)[g.espn_proj.notna()].abs().mean(),3),mae_espn=round((g.espn_proj-g.half).abs().mean(),3),bias_espn=round((g.espn_proj-g.half).mean(),2)))
    return pd.DataFrame(res)
S=summ(X); print('2026 wk1-12'); print(S.to_string(index=False)); S.to_csv('season2026_model_vs_ecr.csv',index=False)
W=summ(X[X.week==12].assign(week=12)); print('wk12 only (walk-forward backtest model, calib population)'); print(W.to_string(index=False))
