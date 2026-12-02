"""Season-to-date 2026 (weeks 1-11) walk-forward production model (exp_wk11_preds 'prod') vs FP ECR (DynastyProcess
Friday scrape; rank->points map fit on 2025 + 2026 weeks < w). Same style as season_vs_ecr.py."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/workspace/accuracy'); sys.path.insert(0,'/workspace/ffgraph')
from scipy.stats import spearmanr
from ecr import ecr, ecr_map, ecr_pts
from ffgraph.names import norm
preds=pd.read_pickle('exp_wk11_preds.pkl'); r=pd.read_parquet('exp_wk11_rows_feat.parquet')
M=pd.concat([r.loc[preds[(2026,'prod',p)].index,['season','week','team','name','pos','half']].assign(pred=preds[(2026,'prod',p)].values) for p in ['QB','RB','WR','TE']])
M['nk']=M.name.map(norm)
E=pd.concat([ecr(2025),ecr(2026)])
d=pd.read_parquet('/workspace/ffgraph/data/proc/ptg.parquet'); d['nk']=d.name.map(norm)
tr=E.merge(d[['season','week','nk','team','half','active']],on=['season','week','nk','team']); tr=tr[tr.active]
out=[]
for w in range(1,12):
    mp=ecr_map(tr[(tr.season==2025)|((tr.season==2026)&(tr.week<w))])
    e=E[(E.season==2026)&(E.week==w)].copy(); e['ecr_pts']=ecr_pts(e,mp); out.append(e)
E26=pd.concat(out)
X=M.merge(E26[['week','nk','team','pos','ecr','ecr_pts']],on=['week','nk','team','pos'])
def summ(X):
    res=[]
    for pos,g in X.groupby('pos'):
        bl=0.5*g.pred+0.5*g.ecr_pts
        rw=lambda f: np.nanmean([spearmanr(f(x),x.half)[0] for _,x in g.groupby('week') if len(x)>=8])
        res.append(dict(pos=pos,n=len(g),mae_model=round((g.pred-g.half).abs().mean(),3),mae_ecr=round((g.ecr_pts-g.half).abs().mean(),3),mae_blend=round((bl-g.half).abs().mean(),3),
          bias_model=round((g.pred-g.half).mean(),2),bias_ecr=round((g.ecr_pts-g.half).mean(),2),rho_model=round(rw(lambda x:x.pred),3),rho_ecr=round(rw(lambda x:-x.ecr),3),rho_blend=round(rw(lambda x:0.5*x.pred+0.5*x.ecr_pts),3)))
    return pd.DataFrame(res)
S=summ(X); print('2026 wk1-11'); print(S.to_string(index=False)); S.to_csv('season2026_model_vs_ecr.csv',index=False)
W=summ(X[X.week==11].assign(week=11)); print('wk11 only (walk-forward backtest model, calib population)'); print(W.to_string(index=False))
