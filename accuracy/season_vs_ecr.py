import sys, numpy as np, pandas as pd
sys.path.insert(0,'/workspace/accuracy'); sys.path.insert(0,'/workspace/ffgraph')
from scipy.stats import spearmanr
from ecr import ecr, ecr_map, ecr_pts
from ffgraph.names import norm
preds=pd.read_pickle('exp_preds.pkl'); r=pd.read_parquet('exp_rows.parquet')
rows=[]
for p in ['QB','RB','WR','TE']:
    for v in ['prod','E_imp_skill','D2_questionable_simple']:
        s=preds[(2026,v,p)]; t=r.loc[s.index,['season','week','team','name','pos','half']].assign(pred=s.values,variant=v); rows.append(t)
M=pd.concat(rows); M['nk']=M.name.map(norm)
E=pd.concat([ecr(2025),ecr(2026)])
d=pd.read_parquet('/workspace/ffgraph/data/proc/ptg.parquet'); d['nk']=d.name.map(norm)
tr=E.merge(d[['season','week','nk','team','half','active']],on=['season','week','nk','team']); tr=tr[tr.active]
out=[]
for w in range(1,11):
    mp=ecr_map(tr[(tr.season==2025)|((tr.season==2026)&(tr.week<w))])
    e=E[(E.season==2026)&(E.week==w)].copy(); e['ecr_pts']=ecr_pts(e,mp); out.append(e)
E26=pd.concat(out)
X=M.merge(E26[['week','nk','team','pos','ecr','ecr_pts']],on=['week','nk','team','pos'])
X=X[X.variant=='prod']
res=[]
for pos,g in X.groupby('pos'):
    rh=lambda c,sg=1: np.nanmean([spearmanr(sg*x[c],x.half)[0] for _,x in g.groupby('week') if len(x)>=8])
    bl=0.5*g.pred+0.5*g.ecr_pts
    res.append(dict(pos=pos,n=len(g),mae_model=round((g.pred-g.half).abs().mean(),3),mae_ecr=round((g.ecr_pts-g.half).abs().mean(),3),mae_blend=round((bl-g.half).abs().mean(),3),
      bias_model=round((g.pred-g.half).mean(),2),bias_ecr=round((g.ecr_pts-g.half).mean(),2),rho_model=round(rh('pred'),3),rho_ecr=round(rh('ecr',-1),3),rho_blend=round(np.nanmean([spearmanr(0.5*x.pred+0.5*x.ecr_pts,x.half)[0] for _,x in g.groupby('week') if len(x)>=8]),3)))
R=pd.DataFrame(res); print(R.to_string(index=False)); R.to_csv('season2026_model_vs_ecr.csv',index=False)
