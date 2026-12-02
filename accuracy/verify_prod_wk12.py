import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,'/workspace/ffgraph')
from scipy.stats import spearmanr
from ffgraph import calib
r=calib.add_extra(calib.add_opp(calib.build_rows((2022,2023,2024,2025,2026))))
qr=calib.add_extra(calib.add_opp(calib.build_q_rows((2023,2024,2025,2026),force=True)))
print('q rows',len(qr))
R=pd.concat([r,qr],ignore_index=True)
def run(test,maxw,feats):
    old=calib.FEATS; calib.FEATS=feats
    out=[]
    for w in range(1,maxw+1):
        tr=R[(R.season>=2023)&((R.season<test)|((R.season==test)&(R.week<w)))]
        co=calib.fit(tr)
        te=R[(R.season==test)&(R.week==w)]
        out.append(calib.apply(te,co))
    calib.FEATS=old
    return pd.concat(out)
res=[]
for test,maxw in [(2025,18),(2026,12)]:
    a=run(test,maxw,calib.PRE_WK12_FEATS); b=run(test,maxw,calib.FEATS)
    for p in ['QB','RB','WR','TE']:
        m=(a.pos==p)&(a.n_games>=3)
        if p not in calib.Q_POS: m&=a.half.notna()&~a.index.isin(a.index[a.gsis_id.isin(qr.gsis_id)&(a.half==0)&False])
        A=a[m]; B=b[m]
        # production population: non-QB excludes Q-inactive rows (qr rows only exist for QB anyway)
        rh=lambda X: np.nanmean([spearmanr(g.base,g.half)[0] for _,g in X.groupby('week') if len(g)>=8])
        g=(A.half-A.base).abs()-(B.half-B.base).abs()
        rng=np.random.default_rng(0); bs=[g.values[rng.integers(0,len(g),len(g))].mean() for _ in range(1000)]
        res.append(dict(test=test,pos=p,n=len(A),mae_before=round((A.half-A.base).abs().mean(),3),mae_after=round((B.half-B.base).abs().mean(),3),
                        gain_ci=[round(np.percentile(bs,2.5),3),round(np.percentile(bs,97.5),3)],rho_before=round(rh(A),3),rho_after=round(rh(B),3)))
D=pd.DataFrame(res); print(D.to_string(index=False)); D.to_csv('verify_prod_calib_wk12.csv',index=False)
