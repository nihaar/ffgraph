"""Week-12 review candidate tests (re-tests + new OL yards-before-contact feature). Walk-forward: A = fit 2023-24 (+2025 wks<w) test 2025; B = fit 2023-25 (+2026 wks<w)
test 2026 wks 1-12. Keep a pos-variant only if MAE drops in both, drho >= -0.002 in both, pooled bootstrap CI of the
per-row MAE gain excludes 0. QB uses the production Q population (Questionable-but-inactive rows included)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,'/workspace/ffgraph'); sys.path.insert(0,'/workspace/accuracy')
from scipy.stats import spearmanr
from ffgraph import calib
r=pd.read_parquet('exp_rows_wk12.parquet')
r=calib.add_opp(r)
r=r[r.n_games>=3].copy()
T=pd.read_parquet('team_feats_wk12.parquet')
r=r.merge(T,on=['season','week','team'],how='left')
r=r.merge(T[['season','week','team','dsackr']].rename(columns={'team':'opp','dsackr':'opp_dsackr'}),on=['season','week','opp'],how='left')
print('team-feat match', r.sackr.notna().mean().round(4), r.opp_dsackr.notna().mean().round(4))
for c in ['snap_b','car_b','tgt_b','snap3','car3','tgt3','snapc_b','snapc3','tsh_b','csh_b']: r[c]=r[c].fillna(0)
for c in ['sackr','qbrsh','nqsr','dsackr','opp_dsackr','ybcpc']: r[c]=r[c].fillna(r[c].mean())
r['x_imp']=r.base*(r.imp-22.5)/22.5
r['x_q']=r.base*(r.report_status=='Questionable')
r['x_snapc_tr']=r.base*(r.snapc3-r.snapc_b)/60
r['x_qbrsh']=r.base*(r.qbrsh-.157)/.157
r['tgt_qbrsh']=r.tgt_b*(r.qbrsh-.157)/.157
r['x_sack']=r.base*(r.sackr-.066)/.066
r['x_oppsack']=r.base*(r.opp_dsackr-.066)/.066
r['x_nqsr']=r.base*(r.nqsr-.40)/.40
r['x_ybc']=r.base*(r.ybcpc-2.39)/2.39
r['x_mqb']=r.base*(r.qbrsh>=.22)
r['car_ybc']=r.car_b*(r.ybcpc-2.39)/2.39
P=calib.FEATS
add=lambda pos,cols: {k:(v+cols if k in pos else v) for k,v in P.items()}
V={'prod':P,
 'A1_rb_snapcount':add(('RB',),['snapc_b']),
 'B1_rb_mobileqb_rushshare':add(('RB',),['x_qbrsh']),
 'B3_rb_mobileqb_flag':add(('RB',),['x_mqb']),
 'C1_own_sackrate':add(('QB','WR','TE'),['x_sack']),
 'C4_rb_ol_ybc':add(('RB',),['x_ybc']),
 'C5_rb_ol_ybc_carries':add(('RB',),['car_ybc']),
 'C6_rb_ybc_plus_mobileqb':add(('RB',),['x_ybc','x_qbrsh']),
 'D1_target_share':add(('RB','WR','TE'),['tsh_b']),
}
def X(df,cols): return np.column_stack([np.ones(len(df))]+[df[c].values for c in cols])
def predict(pop,test,cols,p):
    out=[]
    for w in sorted(pop[pop.season==test].week.unique()):
        tr=pop[(pop.pos==p)&((pop.season<test)&(pop.season>=2023)|((pop.season==test)&(pop.week<w)))]
        mu=tr[cols].mean(); tr=tr.fillna({c:mu[c] for c in cols})
        b=np.linalg.lstsq(X(tr,cols),tr.half.values,rcond=None)[0]
        te=pop[(pop.pos==p)&(pop.season==test)&(pop.week==w)].fillna({c:mu[c] for c in cols})
        out.append(pd.Series(np.clip(X(te,cols)@b,0,None),index=te.index))
    return pd.concat(out)
def rho(df,c): return float(np.nanmean([spearmanr(g[c],g.half)[0] for _,g in df.groupby('week') if len(g)>=8]))
def boot(x,n=2000,seed=0):
    rng=np.random.default_rng(seed); x=np.asarray(x); m=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(n)]
    return [round(float(np.percentile(m,2.5)),3),round(float(np.percentile(m,97.5)),3)]
res=[]; preds={}
for test,maxw in [(2025,18),(2026,12)]:
    for name,F in V.items():
        for p,cols in F.items():
            if name!='prod' and cols==P[p]: continue
            pop=r if p=='QB' else r[r.qinact==0]
            pop=pop[~((pop.season==test)&(pop.week>maxw))]
            pr=predict(pop,test,cols,p); te=pop.loc[pr.index]
            preds[(test,name,p)]=pr
            res.append(dict(test=test,variant=name,pos=p,n=len(te),mae=float((te.half-pr).abs().mean()),rho=rho(te.assign(pred=pr),'pred'),bias=float((pr-te.half).mean())))
    print(test,'done',flush=True)
R=pd.DataFrame(res); R.to_csv('exp_wk12_metrics.csv',index=False)
rows=[]
for name in V:
    if name=='prod': continue
    for p in P:
        if (2025,name,p) not in preds: continue
        g=[]; d={}
        for t in (2025,2026):
            b=preds[(t,'prod',p)]; pr=preds[(t,name,p)]; h=r.loc[pr.index].half
            gain=(h-b).abs()-(h-pr).abs(); g.append(gain)
            m0=R[(R.test==t)&(R.variant=='prod')&(R.pos==p)].iloc[0]; m1=R[(R.test==t)&(R.variant==name)&(R.pos==p)].iloc[0]
            d[t]=(round(m0.mae,3),round(m1.mae,3),round(m1.mae-m0.mae,3),round(m1.rho-m0.rho,3))
        ci=boot(pd.concat(g))
        keep=(d[2025][2]<0)&(d[2026][2]<0)&(d[2025][3]>=-0.002)&(d[2026][3]>=-0.002)&(ci[0]>0)
        rows.append(dict(variant=name,pos=p,mae25=f'{d[2025][0]}->{d[2025][1]}',dmae25=d[2025][2],drho25=d[2025][3],mae26=f'{d[2026][0]}->{d[2026][1]}',dmae26=d[2026][2],drho26=d[2026][3],pooled_gain_ci=ci,keep=keep))
D=pd.DataFrame(rows); pd.set_option('display.width',250); print(D.to_string(index=False)); D.to_csv('exp_wk12_decision.csv',index=False)
pd.to_pickle(preds,'exp_wk12_preds.pkl'); r.to_parquet('exp_wk12_rows_feat.parquet')
