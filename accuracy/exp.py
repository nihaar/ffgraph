import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,'/workspace/ffgraph'); sys.path.insert(0,'/workspace/accuracy')
from scipy.stats import spearmanr
from ffgraph import calib
r=pd.read_parquet('exp_rows.parquet')
r=calib.add_opp(r)
r=r[r.n_games>=3].copy()
# features
for c in ['snap_b','car_b','tgt_b','snap3','car3','tgt3']: r[c]=r[c].fillna(0)
r['x_snaptrend']=r.base*(r.snap3-r.snap_b)
r['oppvol_trend']=(r.car3+r.tgt3)-(r.car_b+r.tgt_b)
r['x_imp']=r.base*(r.imp-22.5)/22.5
ps=r.practice_status.fillna('')
q=(r.report_status=='Questionable')
r['x_q_dnp']=r.base*(q&ps.str.startswith('Did Not')); r['x_q_lim']=r.base*(q&ps.str.startswith('Limited')); r['x_q_full']=r.base*(q&ps.str.startswith('Full'))
r['x_q']=r.base*q
r['x_tchg']=r.base*((r.team3.notna())&(r.team3!=r.team))
P=calib.FEATS
V={'prod':(P,{}),
 'A_rb_snap':({**P,'RB':P['RB']+['snap_b']},{}),
 'B_snaptrend':({k:(v+['x_snaptrend'] if k in('RB','WR','TE') else v) for k,v in P.items()},{}),
 'B2_rb_oppvol_trend':({**P,'RB':P['RB']+['oppvol_trend']},{}),
 'C_filtered_base':({k:[{'base':'base_f','tgt_b':'tgt_b_f','car_b':'car_b_f','snap_b':'snap_b_f'}.get(c,c) for c in v] for k,v in P.items()},{}),
 'D_questionable':({k:v+['x_q_dnp','x_q_lim','x_q_full'] for k,v in P.items()},{'qpop':True}),
 'D0_prod_on_qpop':(P,{'qpop':True}),
 'D2_questionable_simple':({k:v+['x_q'] for k,v in P.items()},{'qpop':True}),
 'E_imp_skill':({k:(v+['x_imp'] if k in('RB','WR','TE') else v) for k,v in P.items()},{}),
 'F_team_change':({k:v+['x_tchg'] for k,v in P.items()},{}),
}
# filtered-baseline rows: fall back to raw when filtered missing
for a,b in [('base_f','base'),('tgt_b_f','tgt_b'),('car_b_f','car_b'),('snap_b_f','snap_b')]: r[a]=r[a].fillna(r[b])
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
def boot(x,n=1000,seed=0):
    rng=np.random.default_rng(seed); x=np.asarray(x); m=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(n)]
    return [round(float(np.percentile(m,2.5)),3),round(float(np.percentile(m,97.5)),3)]
res=[]; preds={}
for test,maxw in [(2025,18),(2026,10)]:
    for name,(F,opt) in V.items():
        pop=r if opt.get('qpop') else r[r.qinact==0]
        pop=pop[~((pop.season==test)&(pop.week>maxw))]
        for p,cols in F.items():
            pr=predict(pop,test,cols,p); te=pop.loc[pr.index]
            preds[(test,name,p)]=pr
            res.append(dict(test=test,variant=name,pos=p,n=len(te),mae=float((te.half-pr).abs().mean()),rho=rho(te.assign(pred=pr),'pred'),bias=float((pr-te.half).mean())))
    print(test,'done',flush=True)
R=pd.DataFrame(res)
# deltas vs prod (same population) with bootstrap CI of per-row MAE gain
rows=[]
for (test,name,p),pr in preds.items():
    if name in ('prod','D0_prod_on_qpop'): continue
    base_name='D0_prod_on_qpop' if V[name][1].get('qpop') else 'prod'
    b=preds[(test,base_name,p)]; te=r.loc[pr.index]
    gain=(te.half-b).abs()-(te.half-pr).abs()
    m0=R[(R.test==test)&(R.variant==base_name)&(R.pos==p)].iloc[0]; m1=R[(R.test==test)&(R.variant==name)&(R.pos==p)].iloc[0]
    rows.append(dict(test=test,variant=name,pos=p,n=len(te),mae_prod=round(m0.mae,3),mae_new=round(m1.mae,3),dmae=round(m1.mae-m0.mae,3),
                     gain_ci=boot(gain),rho_prod=round(m0.rho,3),rho_new=round(m1.rho,3),drho=round(m1.rho-m0.rho,3)))
D=pd.DataFrame(rows)
D.to_csv('exp_deltas.csv',index=False); R.to_csv('exp_metrics.csv',index=False)
pd.set_option('display.width',250); print(D.to_string(index=False))
# decision: keep pos-variant if dmae<0 and drho>=-0.002 in BOTH tests
k=D.pivot_table(index=['variant','pos'],columns='test',values=['dmae','drho'])
k['keep']=(k[('dmae',2025)]<0)&(k[('dmae',2026)]<0)&(k[('drho',2025)]>=-0.002)&(k[('drho',2026)]>=-0.002)
print(k.round(3).to_string()); k.to_csv('exp_decision.csv')
pd.to_pickle(preds,'exp_preds.pkl')
