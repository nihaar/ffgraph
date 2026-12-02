"""Week 12 post-mortem tables: Tue snapshot vs Sat 11/28 re-run vs FP ECR (Fri 11/27) vs ESPN final. Run after eval_snapshot.py 12."""
import pandas as pd, numpy as np
from scipy.stats import spearmanr
pd.set_option('display.width',250)
R=pd.read_csv('week12_eval_rows_raw.csv',dtype={'gsis_id':str})
S=pd.read_csv('/workspace/ffgraph_backup_wk12_20261201/out/week12_2026_projections.csv',dtype={'gsis_id':str})[['gsis_id','adj','inj_status']].rename(columns={'adj':'adj_sat','inj_status':'inj_sat'}).drop_duplicates('gsis_id')
R=R.merge(S,on='gsis_id',how='left')
R.to_csv('week12_eval_rows.csv',index=False)
pop=R[R.adj.notna()&R.ecr.notna()&R.played].copy()
cols=[('adj','ffgraph_tue'),('adj_sat','ffgraph_sat'),('ecr_pts','FP_ECR_fri'),('espn_proj','ESPN_final')]
def tab(pop,rho=True):
    out=[]
    for pos,g in list(pop.groupby('pos'))+[('ALL',pop)]:
        r=dict(pos=pos,n=len(g))
        for c,l in cols:
            gg=g.dropna(subset=[c]); e=gg[c]-gg.half
            r[l+'_mae']=round(e.abs().mean(),2); r[l+'_bias']=round(e.mean(),2)
            if rho and pos!='ALL': r[l+'_rho']=round(spearmanr(gg[c],gg.half)[0],3)
            r[l+'_n']=len(gg)
        out.append(r)
    return pd.DataFrame(out)
T=tab(pop); print(T.T.to_string()); T.to_csv('week12_accuracy_by_pos.csv',index=False)
c4=pop.dropna(subset=['adj_sat','espn_proj'])
C=tab(c4,rho=False); print('\ncommon 4-source subset'); print(C[['pos','n']+[l+'_mae' for _,l in cols]].to_string(index=False))
C.to_csv('week12_accuracy_common.csv',index=False)
lim={'QB':24,'RB':36,'WR':48,'TE':18,'K':12}
st=c4[c4.apply(lambda r: r.ecr_posrank<=lim[r.pos],axis=1)]
rows=[]
for pos,g in list(st.groupby('pos'))+[('ALL',st)]:
    r=dict(pos=pos,n=len(g))
    for c,l in cols: e=g[c]-g.half; r[l]=f'{e.abs().mean():.2f} ({e.mean():+.2f})'
    rows.append(r)
ST=pd.DataFrame(rows); print('\nstarter tier'); print(ST.to_string(index=False)); ST.to_csv('week12_starter_tier.csv',index=False)
# biggest misses (starter-relevant: any source >= 8 or actual >= 15)
pop['err_tue']=pop.adj-pop.half; pop['err_ecr']=pop.ecr_pts-pop.half
m=pop[(pop.ecr_posrank<=pop.pos.map(lim))|(pop.half>=15)].copy()
m['abs']=m.err_tue.abs()
print('\nbiggest ffgraph misses');print(m.sort_values('abs',ascending=False).head(25)[['name','team','pos','half','adj','adj_sat','ecr_pts','ecr_posrank','espn_proj','inj_status','act_off_pct','act_car','act_tgt','act_rec']].round(1).to_string())
