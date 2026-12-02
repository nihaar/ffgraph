"""Team-specific dependency tests (Week-11 review), same walk-forward/keep rule as exp_wk11.py.
B3: RB base x mobile-QB indicator (team trailing QB rush share >= .22, e.g. BAL/PHI/BUF/WAS-type offenses).
B4: team-specific RB residual effect: after fitting production calib on the training window, the mean residual of the
    same team's RB rows over the prior + current season weeks < w, shrunk n/(n+50), is added (team x RB random effect).
B5: same as B4 but only for teams in the mobile-QB group (team-specific mobile-QB effect on its RBs)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,'/workspace/ffgraph')
from scipy.stats import spearmanr
from ffgraph import calib
r=pd.read_parquet('exp_wk11_rows_feat.parquet')
r['mob']=(r.qbrsh>=.22).astype(float); r['x_mob']=r.base*r.mob
P=calib.FEATS; K=50
def X(df,cols): return np.column_stack([np.ones(len(df))]+[df[c].values for c in cols])
def predict(pop,test,cols,p,team_eff=None):
    out=[]
    for w in sorted(pop[pop.season==test].week.unique()):
        tr=pop[(pop.pos==p)&((pop.season<test)&(pop.season>=2023)|((pop.season==test)&(pop.week<w)))]
        mu=tr[cols].mean(); tr=tr.fillna({c:mu[c] for c in cols})
        b=np.linalg.lstsq(X(tr,cols),tr.half.values,rcond=None)[0]
        te=pop[(pop.pos==p)&(pop.season==test)&(pop.week==w)].fillna({c:mu[c] for c in cols})
        pr=X(te,cols)@b
        if team_eff:
            win=tr[(tr.season==test)|(tr.season==test-1)]
            res=(win.half-X(win,cols)@b).groupby(win.team).agg(['sum','count'])
            eff=(res['sum']/(res['count']+K))
            e=te.team.map(eff).fillna(0).values
            if team_eff=='mob': e=e*te.mob.values
            pr=pr+e
        out.append(pd.Series(np.clip(pr,0,None),index=te.index))
    return pd.concat(out)
def rho(df,c): return float(np.nanmean([spearmanr(g[c],g.half)[0] for _,g in df.groupby('week') if len(g)>=8]))
def boot(x,n=2000,seed=0):
    rng=np.random.default_rng(seed); x=np.asarray(x); m=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(n)]
    return [round(float(np.percentile(m,2.5)),3),round(float(np.percentile(m,97.5)),3)]
rows=[]
for name,cols,te_ in [('B3_rb_mobileqb_flag',P['RB']+['x_mob'],None),('B4_rb_team_effect',P['RB'],'all'),('B5_rb_team_effect_mobileqb_only',P['RB'],'mob')]:
    g=[]; d={}
    for test,maxw in [(2025,18),(2026,11)]:
        pop=r[(r.qinact==0)&~((r.season==test)&(r.week>maxw))]
        b=predict(pop,test,P['RB'],'RB'); pr=predict(pop,test,cols,'RB',te_); h=pop.loc[pr.index]
        gain=(h.half-b).abs()-(h.half-pr).abs(); g.append(gain)
        d[test]=((h.half-b).abs().mean(),(h.half-pr).abs().mean(),rho(h.assign(p=pr),'p')-rho(h.assign(p=b),'p'))
    ci=boot(pd.concat(g))
    keep=d[2025][1]<d[2025][0] and d[2026][1]<d[2026][0] and d[2025][2]>=-.002 and d[2026][2]>=-.002 and ci[0]>0
    rows.append(dict(variant=name,pos='RB',mae25=f'{d[2025][0]:.3f}->{d[2025][1]:.3f}',drho25=round(d[2025][2],3),mae26=f'{d[2026][0]:.3f}->{d[2026][1]:.3f}',drho26=round(d[2026][2],3),pooled_gain_ci=ci,keep=keep))
D=pd.DataFrame(rows); print(D.to_string(index=False)); D.to_csv('exp_wk11_team_decision.csv',index=False)
print('mobile-QB team-weeks share', r.drop_duplicates(['season','week','team']).mob.mean().round(3))
print(r[(r.season==2026)&(r.week==11)].drop_duplicates('team').query('mob==1').team.tolist())
