"""Week-12 candidate E1: promoted-starter QB seeding (proposal from news_projections/proposed_changes.md 11/25).
starter(w) = passer on the team's first QB dropback (pbp) = the QB who started (known pre-game from depth chart/news
in production; avoids crediting mid-game relievers). new_starter = started week w but was not the starter in
any of the team's last 2 games. seed = career starts mean half (all prior starts since 2022, strictly before w), shrunk
with k=3 toward 14.0. Feature x_seed = new_starter * (seed - base). Same walk-forward A/B rule as exp_wk12.py."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr

import sys; sys.path.insert(0,'/workspace/ffgraph'); sys.path.insert(0,'/workspace/accuracy')
from ffgraph import calib
r=pd.read_parquet('exp_wk12_rows_feat.parquet')
d=pd.read_parquet('/workspace/ffgraph/data/proc/ptg.parquet')
# starter = passer on the team's first QB dropback of the game (pbp), i.e. the QB who took the field first
fs=[]
for y in range(2022,2027):
    p=pd.read_parquet(f'/workspace/ffgraph/data/raw/play_by_play_{y}.parquet',columns=['season','week','season_type','posteam','qb_dropback','passer_player_id','play_id','game_id'])
    p=p[(p.season_type=='REG')&(p.qb_dropback==1)&p.passer_player_id.notna()].sort_values(['game_id','play_id'])
    fs.append(p.drop_duplicates(['game_id','posteam'])[['season','week','posteam','passer_player_id']])
fs=pd.concat(fs).rename(columns={'posteam':'team','passer_player_id':'gsis_id'})
st=fs.merge(d[['season','week','gsis_id','half']],on=['season','week','gsis_id'],how='left').rename(columns={'gsis_id':'starter','half':'st_half'})
st['ord']=st.season*100+st.week
r['ord']=r.season*100+r.week
Q=r[r.pos=='QB'].copy()
Q=Q.merge(st[['season','week','team','starter']],on=['season','week','team'],how='left')
Q['started']=(Q.starter==Q.gsis_id)
tg=st.sort_values('ord')
def prev_starters(team,o,k=2): 
    t=tg[(tg.team==team)&(tg.ord<o)].tail(k); return set(t.starter)
Q['new_starter']=[bool(s) and (g not in prev_starters(t,o)) for s,g,t,o in zip(Q.started,Q.gsis_id,Q.team,Q.ord)]
def seed(g,o):
    h=st[(st.starter==g)&(st.ord<o)]; n=len(h); m=h.st_half.mean() if n else 0.0
    return (n*m+3*14.0)/(n+3)
Q['seed']=[seed(g,o) if ns else np.nan for g,o,ns in zip(Q.gsis_id,Q.ord,Q.new_starter)]
Q['x_seed']=np.where(Q.new_starter,Q.seed-Q.base,0.0)
Q['ns']=Q.new_starter.astype(float)
print('new-starter rows by season', Q[Q.new_starter].groupby('season').size().to_dict())
r=r.merge(Q[['season','week','gsis_id','x_seed','ns']],on=['season','week','gsis_id'],how='left').fillna({'x_seed':0,'ns':0})
P=calib.FEATS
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
rows=[]
for name,cols in [('E1_qb_newstarter_seed',P['QB']+['x_seed']),('E2_qb_newstarter_seed_flag',P['QB']+['x_seed','ns'])]:
    g=[]; dd={}
    for test,maxw in [(2025,18),(2026,12)]:
        pop=r[~((r.season==test)&(r.week>maxw))]
        b=predict(pop,test,P['QB'],'QB'); pr=predict(pop,test,cols,'QB'); h=pop.loc[pr.index].half
        gain=(h-b).abs()-(h-pr).abs(); g.append(gain)
        te=pop.loc[pr.index]; nsm=te.ns==1
        dd[test]=(round((h-b).abs().mean(),3),round((h-pr).abs().mean(),3),round(rho(te.assign(p=pr),'p')-rho(te.assign(p=b),'p'),3),
                  int(nsm.sum()),round((h-b)[nsm].abs().mean(),2),round((h-pr)[nsm].abs().mean(),2))
    ci=boot(pd.concat(g))
    keep=(dd[2025][1]<dd[2025][0])&(dd[2026][1]<dd[2026][0])&(dd[2025][2]>=-0.002)&(dd[2026][2]>=-0.002)&(ci[0]>0)
    rows.append(dict(variant=name,pos='QB',mae25=f'{dd[2025][0]}->{dd[2025][1]}',drho25=dd[2025][2],mae26=f'{dd[2026][0]}->{dd[2026][1]}',drho26=dd[2026][2],
        affected25=f'n={dd[2025][3]} {dd[2025][4]}->{dd[2025][5]}',affected26=f'n={dd[2026][3]} {dd[2026][4]}->{dd[2026][5]}',pooled_gain_ci=ci,keep=keep))
D=pd.DataFrame(rows); pd.set_option('display.width',250); print(D.to_string(index=False)); D.to_csv('exp_wk12_qbchange_decision.csv',index=False)
