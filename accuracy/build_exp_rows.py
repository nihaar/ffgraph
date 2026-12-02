"""Experiment rows for Week-10 post-mortem candidate improvements (walk-forward, no leakage).
Population = production calib population (active QB/RB/WR/TE) PLUS players listed Questionable on the final
injury report who ended up inactive (half=0), flagged qinact=1 so tests can include/exclude them."""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,'/workspace/ffgraph')
from ffgraph import data, model, calib
d,_=data.build()
imp=calib.implied_totals()
POS=["QB","RB","WR","TE"]
inj=pd.concat([pd.read_parquet(f'{data.RAW}/injuries_{y}.parquet') for y in (2022,2023,2024,2025,2026)])
inj=inj[inj.game_type=='REG'] if 'game_type' in inj else inj
inj=inj.drop_duplicates(['season','week','gsis_id'],keep='last')[['season','week','gsis_id','report_status','practice_status']]
d=d.merge(inj,on=['season','week','gsis_id'],how='left')
def partial_flag(hist):
    a=hist[hist.active].sort_values(['gsis_id','season','week'])
    a=a.groupby('gsis_id').tail(8)
    med=a.groupby('gsis_id').off_pct.transform('median')
    bad=a.index[(a.off_pct.fillna(0)<0.5*med)&(med>=0.3)]
    return bad
out=[]
for s in (2023,2024,2025,2026):
    for w in range(1,19):
        hist=d[((d.season==s)&(d.week<w))|(d.season==s-1)]
        cur=d[(d.season==s)&(d.week==w)&d.pos.isin(POS)]
        q=(cur.report_status=='Questionable')
        cur=cur[cur.active|(q&~cur.active)]
        if len(cur)==0: continue
        b,_=model.baseline(hist,season=s)
        t=cur[['season','week','team','gsis_id','name','pos','half','active','report_status','practice_status']].merge(b,left_on='gsis_id',right_index=True)
        t=calib.add_features(t,hist,s,w,imp)
        # filtered (injury-shortened games removed) baseline + volume
        bad=partial_flag(hist); h2=hist.copy(); h2.loc[bad,'active']=False
        b2,_=model.baseline(h2,season=s)
        v2=calib.trailing(h2,set(t.gsis_id),s)
        t=t.merge(b2.rename(columns={'base':'base_f','n_games':'n_games_f'}),left_on='gsis_id',right_index=True,how='left')
        t=t.merge(v2.add_suffix('_f'),left_on='gsis_id',right_index=True,how='left')
        # recent role: snap share / opportunity share over last 3 active games (any season), unweighted
        a=hist[hist.active&hist.gsis_id.isin(set(t.gsis_id))].sort_values(['gsis_id','season','week']).groupby('gsis_id').tail(3)
        r3=a.groupby('gsis_id').agg(snap3=('off_pct','mean'),car3=('carries','mean'),tgt3=('targets','mean'),team3=('team','last'))
        t=t.merge(r3,left_on='gsis_id',right_index=True,how='left')
        out.append(t)
    print(s,flush=True)
r=pd.concat(out,ignore_index=True)
r['half']=r.half.fillna(0); r.loc[~r.active,'half']=0.0
r['qinact']=(~r.active).astype(int)
r.to_parquet('/workspace/accuracy/exp_rows.parquet')
print(r.shape, r.qinact.sum())
