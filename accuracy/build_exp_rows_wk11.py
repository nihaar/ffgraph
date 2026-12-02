"""Week-11 post-mortem experiment rows (walk-forward, no leakage). Same population as build_exp_rows.py
(active QB/RB/WR/TE + Questionable-but-inactive flagged qinact=1), weeks through 2026 wk11, plus new trailing
features with model.baseline weights: snapc_b (raw offensive snap COUNT), tsh_b (target share of team targets),
csh_b (carry share of team carries); last-3 raw snap count snapc3."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,'/workspace/ffgraph')
from ffgraph import data, model, calib
d,_=data.build()
imp=calib.implied_totals()
POS=["QB","RB","WR","TE"]
inj=pd.concat([pd.read_parquet(f'{data.RAW}/injuries_{y}.parquet') for y in (2022,2023,2024,2025,2026)])
inj=inj[inj.game_type=='REG'] if 'game_type' in inj else inj
inj=inj.drop_duplicates(['season','week','gsis_id'],keep='last')[['season','week','gsis_id','report_status','practice_status']]
d=d.merge(inj,on=['season','week','gsis_id'],how='left')
sk=d[d.pos.isin(POS)&d.active]
tt=sk.groupby(['season','week','team'])[['targets','carries']].sum().rename(columns={'targets':'tm_tgt','carries':'tm_car'})
d=d.merge(tt,left_on=['season','week','team'],right_index=True,how='left')
d['tsh']=d.targets.fillna(0)/d.tm_tgt.replace(0,np.nan); d['csh']=d.carries.fillna(0)/d.tm_car.replace(0,np.nan)
def trail2(hist, ids, season, n=8, decay=0.85, prior_season_w=0.6):
    a=hist[hist.active & hist.gsis_id.isin(ids)].sort_values(["gsis_id","season","week"])
    a=a.groupby("gsis_id").tail(n).copy()
    a["w"]=decay ** a.groupby("gsis_id").cumcount(ascending=False)
    a.loc[a.season<season,"w"]*=prior_season_w
    for c in ["off_snaps","tsh","csh"]: a["w_"+c]=a.w*a[c].fillna(0)
    g=a.groupby("gsis_id")[["w","w_off_snaps","w_tsh","w_csh"]].sum()
    return pd.DataFrame(dict(snapc_b=g.w_off_snaps/g.w,tsh_b=g.w_tsh/g.w,csh_b=g.w_csh/g.w))
out=[]
for s in (2023,2024,2025,2026):
    for w in range(1,19):
        if s==2026 and w>11: break
        hist=d[((d.season==s)&(d.week<w))|(d.season==s-1)]
        cur=d[(d.season==s)&(d.week==w)&d.pos.isin(POS)]
        q=(cur.report_status=='Questionable')
        cur=cur[cur.active|(q&~cur.active)]
        if len(cur)==0: continue
        b,_=model.baseline(hist,season=s)
        t=cur[['season','week','team','opp','gsis_id','name','pos','half','active','report_status','practice_status']].merge(b,left_on='gsis_id',right_index=True)
        t=calib.add_features(t,hist,s,w,imp)
        t=t.merge(trail2(hist,set(t.gsis_id),s),left_on='gsis_id',right_index=True,how='left')
        a=hist[hist.active&hist.gsis_id.isin(set(t.gsis_id))].sort_values(['gsis_id','season','week']).groupby('gsis_id').tail(3)
        r3=a.groupby('gsis_id').agg(snap3=('off_pct','mean'),snapc3=('off_snaps','mean'),car3=('carries','mean'),tgt3=('targets','mean'),team3=('team','last'))
        t=t.merge(r3,left_on='gsis_id',right_index=True,how='left')
        out.append(t)
    print(s,flush=True)
r=pd.concat(out,ignore_index=True)
r['half']=r.half.fillna(0); r.loc[~r.active,'half']=0.0
r['qinact']=(~r.active).astype(int)
r.to_parquet('/workspace/accuracy/exp_rows_wk11.parquet')
print(r.shape, r.qinact.sum())
