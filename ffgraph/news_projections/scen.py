"""Bye-team / ROS scenario: apply ffgraph production edge weights (ridge betas) to a team whose teammates are out, for named beneficiaries.
Uses raw trailing baseline (not calibrated) -- ROS/bye teams are outside week.run's current-week frame."""
import sys, os, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, numpy as np
from ffgraph import model, resid, data
R=pd.read_parquet(os.path.join(data.PROC,'roles.parquet'))
import glob
_B=sorted(glob.glob(os.path.join(data.ROOT,'out','edge_betas_2026_w*.csv')))  # produced by ffgraph.week
BETA=pd.read_csv([b for b in _B if 'v2' not in b][-1]).set_index('feat')
def scen(team, out_names, bens, W=11, season=2026, force_role=None):
    hist=R[(R.season<season)|((R.season==season)&(R.week<W))]
    pairs,pri=model.fit_edges(hist); base,bg=model.baseline(hist,season=season)
    last=hist[(hist.season==season)&(hist.team==team)].week.max()
    cur=R[(R.season==season)&(R.week==last)&(R.team==team)].copy()
    cur=cur.merge(base,left_on='gsis_id',right_index=True,how='left')
    prim=model.primary_roles(hist,cur)
    outs=set(cur[cur.name.isin(out_names)].gsis_id)
    cur['role0']=cur.role
    for gid in outs|set(cur[cur.name.isin(bens)].gsis_id):
        if pd.isna(cur.loc[cur.gsis_id==gid,'role'].iloc[0]) and prim.get(gid) is not None:
            cur.loc[cur.gsis_id==gid,'role']=prim.get(gid)
    if force_role:
        for n,rl in force_role.items(): cur.loc[cur.name==n,'role']=rl
    sk=cur[cur.pos.isin(['QB','RB','WR','TE']) & (cur.base.notna()|cur.role.notna())]
    raw,recs=model.adjust(sk,outs,pairs,pri,hist,bg)
    adj=resid.apply(sk,recs,BETA)
    adj=adj[~adj.gsis_id.isin(outs)]
    adj['raw_split_adj']=raw.set_index('gsis_id').adj.reindex(adj.gsis_id).values
    adj['mult_prod']=adj.adj/adj.base
    adj['mult_raw']=adj.raw_split_adj/adj.base
    return adj.sort_values('adj',ascending=False)[['name','pos','role','base','adj','mult_prod','raw_split_adj','mult_raw','drivers']], recs
if __name__=='__main__':
    pd.set_option('display.width',220,'display.max_colwidth',80)
    a,r=scen('LA',['Puka Nacua'],['Davante Adams'])
    print(a.head(10).round(2).to_string()); print(r[r.B_name.isin(['Davante Adams'])].round(3).to_string())
    a,r=scen('LA',['Puka Nacua'],['Davante Adams'],W=10)
    print('asof W=10'); print(a.head(6).round(2).to_string())
