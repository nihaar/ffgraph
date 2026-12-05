"""With/without splits from player-team-game table (2022-2026). A absent = rostered on team that week but inactive (0 snaps/touches)."""
import pandas as pd, numpy as np, os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d=pd.read_parquet(f'{ROOT}/data/proc/ptg.parquet')
def ww(team, A, seasons=range(2022,2027), minp=1, tmap=None, B=None, qb=None):
    t=d[(d.team==team)&d.season.isin(list(seasons))]
    a=t[t.name==A][['season','week','active']].rename(columns={'active':'A_act'})
    if qb:  # restrict to games where this QB was active
        q=t[(t.name==qb)&t.active][['season','week']]
        a=a.merge(q,on=['season','week'])
    if not len(a): return pd.DataFrame()
    t=t.merge(a,on=['season','week'])
    t=t[t.name!=A]
    # only count B in games where B active (production when playing)
    t=t[t.active]
    rows=[]
    for (nm,pos),g in t.groupby(['name','pos']):
        if B and nm not in B: continue
        w=g[g.A_act]; o=g[~g.A_act]
        if len(o)<minp or len(w)<1: continue
        rows.append(dict(player=nm,pos=pos,n_with=len(w),n_without=len(o),pts_with=w.half.mean(),pts_without=o.half.mean(),
                         tgt_with=w.targets.mean(),tgt_without=o.targets.mean(),car_with=w.carries.mean(),car_without=o.carries.mean(),
                         seasons=sorted(set(o.season))))
    r=pd.DataFrame(rows)
    if len(r): r['delta']=r.pts_without-r.pts_with; r['pct']=r.delta/r.pts_with.replace(0,np.nan)
    if not len(r): return r
    return r.sort_values('pts_without',ascending=False)
if __name__=='__main__':
    pd.set_option('display.width',250)
    print(ww(sys.argv[1],sys.argv[2]).round(2).to_string())
