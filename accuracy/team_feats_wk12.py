"""Walk-forward team-context features from nflverse pbp (2022-2026) for the Week-12 review experiments (adds PFR team yards-before-contact per non-QB carry, ybc).
Per team-game: sack rate allowed (sacks/dropbacks), QB rush share (QB carries incl. scrambles / team rushes),
non-QB rush success rate, defensive sack rate (sacks made / opp dropbacks). Trailing value for (season, week)
uses only prior-season + current-season weeks < week (decay .85 per game, last 12 games, prior season x0.6)."""
import pandas as pd, numpy as np, glob
R='/workspace/ffgraph/data/raw/'
pos=pd.read_parquet(R+'players.parquet',columns=['gsis_id','position']).dropna().drop_duplicates('gsis_id').set_index('gsis_id').position
rows=[]
for y in range(2022,2027):
    p=pd.read_parquet(R+f'play_by_play_{y}.parquet',columns=['season','week','season_type','posteam','defteam','qb_dropback','sack','rush_attempt','rusher_player_id','success','play_type','qb_scramble'])
    p=p[(p.season_type=='REG')&p.posteam.notna()]
    p['rpos']=p.rusher_player_id.map(pos)
    p['qbrush']=((p.rush_attempt==1)&(p.rpos=='QB'))|(p.qb_scramble==1)
    p['nqrush']=(p.rush_attempt==1)&(p.rpos!='QB')&(p.qb_scramble!=1)
    p['nqsucc']=p.nqrush&(p.success==1)
    g=p.groupby(['season','week','posteam']).agg(db=('qb_dropback','sum'),sk=('sack','sum'),qbr=('qbrush','sum'),nqr=('nqrush','sum'),nqs=('nqsucc','sum')).reset_index().rename(columns={'posteam':'team'})
    g['rush']=g.qbr+g.nqr
    dfn=p.groupby(['season','week','defteam']).agg(odb=('qb_dropback','sum'),dsk=('sack','sum')).reset_index().rename(columns={'defteam':'team'})
    rows.append(g.merge(dfn,on=['season','week','team']))
G=pd.concat(rows,ignore_index=True)
# PFR advanced rushing: team YBC on non-QB carries (OL run-blocking proxy)
pf=pd.concat([pd.read_parquet(f'/workspace/accuracy/dl_pfr/rush_{y}.parquet') for y in range(2022,2027)])
pf=pf[pf.game_type=='REG']
qbn=set(pd.read_parquet(R+'players.parquet',columns=['display_name','position']).query("position=='QB'").display_name)
pf=pf[~pf.pfr_player_name.isin(qbn)]
yb=pf.groupby(['season','week','team']).agg(ybc=('rushing_yards_before_contact','sum'),ybc_car=('carries','sum')).reset_index()
G=G.merge(yb,on=['season','week','team'],how='left').fillna({'ybc':0,'ybc_car':0})
G.loc[G.team=='LA','team']='LA'
out=[]
for s in range(2023,2027):
    for w in range(1,19):
        h=G[((G.season==s)&(G.week<w))|(G.season==s-1)].sort_values(['team','season','week']).copy()
        h=h.groupby('team').tail(12)
        h['wt']=0.85**h.groupby('team').cumcount(ascending=False); h.loc[h.season<s,'wt']*=0.6
        f=lambda num,den: (h.wt*h[num]).groupby(h.team).sum()/(h.wt*h[den]).groupby(h.team).sum()
        t=pd.DataFrame(dict(sackr=f('sk','db'),qbrsh=f('qbr','rush'),nqsr=f('nqs','nqr'),dsackr=f('dsk','odb'),ybcpc=f('ybc','ybc_car')))
        t['season']=s; t['week']=w; out.append(t.reset_index())
T=pd.concat(out,ignore_index=True)
T.to_parquet('team_feats_wk12.parquet'); print(T.describe().round(3))
