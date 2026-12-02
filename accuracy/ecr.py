import sys, pandas as pd, numpy as np
sys.path.insert(0,'/workspace/ffgraph')
from ffgraph.names import norm, FP_TEAM
START={2023:'2023-09-07',2024:'2024-09-05',2025:'2025-09-04',2026:'2026-09-10'}
def ecr(season, path='/workspace/ffgraph/data/raw/db_fpecr.parquet'):
    e=pd.read_parquet(path,columns=['page_type','player','pos','team','ecr','ecr_type','scrape_date'])
    e=e[(e.ecr_type=='wp')&e.page_type.isin(['weekly-qb','weekly-rb','weekly-wr','weekly-te','weekly-k'])]
    e['sd']=pd.to_datetime(e.scrape_date); st=pd.Timestamp(START[season])
    e=e[(e.sd>st)&(e.sd<pd.Timestamp(f'{season+1}-01-15'))].copy()
    e['week']=((e.sd-st).dt.days//7+1).astype(int)
    e['team']=e.team.replace(FP_TEAM); e['nk']=e.player.map(norm)
    e['pos']=e.page_type.str.replace('weekly-','').str.upper(); e['season']=season
    return e[['season','week','nk','team','pos','ecr']].drop_duplicates(['season','week','nk','team','pos'])
def ecr_map(train):
    """train: rows with pos, ecr, half -> {pos: poly coeffs on log ecr} (quadratic)"""
    return {p:np.polyfit(np.log(g.ecr),g.half,2) for p,g in train.groupby('pos')}
def ecr_pts(df, mp):
    return np.array([np.polyval(mp[p],np.log(e)) if p in mp else np.nan for p,e in zip(df.pos,df.ecr)])
