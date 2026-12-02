"""ESPN stored (final pre-kickoff) projections for 2026 weeks 1-12, half-PPR = PPR applied total - 0.5*proj rec."""
import json, pandas as pd
pl=pd.read_parquet('/workspace/ffgraph/data/raw/players.parquet')[['espn_id','gsis_id']].dropna()
pl['espn_id']=pd.to_numeric(pl.espn_id,errors='coerce')
rows=[]
for w in range(1,13):
    j=json.load(open(f'/workspace/wk12/espn_season/espn_w{w}.json'))
    for p in j['players']:
        for s in p['player'].get('stats',[]):
            if s.get('scoringPeriodId')==w and s.get('seasonId')==2026 and s.get('statSourceId')==1 and s.get('statSplitTypeId')==1:
                rec=s['stats'].get('53',0.0); rows.append(dict(week=w,espn_id=p['player']['id'],espn_proj=s.get('appliedTotal',0)-0.5*rec))
E=pd.DataFrame(rows).merge(pl,on='espn_id',how='left').dropna(subset=['gsis_id']).drop_duplicates(['week','gsis_id'])
E.to_csv('espn_proj_2026_wk1_12.csv',index=False); print(E.groupby('week').size().to_dict())
