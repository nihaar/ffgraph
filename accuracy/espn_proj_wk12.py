import json, pandas as pd
j=json.load(open('/workspace/wk12/espn_global_w12.json'))
POS={1:'QB',2:'RB',3:'WR',4:'TE',5:'K',16:'DST'}
rows=[]
for p in j['players']:
    pl=p['player']
    st=[s for s in pl.get('stats',[]) if s.get('scoringPeriodId')==12 and s.get('seasonId')==2026 and s.get('statSourceId')==1 and s.get('statSplitTypeId')==1]
    if not st: continue
    s=st[0]; ppr=s.get('appliedTotal',0.0); rec=s['stats'].get('53',0.0)
    rows.append(dict(espn_id=pl['id'],name=pl['fullName'],pos=POS.get(pl['defaultPositionId']),espn_proj_ppr=ppr,espn_proj_rec=rec,espn_proj=ppr-0.5*rec))
E=pd.DataFrame(rows)
pl=pd.read_parquet('/workspace/ffgraph/data/raw/players.parquet')
idc=[c for c in pl.columns if 'espn' in c][0]
m=pl[[idc,'gsis_id']].dropna(); m[idc]=pd.to_numeric(m[idc],errors='coerce')
E=E.merge(m.rename(columns={idc:'espn_id'}),on='espn_id',how='left')
E.to_csv('espn_proj_wk12.csv',index=False); print(len(E), E.gsis_id.notna().sum(), idc)
