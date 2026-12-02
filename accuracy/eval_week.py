"""Weekly accuracy check: python3 eval_week.py <week>. Needs out/weekWW_2026_projections.csv (run ffgraph.week first),
the refreshed nflverse data in ffgraph/data/raw, and db_fpecr.parquet (Friday FantasyPros ECR). ESPN projections optional
(espn_proj_wk<W>.csv with gsis_id, espn_proj in half-PPR)."""
import sys; sys.path.insert(0,'/workspace/accuracy'); sys.path.insert(0,'/workspace/ffgraph')
import pandas as pd, numpy as np, json, re
from scipy.stats import spearmanr
from ecr import ecr, ecr_map, ecr_pts
from ffgraph.names import norm
pd.set_option('display.width',250)
import os
W=int(sys.argv[1]) if len(sys.argv)>1 else 10
P=pd.read_csv(f'/workspace/ffgraph/out/week{W:02d}_2026_projections.csv')
P=P[P.pos.isin(['QB','RB','WR','TE','K'])].copy()
P['nk']=P.name.map(norm)
# ECR (Friday 11/13 scrape) + map fit on 2025 + 2026 wk<10
d=pd.read_parquet('/workspace/ffgraph/data/proc/ptg.parquet')
d['nk']=d.name.map(norm)
E=pd.concat([ecr(2025),ecr(2026)])
tr=E.merge(d[['season','week','nk','team','half','active']],on=['season','week','nk','team'])
tr=tr[tr.active & ~((tr.season==2026)&(tr.week>=W))]
mp=ecr_map(tr)
e10=E[(E.season==2026)&(E.week==W)].copy(); e10['ecr_pts']=ecr_pts(e10,mp)
e10['ecr_posrank']=e10.groupby('pos').ecr.rank(method='first')
P=P.merge(e10[['nk','team','pos','ecr','ecr_posrank','ecr_pts']],on=['nk','team','pos'],how='left')
# saved FP pages r2p (Nov 9 / WR Nov 12)
def fp(path):
    s=open(path).read(); return json.loads(re.search(r'var ecrData = (\{.*?\});',s).group(1))
rows=[]
FPDIR=f'/workspace/wk{W}/'
for pos,f in [('QB','fp_week_qb.html'),('RB','fp_week_rb.html'),('WR','fp_week_wr_1111.html'),('TE','fp_week_te.html'),('K','fp_week_k.html')]:
    if not os.path.exists(FPDIR+f): f=f.replace('_1111','')
    if not os.path.exists(FPDIR+f): continue
    for p in fp(FPDIR+f)['players']:
        rows.append(dict(nk=norm(p['player_name']),pos=pos,fp_saved_rank=p.get('pos_rank') or p.get('rank_ecr'),fp_r2p=p.get('r2p_pts')))
F=pd.DataFrame(rows,columns=['nk','pos','fp_saved_rank','fp_r2p']).drop_duplicates(['nk','pos'])
P=P.merge(F,on=['nk','pos'],how='left')
ef=f'espn_proj_wk{W}.csv' if os.path.exists(f'espn_proj_wk{W}.csv') else ('espn_proj_wk10_1109.csv' if W==10 else None)
es=pd.read_csv(ef) if ef else pd.DataFrame(columns=['gsis_id','espn_proj'])
es=es[['gsis_id','espn_proj']].dropna().drop_duplicates('gsis_id')
P=P.merge(es,on='gsis_id',how='left')
P.to_csv(f'week{W}_eval_rows_raw.csv',index=False)
def met(g,c):
    x=g.dropna(subset=[c]); err=x[c]-x.half
    return len(x), err.abs().mean(), err.mean()
out=[]
# common population: has ffgraph adj, ECR, and the game was played; exclude ffgraph-OUT players (they are not ranked by ECR either)
pop=P[P.adj.notna() & P.ecr.notna() & P.played].copy()
for pos,g in list(pop.groupby('pos'))+[('ALL',pop)]:
    r=dict(pos=pos,n=len(g))
    for c,lab in [('adj','ffgraph'),('base_raw','raw_trailing'),('ecr_pts','FP_ECR_fri'),('espn_proj','ESPN_mon')]:
        gg=g.dropna(subset=[c]); e=gg[c]-gg.half
        r[f'{lab}_mae']=round(e.abs().mean(),2); r[f'{lab}_bias']=round(e.mean(),2)
        if pos!='ALL': r[f'{lab}_rho']=round(spearmanr(gg[c],gg.half)[0],3)
    r['espn_n']=g.espn_proj.notna().sum()
    out.append(r)
T=pd.DataFrame(out); print(T.T.to_string()); T.to_csv(f'week{W}_accuracy_by_pos.csv',index=False)
# same-population ESPN comparison
pe=pop.dropna(subset=['espn_proj'])
print('\nESPN-matched subset n=',len(pe))
for pos,g in list(pe.groupby('pos'))+[('ALL',pe)]:
    print(pos,len(g),*[round((g[c]-g.half).abs().mean(),2) for c in ['adj','ecr_pts','espn_proj']])
