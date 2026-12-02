"""Score a frozen pre-game snapshot: python3 eval_snapshot.py <week>.
Reads snapshots/weekWW_projections.csv, fills actual half-PPR / played from ffgraph data/proc/ptg.parquet
(nflverse stats: fantasy_points + 0.5*rec; K = ESPN-standard FG/PAT), Friday FP ECR from the DynastyProcess
archive (rank->points map fit on 2025 + 2026 weeks < W only), saved FP pages, ESPN projections espn_proj_wk<W>.csv."""
import sys, os, json, re
sys.path.insert(0,'/workspace/accuracy'); sys.path.insert(0,'/workspace/ffgraph')
import pandas as pd, numpy as np
from scipy.stats import spearmanr
from ecr import ecr, ecr_map, ecr_pts
from ffgraph.names import norm
W=int(sys.argv[1])
P=pd.read_csv(f'/workspace/accuracy/snapshots/week{W:02d}_projections.csv' if os.path.exists(f'/workspace/accuracy/snapshots/week{W:02d}_projections.csv') else f'/workspace/accuracy/snapshots/week{W}_projections.csv')
P=P[P.pos.isin(['QB','RB','WR','TE','K'])].copy()
P=P.drop(columns=['half','played','active'],errors='ignore')
d=pd.read_parquet('/workspace/ffgraph/data/proc/ptg.parquet'); d['nk']=d.name.map(norm)
A=d[(d.season==2026)&(d.week==W)][['gsis_id','half','played','active','off_pct','off_snaps','carries','targets','receptions']].rename(columns={'carries':'act_car','targets':'act_tgt','receptions':'act_rec','off_pct':'act_off_pct','off_snaps':'act_off_snaps'})
A=A.sort_values('played',ascending=False).drop_duplicates('gsis_id')
P=P.drop(columns=[c for c in ['off_pct','off_snaps'] if c in P],errors='ignore').merge(A,on='gsis_id',how='left')
P['played']=P.played.fillna(False).astype(bool); P['half']=P.half.fillna(0.0)
P['nk']=P.name.map(norm)
E=pd.concat([ecr(2025),ecr(2026)])
tr=E.merge(d[['season','week','nk','team','half','active']],on=['season','week','nk','team'])
tr=tr[tr.active & ~((tr.season==2026)&(tr.week>=W))]
mp=ecr_map(tr)
eW=E[(E.season==2026)&(E.week==W)].copy(); eW['ecr_pts']=ecr_pts(eW,mp)
eW['ecr_posrank']=eW.groupby('pos').ecr.rank(method='first')
P=P.merge(eW[['nk','team','pos','ecr','ecr_posrank','ecr_pts']],on=['nk','team','pos'],how='left')
def fp(path):
    s=open(path).read(); m=re.search(r'var ecrData = (\{.*?\});',s); return json.loads(m.group(1)) if m else {'players':[]}
rows=[]
for pos in ['qb','rb','wr','te','k']:
    f=f'/workspace/wk{W}/fp/fp{W}_{pos}.html'
    if not os.path.exists(f): continue
    for p in fp(f)['players']:
        rows.append(dict(nk=norm(p['player_name']),pos=pos.upper(),fp_saved_rank=p.get('pos_rank') or p.get('rank_ecr'),fp_r2p=p.get('r2p_pts')))
F=pd.DataFrame(rows,columns=['nk','pos','fp_saved_rank','fp_r2p']).drop_duplicates(['nk','pos'])
P=P.merge(F,on=['nk','pos'],how='left')
es=pd.read_csv(f'/workspace/accuracy/espn_proj_wk{W}.csv',dtype={'gsis_id':str})[['gsis_id','espn_proj']].dropna().drop_duplicates('gsis_id')
P=P.merge(es,on='gsis_id',how='left')
P.to_csv(f'week{W}_eval_rows_raw.csv',index=False)
out=[]
pop=P[P.adj.notna() & P.ecr.notna() & P.played].copy()
for pos,g in list(pop.groupby('pos'))+[('ALL',pop)]:
    r=dict(pos=pos,n=len(g))
    for c,lab in [('adj','ffgraph'),('base_raw','raw_trailing'),('ecr_pts','FP_ECR_fri'),('espn_proj','ESPN_final')]:
        gg=g.dropna(subset=[c]); e=gg[c]-gg.half
        r[f'{lab}_mae']=round(e.abs().mean(),2); r[f'{lab}_bias']=round(e.mean(),2)
        if pos!='ALL': r[f'{lab}_rho']=round(spearmanr(gg[c],gg.half)[0],3)
    r['espn_n']=int(g.espn_proj.notna().sum())
    out.append(r)
T=pd.DataFrame(out); print(T.T.to_string()); T.to_csv(f'week{W}_accuracy_by_pos.csv',index=False)
pe=pop.dropna(subset=['espn_proj'])
print('\nESPN-matched subset n=',len(pe),' (ffgraph / ECR / ESPN MAE)')
for pos,g in list(pe.groupby('pos'))+[('ALL',pe)]:
    print(pos,len(g),*[round((g[c]-g.half).abs().mean(),2) for c in ['adj','ecr_pts','espn_proj']])
lim={'QB':24,'RB':36,'WR':48,'TE':18,'K':12}
st=pop[pop.apply(lambda r: r.ecr_posrank<=lim[r.pos],axis=1)]
print('\nstarter tier n=',len(st)); 
for c in ['adj','ecr_pts','espn_proj']:
    g=st.dropna(subset=[c]); print(c, len(g), round((g[c]-g.half).abs().mean(),2), round((g[c]-g.half).mean(),2))
