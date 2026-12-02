import pandas as pd, numpy as np
p=pd.read_parquet('/workspace/ffgraph/data/raw/play_by_play_2026.parquet')
def dst(team, wk):
    g=p[(p.week==wk)&((p.home_team==team)|(p.away_team==team))]
    if g.empty: return None
    opp=g.away_team.iloc[0] if g.home_team.iloc[0]==team else g.home_team.iloc[0]
    o=g[g.posteam==opp]
    sacks=o.sack.fillna(0).sum(); ints=o.interception.fillna(0).sum()
    fr=((o.fumble_lost==1)).sum()
    tds=((g.td_team==team)&(g.posteam!=team)&(g.touchdown==1)).sum()  # def TDs (posteam opp) 
    sts=((g.td_team==team)&(g.special_teams_play==1)&(g.posteam!=team)).sum()
    saf=(o.safety.fillna(0)==1).sum()
    blk=((g.posteam==opp)&((g.field_goal_result=='blocked')|(g.punt_blocked==1)|(g.extra_point_result=='blocked'))).sum()
    score=g.total_away_score.max() if g.away_team.iloc[0]==opp else g.total_home_score.max()
    # points allowed excluding opp return TDs vs our offense (approx: subtract 6+PAT? keep simple: subtract 6 per opp def/ST TD)
    oppdtd=((g.td_team==opp)&(g.posteam==team)).sum()
    pa=score-7*oppdtd
    ya=o[o.play_type.isin(['pass','run'])].yards_gained.fillna(0).sum()
    def tier(x,t):
        for lim,v in t:
            if x<=lim: return v
    pts=sacks+2*ints+2*fr+6*tds+2*saf+2*blk
    pts+=tier(pa,[(0,5),(6,4),(13,3),(17,1),(27,0),(34,-1),(45,-3),(1e9,-5)])
    pts+=tier(ya,[(99,5),(199,3),(299,2),(349,0),(399,-1),(449,-3),(499,-5),(549,-6),(1e9,-7)])
    return dict(team=team,opp=opp,PA=score,PA_adj=pa,YA=ya,sacks=sacks,INT=ints,FR=fr,TD=tds,saf=saf,blk=blk,pts=pts)
import sys; W=int(sys.argv[1]) if len(sys.argv)>1 else 12; rows=[dst(t,W) for t in sorted(set(p[p.week==W].home_team)|set(p[p.week==W].away_team))]
D=pd.DataFrame([r for r in rows if r]).sort_values('pts',ascending=False); print(D.to_string()); D.to_csv(f'week{W}_dst_approx.csv',index=False)
