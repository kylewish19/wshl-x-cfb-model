import sys, json, argparse
sys.path.insert(0,'/home/claude/work/src/scripts')
import pandas as pd, pathlib
from wshlx_football.cfb_backfill import cutoff_team_gamelogs
CUT='2026-12-30T12:00:00Z'
root=pathlib.Path('/home/claude/work/games_out'); st=root/'filtered'; cov={}
for y in range(2014,2027):
    g=pd.read_parquet(f'/home/claude/work/raw/adv_team_gamelog/{y}.parquet'); f=cutoff_team_gamelogs(g,CUT)
    cov[y]={'raw_games':int(g.game_id.nunique()),'kept_games':int(f.game_id.nunique())}
    for d in ('adv_team_gamelog','adv_turnover','adv_situational','adv_defensive','power_index'):
        x=f if d=='adv_team_gamelog' else pd.read_parquet(f'/home/claude/work/raw/{d}/{y}.parquet')
        if d!='adv_team_gamelog': x=x[pd.to_numeric(x.game_id).isin(f.game_id)]
        (st/d).mkdir(parents=True,exist_ok=True); x.to_parquet(st/d/f'{y}.parquet',index=False)
json.dump(cov,open(root/'coverage.json','w'),indent=1); print(cov,flush=True)
from train_cfb_markets import train
train(argparse.Namespace(start=2014,end=2026,raw_dir=str(st),processed_dir=str(root/'processed'),model_dir=str(root/'models'),report=str(root/'training_report.json'),seed=1908,splits=5))
