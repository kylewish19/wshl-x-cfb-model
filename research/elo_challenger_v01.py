"""Standalone score-only Elo challenger; retrospective and never a production promotion."""
import argparse, json, heapq
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from wshlx_football.cfb_backfill import cutoff_team_gamelogs
from wshlx_football.ingest.sportsdataverse import ingest_sportsdataverse_cfb

GRIDS=np.array([-28.5,-14.5,-7.5,-3.5,0.,3.5,7.5,14.5,28.5])
# Prespecified grid, selected on 2018-2024 only.
CONFIGS=[(55,32,.70,7),(55,24,.70,0),(55,48,.70,10),(80,32,.65,7),(35,32,.85,7)]
def game_table(raw,cutoff):
    chunks=[]
    for season in range(2014,2027):
        f=cutoff_team_gamelogs(pd.read_parquet(raw/"adv_team_gamelog"/f"{season}.parquet"),cutoff)
        f=f.assign(event_date=pd.to_datetime(f.start_date,utc=True))
        h=f.loc[f.is_home.astype(bool),["game_id","season","event_date","team_id","neutral_site","points_for"]].rename(columns={"team_id":"home_id","points_for":"home_score"})
        a=f.loc[~f.is_home.astype(bool),["game_id","team_id","points_for"]].rename(columns={"team_id":"away_id","points_for":"away_score"})
        chunks.append(h.merge(a,on="game_id",validate="one_to_one"))
    g=pd.concat(chunks,ignore_index=True).sort_values(["event_date","game_id"],kind="stable").reset_index(drop=True)
    assert g.game_id.is_unique and g.neutral_site.notna().all()
    assert (g.home_id!=g.away_id).all()
    g["margin"]=g.home_score-g.away_score
    assert g.loc[g.season==2026,"game_id"].nunique()==838
    return g

def replay(g,cfg):
    venue,k,carry,soft=cfg
    rating={}; last={}; pending=[]; result=[]; seq=0
    # Delayed updates, applied only at least 24h after kickoff. Not authoritative final timestamps.
    for row in g.itertuples(index=False):
        now=row.event_date.value
        while pending and pending[0][0]<=now:
            _,_,h,a,delta,season=heapq.heappop(pending)
            assert last[h]==season and last[a]==season
            rating[h]+=delta; rating[a]-=delta
        h,a=int(row.home_id),int(row.away_id)
        season=int(row.season)
        for t in (h,a):
            if t not in rating: rating[t]=1500.
            elif last[t]!=season:
                gap=max(1,season-last[t]); rating[t]=1500+(rating[t]-1500)*carry**gap
            last[t]=season
        d=rating[h]-rating[a]+(0 if row.neutral_site else venue)
        p=1/(1+10**(-d/400))
        result.append((rating[h],rating[a],d,p))
        actual=float(row.margin>0) if soft==0 else 1/(1+np.exp(-row.margin/soft))
        seq+=1
        heapq.heappush(pending,(now+24*3600*10**9,seq,h,a,k*(actual-p),season))
    return np.array(result),rating,last

def metric(y,p):
    y=np.asarray(y);p=np.clip(np.asarray(p),1e-6,1-1e-6)
    return {"n":int(y.size),"brier":float(np.mean((y-p)**2)),"log_loss":float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p))),"accuracy":float(np.mean((p>=.5)==y))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--raw",required=True);ap.add_argument("--ref",required=True);ap.add_argument("--cutoff",required=True);ap.add_argument("--frozen",required=True);ap.add_argument("--output",required=True);a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    raw=Path(a.raw)
    ingest_sportsdataverse_cfb(list(range(2014,2027)),raw,ref=a.ref)
    g=game_table(raw,a.cutoff); y=(g.margin>0).to_numpy(int)
    fit=g.season.between(2018,2024).to_numpy(); cal=(g.season==2025).to_numpy(); test=(g.season==2026).to_numpy()
    trials=[]
    for cfg in CONFIGS:
        v,_,_=replay(g,cfg)
        trials.append((metric(y[fit],v[fit,3])["log_loss"],cfg))
    trials.sort(key=lambda x:x[0])
    chosen=trials[0][1]; v,ratings,last=replay(g,chosen)
    # One scalar calibration on 2025 only. Margin distribution also calibrated on 2025.
    classifier=LogisticRegression(C=1).fit(v[cal,2:3]/400,y[cal])
    margin_model=Ridge(alpha=1).fit(v[cal,2:3]/400,g.margin.to_numpy()[cal])
    pred_margin=margin_model.predict(v[:,2:3]/400)
    residuals=np.sort(g.margin.to_numpy()[cal]-pred_margin[cal])
    probability=1-np.searchsorted(residuals,GRIDS[None,:]-pred_margin[test,None],side="right")/len(residuals)
    winner=classifier.predict_proba(v[test,2:3]/400)[:,1]
    # Keep spread and winner estimates separate; winner probability may differ from margin CDF at 0.
    f=g.loc[test,["game_id","event_date","margin"]].copy()
    f["elo_raw"]=v[test,3];f["elo_calibrated"]=winner
    f["elo_margin"]=pred_margin[test]
    f["home_elo"]=v[test,0];f["away_elo"]=v[test,1]
    f.to_csv(out/"elo_2026_games.csv",index=False)
    q=pd.DataFrame({"event_id":np.repeat(f.game_id.to_numpy(),len(GRIDS)),"threshold":np.tile(GRIDS,len(f)),"elo_probability":probability.ravel()})
    base=pd.read_csv(Path(a.frozen)/"home_margin_probabilities.csv")
    merged=base.merge(q,on=["event_id","threshold"],how="inner",validate="one_to_one")
    assert len(merged)==len(base)==838*len(GRIDS)
    mask=merged.threshold==0
    pmap=f.set_index("game_id").elo_calibrated
    merged["elo_probability"]=merged.elo_probability.where(~mask,merged.event_id.map(pmap))
    merged.to_csv(out/"elo_matched_thresholds.csv",index=False)
    def compare(z):
        return {k:metric(z.outcome,z[k]) for k in ["anchor_empirical","logistic_calibrated","gradient_boosting_calibrated","elo_probability"]}
    report={"status":"research_only","protocol":"Score-only Elo. Choose config by 2018-2024 log loss (2014-17 warm-up), fit calibration and margin residual distribution on 2025, evaluate 2026. Updates delayed 24h. Latest-vintage reciprocal scores not independently final-verified. 2026 test reused; no odds or price profitability.","configs":[{"config":c,"train_log_loss":s} for s,c in trials],"chosen":chosen,"winner_raw":metric(y[test],v[test,3]),"winner_calibrated":metric(y[test],winner),"margin_rmse":float(np.sqrt(np.mean((f.margin-f.elo_margin)**2))),"all_thresholds":compare(merged),"winner_matched":compare(merged[mask]),"spread_matched":compare(merged[~mask]),"scoreboard_matched_winner":compare(merged[mask & merged.scoreboard_matched.astype(str).str.lower().eq("true")]),"scoreboard_matched_spread":compare(merged[~mask & merged.scoreboard_matched.astype(str).str.lower().eq("true")]),"calibration":{"winner_intercept":classifier.intercept_.tolist(),"winner_coefficient":classifier.coef_.tolist(),"margin_intercept":float(margin_model.intercept_),"margin_coefficient":margin_model.coef_.tolist()}}
    (out/"elo_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
