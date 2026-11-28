"""Frozen-prediction consensus diagnostics. Research only; no price/ROI claims."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

MODELS=["anchor_empirical","logistic_calibrated","gradient_boosting_calibrated"]
MARKETS={"home_margin":[-28.5,-14.5,-7.5,-3.5,0.,3.5,7.5,14.5,28.5],"total_points":[35.5,42.5,49.5,52.5,55.5,59.5,65.5,72.5]}

def metrics(y,p):
    y=np.asarray(y,float); p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    return {"n":len(y),"brier":float(np.mean((y-p)**2)),"log_loss":float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p))),"accuracy":float(np.mean((p>=.5)==y))}

def bootstrap(f,a,b):
    z=f.copy()
    z["delta"]=(z[a]-z.outcome)**2-(z[b]-z.outcome)**2
    z["week"]=z.event_date.dt.floor("D")-pd.to_timedelta(z.event_date.dt.weekday,unit="D")
    g=z.groupby("week").agg(d=("delta","sum"),n=("delta","size")).to_numpy(float)
    rng=np.random.default_rng(1908)
    draws=g[rng.integers(0,len(g),size=(4000,len(g)))].sum(axis=1)
    return {"n_week_clusters":len(g),"delta_brier":float(z.delta.mean()),"ci95":np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist()}

def compare(f):
    r={"games":int(f.event_id.nunique()),"threshold_rows":len(f),"all_models":{m:metrics(f.outcome,f[m]) for m in MODELS+["equal_consensus"]},"paired_vs_anchor":{m:bootstrap(f,m,"anchor_empirical") for m in MODELS[1:]+["equal_consensus"]},"thresholds":{}}
    for t,g in f.groupby("threshold",sort=True):
        r["thresholds"][str(t)]={m:metrics(g.outcome,g[m]) for m in MODELS+["equal_consensus"]}
    return r

def selections(f,min_conf,unanimous):
    p=f[MODELS].to_numpy(float)
    high=(p>=min_conf).sum(axis=1); low=(p<=1-min_conf).sum(axis=1)
    k=3 if unanimous else 2
    up=(high>=k)&(low==0)
    down=(low>=k)&(high==0)
    z=f.loc[up|down].copy()
    if z.empty: return {"qualified_rows":0,"qualified_games":0,"accuracy":None,"mean_confidence":None,"thresholds":{}}
    z["side"]=np.where(up[up|down],1,0)
    z["confidence"]=np.where(z.side==1,z.equal_consensus,1-z.equal_consensus)
    z["correct"]=z.side==z.outcome
    z["anchor_correct"]=(z.anchor_empirical>=.5)==z.outcome
    # One fixed threshold per game/market (nearest to 50% among qualified rows).
    # No outcome or odds are used to select it. Report diagnostic, not a betting card.
    single=z.sort_values(["confidence","threshold"],kind="stable").drop_duplicates("event_id")
    return {"qualified_rows":len(z),"qualified_games":int(z.event_id.nunique()),"accuracy":float(z.correct.mean()),"mean_confidence":float(z.confidence.mean()),"anchor_accuracy_on_same_rows":float(z.anchor_correct.mean()),"one_per_game":{"n":len(single),"accuracy":float(single.correct.mean()),"mean_confidence":float(single.confidence.mean())},"thresholds":{str(t):{"n":len(g),"accuracy":float(g.correct.mean()),"mean_confidence":float(g.confidence.mean())} for t,g in z.groupby("threshold")}}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--input",required=True);ap.add_argument("--output",required=True);args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    report={"status":"research_only","protocol":"Fixed equal weights across anchor and two calibrated classifiers; correlated models, not independent votes. Predetermined 0.60 and 0.65 vote thresholds; 2 of 3 with no opposing strong vote, or all 3. No threshold or weight optimization on 2026. Synthetic lines, no prices. This is reused retrospective 2026 data, not independent confirmation.","markets":{}}
    for market,grid in MARKETS.items():
        f=pd.read_csv(Path(args.input)/(market+"_probabilities.csv"))
        f.event_date=pd.to_datetime(f.event_date,utc=True)
        assert not f.duplicated(["event_id","threshold"]).any()
        assert set(f.threshold)==set(grid)
        assert f.groupby("event_id").size().eq(len(grid)).all()
        assert f[MODELS].notna().all().all() and f[MODELS].ge(0).all().all() and f[MODELS].le(1).all().all()
        assert f.outcome.isin([0,1]).all()
        f["equal_consensus"]=f[MODELS].mean(axis=1)
        subsets={"all_2026":f,"scoreboard_matched":f.loc[f.scoreboard_matched.astype(str).str.lower().eq("true")]}
        if market=="home_margin":
            subsets["winner_only"]=f.loc[f.threshold==0]
            subsets["spread_only"]=f.loc[f.threshold!=0]
        result={}
        for label,z in subsets.items():
            assert len(z)>0
            result[label]=compare(z)
            result[label]["agreement"]={f"{k}of3_{conf:.2f}":selections(z,conf,k==3) for k in (2,3) for conf in (.60,.65)}
        report["markets"][market]=result
        f.to_csv(out/(market+"_consensus.csv"),index=False)
    (out/"consensus_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
