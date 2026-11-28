"""Matched 2026 retrospective evaluation. Never fit on test-block labels."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from wshlx_football.features import assert_pregame_only, infer_feature_columns
from wshlx_football.model import _regressors
from train_cfb_markets import MODEL_CONFIG

def fit_predict(train, test, cfg, market):
    assert_pregame_only(train); assert_pregame_only(test)
    assert train.event_date.max() < test.event_date.min()
    assert not set(train.event_id) & set(test.event_id)
    num, cat = infer_feature_columns(train)
    cols = num + cat
    y = train.target.to_numpy(float)
    ps = []
    for estimator in _regressors(num, cat, 1908):
        estimator.fit(train[cols], y)
        ps.append(estimator.predict(test[cols]))
    raw = .75*ps[0] + .25*ps[1]
    anchor = pd.to_numeric(test[cfg["anchor"]], errors="coerce").to_numpy(float)
    return np.where(np.isfinite(anchor), cfg["model_weight"]*raw + (1-cfg["model_weight"])*anchor, raw)

def scores(y,p):
    e = np.asarray(y)-np.asarray(p)
    return {"n":len(e), "rmse":float(np.sqrt(np.mean(e**2))),"mae":float(np.mean(abs(e)))}

def paired_interval(x):
    # Resample entire kickoff weeks together, preserving within-game/team dependence.
    z=x.copy()
    z["week_block"]=z.event_date.dt.floor("D")-pd.to_timedelta(z.event_date.dt.weekday,unit="D")
    z["fixed_sq"]=(z.target-z.fixed)**2
    z["updated_sq"]=(z.target-z.updated)**2
    g=z.groupby("week_block").agg(f=("fixed_sq","sum"),u=("updated_sq","sum"),n=("target","size"))
    a=g.to_numpy(float)
    rng=np.random.default_rng(1908)
    totals=a[rng.integers(0,len(a),size=(4000,len(a)))].sum(axis=1)
    diff=np.sqrt(totals[:,1]/totals[:,2])-np.sqrt(totals[:,0]/totals[:,2])
    return {"week_clusters":len(a),"updated_minus_fixed_rmse_95pct_bootstrap":np.quantile(diff,[.025,.975]).tolist()}

def evaluate(frame,market):
    frame=frame.copy()
    frame["event_date"]=pd.to_datetime(frame.event_date,utc=True,errors="raise")
    frame=frame.sort_values(["event_date","event_id"],kind="stable")
    fixed_train=frame[frame.season<2026]
    target=frame[frame.season==2026].copy()
    assert len(target)>0 and len(fixed_train)>80
    cfg=MODEL_CONFIG[market]
    target["fixed"]=fit_predict(fixed_train,target,cfg,market)
    target["updated"]=target.fixed.copy()
    # Prespecified expanding fits; 24h embargo on label kickoff to allow completion.
    for lo,hi in [("2026-10-01","2026-11-01"),("2026-11-01","2026-12-01")]:
        start=pd.Timestamp(lo,tz="UTC")
        end=pd.Timestamp(hi,tz="UTC")
        mask=target.event_date.ge(start)&target.event_date.lt(end)
        if not mask.any(): continue
        prior=frame[frame.event_date.lt(start-pd.Timedelta(hours=24))]
        target.loc[mask,"updated"]=fit_predict(prior,target.loc[mask].drop(columns=["fixed","updated"]),cfg,market)
    target["anchor"]=pd.to_numeric(target[cfg["anchor"]],errors="coerce")
    assert target[["fixed","updated","target"]].notna().all().all()
    def summarize(t):
        d={k:scores(t.target,t[k]) for k in ("fixed","updated")}
        d["relative_rmse_improvement"]=(d["fixed"]["rmse"]-d["updated"]["rmse"])/d["fixed"]["rmse"]
        m=t.anchor.notna()
        d["anchor_coverage"]=float(m.mean())
        if m.any():
            d["anchor_matched"]={k:scores(t.loc[m,"target"],t.loc[m,k]) for k in ("anchor","fixed","updated")}
        if market=="home_margin":
            for k in ("fixed","updated"):
                d[k]["winner_accuracy"]=float(((t[k]>0)==(t.target>0)).mean())
        return d
    after=target[target.event_date.ge(pd.Timestamp("2026-10-01",tz="UTC"))]
    result={"full_2026":summarize(target),"post_first_update":summarize(after),"paired_uncertainty":paired_interval(after),"monthly":{str(k):summarize(v) for k,v in target.groupby(target.event_date.dt.strftime("%Y-%m"))}}
    keep=["event_id","event_date","season","week","target","anchor","fixed","updated"]
    if "team_id" in target: keep.append("team_id")
    if "team" in target: keep.append("team")
    return result,target[keep]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--processed",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    result={"protocol":"Fixed pre-2026 refit vs expanding Oct/Nov refits, same 2026 rows; original hyperparameters; not original archived binary comparison; retrospective latest-vintage data; no price features; no promotion", "markets":{}}
    for market in MODEL_CONFIG:
        frame=pd.read_parquet(Path(a.processed)/f"{market}.parquet")
        stats, rows=evaluate(frame,market)
        result["markets"][market]=stats
        rows.to_csv(out/f"{market}_matched.csv",index=False)
    (out/"matched_report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
if __name__=="__main__": main()
