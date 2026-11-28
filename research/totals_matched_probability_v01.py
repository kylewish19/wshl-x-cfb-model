"""Matched totals probability benchmark with empirical residuals and original refit.
Research only; fixed synthetic thresholds, reused retrospective 2026 sample.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from wshlx_football.features import assert_pregame_only,infer_feature_columns
from wshlx_football.model import _regressors
from wshlx_football.cfb_features import load_sportsdataverse_cfb,prepare_cfb_team_games,build_cfb_training_tables
GRID=np.array([35.5,42.5,49.5,52.5,55.5,59.5,65.5,72.5])
ANCHOR="expected_total_pregame_ewm"
def metric(y,p):
    y=np.asarray(y,float);p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    return {"n":int(y.size),"brier":float(np.mean((p-y)**2)),"log_loss":float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p))),"accuracy":float(np.mean((p>=.5)==y))}
def cdf(res,point):
    return 1-np.searchsorted(np.sort(res),GRID[None,:]-point[:,None],side="right")/len(res)
def paired(f,a,b):
    z=f[["event_date"]].copy();y=f.outcome.to_numpy(float)
    z["delta"]=(f[a]-y)**2-(f[b]-y)**2
    z["week"]=z.event_date.dt.floor("D")-pd.to_timedelta(z.event_date.dt.weekday,unit="D")
    g=z.groupby("week").agg(d=("delta","sum"),n=("delta","size")).to_numpy(float)
    rng=np.random.default_rng(1908)
    draws=g[rng.integers(0,len(g),size=(4000,len(g)))].sum(axis=1)
    return {"delta_brier":float(z.delta.mean()),"week_clusters":len(g),"ci95":np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist()}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--raw",required=True);ap.add_argument("--frozen",required=True);ap.add_argument("--output",required=True);a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    layers=load_sportsdataverse_cfb(a.raw,list(range(2014,2027)))
    teams,games=prepare_cfb_team_games(layers["adv_team_gamelog"],layers["adv_turnover"],layers["adv_situational"],layers["adv_defensive"],layers["power_index"])
    f=build_cfb_training_tables(teams,games)["total_points"].copy()
    f.event_date=pd.to_datetime(f.event_date,utc=True);assert_pregame_only(f)
    assert f.event_id.is_unique
    tr=f[f.season<=2024];ca=f[f.season==2025];te=f[f.season==2026].copy()
    assert len(te)==838 and tr.event_date.max()<ca.event_date.min() and ca.event_date.max()<te.event_date.min()
    assert not set(tr.event_id)&set(te.event_id) and not set(ca.event_id)&set(te.event_id)
    num,cat=infer_feature_columns(tr)
    models=_regressors(num,cat,1908)
    for m in models:m.fit(tr[num+cat],tr.target.to_numpy(float))
    def original(t):
        raw=.75*models[0].predict(t[num+cat])+.25*models[1].predict(t[num+cat])
        anchor=pd.to_numeric(t[ANCHOR],errors="coerce").to_numpy(float)
        return np.where(np.isfinite(anchor),.4*raw+.6*anchor,raw)
    pc,pt=original(ca),original(te)
    res=ca.target.to_numpy(float)-pc
    p=cdf(res,pt)
    rows=pd.DataFrame({"event_id":np.repeat(te.event_id.to_numpy(),len(GRID)),"threshold":np.tile(GRID,len(te)),"original_refit":p.ravel(),"check_outcome":(te.target.to_numpy()[:,None]>GRID).astype(int).ravel()})
    base=pd.read_csv(Path(a.frozen)/"total_points_probabilities.csv")
    z=base.merge(rows,on=["event_id","threshold"],validate="one_to_one")
    assert len(z)==len(base)==838*len(GRID)
    assert (z.outcome==z.check_outcome).all()
    z.event_date=pd.to_datetime(z.event_date,utc=True)
    z["equal_hybrid"]=.5*z.original_refit+.5*z.logistic_calibrated
    candidates=["anchor_empirical","original_refit","logistic_calibrated","gradient_boosting_calibrated","equal_hybrid"]
    def summarize(t):
        return {"games":int(t.event_id.nunique()),"pooled":{k:metric(t.outcome,t[k]) for k in candidates},"by_threshold":{str(h):{k:metric(v.outcome,v[k]) for k in candidates} for h,v in t.groupby("threshold")},"paired_vs_original":{k:paired(t,k,"original_refit") for k in candidates if k!="original_refit"}}
    matched=z[z.scoreboard_matched.astype(str).str.lower().eq("true")]
    assert matched.event_id.nunique()==447
    report={"status":"research_only","protocol":"Same 2014-24 training and 2025 calibration as direct classifiers; original ensemble refit with empirical 2025 residual distribution (not archived production simulator); fixed equal hybrid chosen before this run, after seeing previous 2026 results; no prices or promotion; latest-vintage features and reused holdout.","train_games":len(tr),"calibration_games":len(ca),"test_games":len(te),"full_2026":summarize(z),"scoreboard_matched":summarize(matched),"original_point_rmse":float(np.sqrt(np.mean((te.target.to_numpy()-pt)**2)))}
    z.to_csv(out/"totals_matched_probabilities.csv",index=False)
    joblib.dump({"estimators":models,"columns":num+cat,"calibration_residuals":res,"model_weight":.4,"anchor":ANCHOR},out/"totals_reference_refit.joblib",compress=3)
    (out/"totals_matched_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
if __name__=="__main__":main()
