"""Matched yardage regression and probability experiments. No sportsbook odds."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from wshlx_football.features import assert_pregame_only,infer_feature_columns,reject_price_features
from wshlx_football.model import _regressors
from wshlx_football.cfb_features import load_sportsdataverse_cfb,prepare_cfb_team_games,build_cfb_training_tables
ANCHOR="expected_team_offense_yards_pregame_ewm"
GRID=np.array([249.5,299.5,349.5,399.5,449.5,499.5,549.5])
def metric(y,p):
    e=y-p
    return {"n":len(y),"rmse":float(np.sqrt(np.mean(e**2))),"mae":float(np.mean(abs(e))),"bias":float(np.mean(p-y))}
def probmetric(y,p):
    y=np.asarray(y,dtype=float)
    p=np.clip(p,1e-6,1-1e-6)
    return {"n":int(y.size),"brier":float(np.mean((y-p)**2)),"log_loss":float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p))),"accuracy":float(np.mean((p>=.5)==y))}
def empirical(res,p):
    return 1-np.searchsorted(np.sort(res),GRID[None,:]-p[:,None],side="right")/len(res)
def paired(f,p,q,prob=False):
    z=f[["event_date"]].copy()
    if prob:
        y=f.target.to_numpy()[:,None]>GRID
        z["delta"]=np.mean((p-y)**2-(q-y)**2,axis=1)
    else:
        y=f.target.to_numpy();z["delta"]=(p-y)**2-(q-y)**2
    z["week"]=z.event_date.dt.floor("D")-pd.to_timedelta(z.event_date.dt.weekday,unit="D")
    g=z.groupby("week").agg(d=("delta","sum"),n=("delta","size")).to_numpy()
    rng=np.random.default_rng(1908)
    v=g[rng.integers(0,len(g),size=(4000,len(g)))].sum(axis=1)
    return {"week_clusters":len(g),"delta":float(z.delta.mean()),"ci95":np.quantile(v[:,0]/v[:,1],[.025,.975]).tolist(),"metric":"Brier difference" if prob else "MSE difference"}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--raw",required=True);ap.add_argument("--verified",required=True);ap.add_argument("--output",required=True);a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    layers=load_sportsdataverse_cfb(a.raw,list(range(2014,2027)))
    teams,games=prepare_cfb_team_games(layers["adv_team_gamelog"],layers["adv_turnover"],layers["adv_situational"],layers["adv_defensive"],layers["power_index"])
    f=build_cfb_training_tables(teams,games)["team_total_offense_yards"].copy()
    f.event_date=pd.to_datetime(f.event_date,utc=True);assert_pregame_only(f)
    assert not f.duplicated(["event_id","entity_id"]).any()
    tr=f[f.season<=2024];ca=f[f.season==2025];te=f[f.season==2026].copy()
    assert len(te)==1676 and tr.event_date.max()<ca.event_date.min() and ca.event_date.max()<te.event_date.min()
    assert not set(tr.event_id)&set(te.event_id) and not set(ca.event_id)&set(te.event_id)
    y=tr.target.to_numpy(float);yc=ca.target.to_numpy(float);yt=te.target.to_numpy(float)
    def anchor(t):return pd.to_numeric(t[ANCHOR],errors="coerce").fillna(float(np.mean(y))).to_numpy(float)
    ac,at=anchor(ca),anchor(te)
    num,cat=infer_feature_columns(tr)
    estimators=_regressors(num,cat,1908)
    for est in estimators:est.fit(tr[num+cat],y)
    def original(t):
        raw=.75*estimators[0].predict(t[num+cat])+.25*estimators[1].predict(t[num+cat])
        a0=pd.to_numeric(t[ANCHOR],errors="coerce").to_numpy(float)
        return np.where(np.isfinite(a0),.9*raw+.1*a0,raw)
    pc={"anchor":ac,"original_refit":original(ca)}
    pt={"anchor":at,"original_refit":original(te)}
    tokens=("total_offense_yards","total_yards_allowed","passing_yards","rushing_yards","yards_per_play","plays","success_rate","havoc","points_for","points_allowed","turnover","line_yards","explos")
    direct={"is_home","neutral_site","rest_days","prior_games","season_prior_games","fpi_predicted_margin","fpi_win_probability","opponent_fpi_predicted_margin","opponent_fpi_win_probability","opponent_prior_games","opponent_season_prior_games","opponent_rest_days"}
    cols=[c for c in num if c in direct or ("_pregame_" in c and any(t in c for t in tokens))]
    reject_price_features(cols);assert len(cols)>=10 and "target" not in cols
    models={"compact_ridge":make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),Ridge(alpha=35)), "compact_boost":HistGradientBoostingRegressor(max_iter=220,max_leaf_nodes=19,min_samples_leaf=45,l2_regularization=5,learning_rate=.05,random_state=1908)}
    for name,m in models.items():
        m.fit(tr[cols],y);pc[name]=m.predict(ca[cols]);pt[name]=m.predict(te[cols])
    pc["compact_blend"]=(pc["compact_ridge"]+pc["compact_boost"])/2
    pt["compact_blend"]=(pt["compact_ridge"]+pt["compact_boost"])/2
    # Bias adjustment from calibration only. Predefined blend with original.
    pc["original_compact_blend"]=(pc["original_refit"]+pc["compact_blend"])/2
    pt["original_compact_blend"]=(pt["original_refit"]+pt["compact_blend"])/2
    probs={};intervals={};saved={}
    for name in pc:
        res=yc-pc[name];probs[name]=empirical(res,pt[name])
        lo,hi=np.quantile(res,[.1,.9]);intervals[name]=(pt[name]+lo,pt[name]+hi)
        saved[name]={"calibration_residuals":res,"q10":float(lo),"q90":float(hi)}
    # Direct exceedance logistic: same compact features, one threshold per expanded row.
    def expand(t):
        return np.column_stack([np.repeat(t[cols].to_numpy(float),len(GRID),axis=0),np.tile(GRID,len(t))]),(t.target.to_numpy()[:,None]>GRID).astype(int).ravel()
    x,yx=expand(tr);xc,ycx=expand(ca);xt,ytx=expand(te)
    clf=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),LogisticRegression(C=.15,max_iter=1000))
    clf.fit(x,yx)
    raw=clf.predict_proba(xc)[:,1];logit=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
    cal=LogisticRegression(C=1).fit(logit(raw)[:,None],ycx)
    assert cal.coef_[0,0]>0
    probs["direct_logistic"]=np.minimum.accumulate(cal.predict_proba(logit(clf.predict_proba(xt)[:,1])[:,None])[:,1].reshape(len(te),len(GRID)),axis=1)
    yy=yt[:,None]>GRID
    verified=set(pd.read_csv(a.verified).game_id.astype(str));mask=te.event_id.astype(str).isin(verified).to_numpy()
    assert int(mask.sum())==894
    def summarize(m):
        return {"regression":{k:{**metric(yt[m],v[m]),"interval_80_coverage":float(np.mean((yt[m]>=intervals[k][0][m])&(yt[m]<=intervals[k][1][m])))} for k,v in pt.items()},"probability":{k:probmetric(yy[m],v[m]) for k,v in probs.items()},"probability_by_threshold":{k:{str(t):probmetric(yy[m,j],v[m,j]) for j,t in enumerate(GRID)} for k,v in probs.items()}}
    report={"status":"research_only","protocol":"2014-24 train, 2025 calibration, 2026 test, same rows for all candidates; original refit not archived binary; synthetic thresholds; latest-vintage features; reused holdout. No profit claim.","rows":{"train":len(tr),"calibration":len(ca),"test":len(te),"scoreboard_subset":int(mask.sum())},"compact_features":cols,"full_2026":summarize(np.ones(len(te),bool)),"scoreboard_matched":summarize(mask),"paired_mse_vs_original":{k:paired(te,v,pt["original_refit"]) for k,v in pt.items() if k not in ("anchor","original_refit")},"paired_brier_vs_original":{k:paired(te,v,probs["original_refit"],True) for k,v in probs.items() if k not in ("anchor","original_refit")}}
    te=te[["event_id","entity_id","event_date","target"]].copy()
    for k,v in pt.items():te[k]=v
    te.to_csv(out/"yardage_point_predictions.csv",index=False)
    pr=pd.DataFrame({"event_id":np.repeat(te.event_id.to_numpy(),len(GRID)),"entity_id":np.repeat(te.entity_id.to_numpy(),len(GRID)),"threshold":np.tile(GRID,len(te)),"outcome":yy.ravel(),"scoreboard_matched":np.repeat(mask,len(GRID))})
    for k,v in probs.items():pr[k]=v.ravel()
    pr.to_csv(out/"yardage_probabilities.csv",index=False)
    joblib.dump({"original_estimators":estimators,"original_columns":num+cat,"compact_models":models,"compact_features":cols,"residuals":saved,"direct_classifier":clf,"calibrator":cal,"grid":GRID},out/"yardage_research.joblib",compress=3)
    (out/"yardage_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
if __name__=="__main__":main()
