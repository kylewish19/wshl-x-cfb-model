"""Research-only fixed-threshold classifiers. No sportsbook prices, no promotion."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,log_loss
from wshlx_football.features import assert_pregame_only,reject_price_features
from wshlx_football.cfb_features import load_sportsdataverse_cfb,prepare_cfb_team_games,build_cfb_training_tables

GRIDS={"home_margin":np.array([-28.5,-14.5,-7.5,-3.5,0.,3.5,7.5,14.5,28.5]),"total_points":np.array([35.5,42.5,49.5,52.5,55.5,59.5,65.5,72.5])}
ANCHORS={"home_margin":"home_fpi_predicted_margin","total_points":"expected_total_pregame_ewm"}
FALLBACK={"home_margin":"home_elo_expected_margin","total_points":"expected_total_pregame_mean_5"}

def select_columns(f,market):
    exact={"neutral_site","home_elo_difference","home_elo_win_probability","home_elo_expected_margin","home_fpi_predicted_margin","away_fpi_predicted_margin","home_fpi_win_probability","away_fpi_win_probability","home_prior_games","away_prior_games","home_season_prior_games","away_season_prior_games","home_rest_days","away_rest_days","expected_total_pregame_ewm","expected_margin_pregame_ewm","expected_total_pregame_mean_5","expected_margin_pregame_mean_5"}
    stats=("points_for","points_allowed","total_offense_yards","total_yards_allowed","rush_yards","pass_yards","turnover_margin","havoc_rate","success_rate","yards_per_play")
    cols=[c for c in f if pd.api.types.is_numeric_dtype(f[c]) and (c in exact or (c.endswith("_pregame_ewm") and any(s in c for s in stats)))]
    reject_price_features(cols)
    assert "target" not in cols and len(cols)>=5
    return cols

def expanded(f,cols,grid):
    # Each game's complete fixed grid stays in one chronological partition.
    x=np.repeat(f[cols].to_numpy(float),len(grid),axis=0)
    t=np.tile(grid,len(f))
    y=(np.repeat(f.target.to_numpy(float),len(grid))>t).astype(int)
    return np.column_stack([x,t]),y

def probs(est,x,n,k,cal=None):
    p=est.predict_proba(x)[:,1]
    if cal is not None:
        z=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
        p=cal.predict_proba(z[:,None])[:,1]
    return np.minimum.accumulate(p.reshape(n,k),axis=1)

def metric(y,p):
    y=np.asarray(y).ravel();p=np.clip(np.asarray(p).ravel(),1e-6,1-1e-6)
    return {"n":int(len(y)),"brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1])),"accuracy":float(np.mean((p>=.5)==y))}

def anchor(f,market,default):
    a=pd.to_numeric(f[ANCHORS[market]],errors="coerce")
    if FALLBACK[market] in f: a=a.fillna(pd.to_numeric(f[FALLBACK[market]],errors="coerce"))
    return a.fillna(default).to_numpy(float)

def run(f,market,out,verified):
    assert_pregame_only(f)
    f=f.sort_values(["event_date","event_id"]).reset_index(drop=True)
    f["event_date"]=pd.to_datetime(f.event_date,utc=True)
    assert not f.event_id.duplicated().any()
    train=f[f.season<=2024]; cal=f[f.season==2025]; test=f[f.season==2026]
    assert len(train)>100 and len(cal)>100 and len(test)>100
    assert train.event_date.max()<cal.event_date.min() and cal.event_date.max()<test.event_date.min()
    assert not set(train.event_id)&set(test.event_id) and not set(cal.event_id)&set(test.event_id)
    cols=select_columns(train,market); grid=GRIDS[market]; k=len(grid)
    x,y=expanded(train,cols,grid); xc,yc=expanded(cal,cols,grid); xt,yt=expanded(test,cols,grid)
    models={"logistic":make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),LogisticRegression(C=.15,max_iter=1000)), "gradient_boosting":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=4,learning_rate=.06,random_state=1908,monotonic_cst=[0]*len(cols)+[-1])}
    pp={}; fitted={}
    for name,est in models.items():
        est.fit(x,y)
        p=est.predict_proba(xc)[:,1]; z=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
        calibrator=LogisticRegression(C=1).fit(z[:,None],yc)
        assert calibrator.coef_[0,0]>0
        pp[name+"_raw"]=probs(est,xt,len(test),k)
        pp[name+"_calibrated"]=probs(est,xt,len(test),k,calibrator)
        fitted[name]={"estimator":est,"calibrator":calibrator}
    default=float(train.target.mean()); res=np.sort(cal.target.to_numpy()-anchor(cal,market,default))
    pp["anchor_empirical"]=1-np.searchsorted(res,grid[None,:]-anchor(test,market,default)[:,None],side="right")/len(res)
    ytest=yt.reshape(len(test),k)
    assert all(np.all(np.diff(v,axis=1)<=1e-10) for v in pp.values())
    def summarize(mask):
        return {name:{"pooled":metric(ytest[mask],p[mask]),"thresholds":{str(t):metric(ytest[mask,j],p[mask,j]) for j,t in enumerate(grid)}} for name,p in pp.items()}
    report={"train_games":len(train),"calibration_games":len(cal),"test_games":len(test),"features":cols,"all_2026":summarize(np.ones(len(test),dtype=bool))}
    matched=test.event_id.astype(str).isin(verified).to_numpy()
    if matched.any(): report["scoreboard_matched_2026"]=summarize(matched)
    if market=="home_margin":
        fpi=pd.to_numeric(test.home_fpi_win_probability,errors="coerce").to_numpy()
        v=np.isfinite(fpi)&(fpi>=0)&(fpi<=1)
        j=list(grid).index(0.)
        if v.any(): report["winner_FPI_matched"]={"fpi":metric(ytest[v,j],fpi[v]),**{name:metric(ytest[v,j],p[v,j]) for name,p in pp.items()}}
    pred=pd.DataFrame({"event_id":np.repeat(test.event_id.to_numpy(),k),"event_date":np.repeat(test.event_date.astype(str).to_numpy(),k),"threshold":np.tile(grid,len(test)),"outcome":yt,"scoreboard_matched":np.repeat(matched,k)})
    for name,p in pp.items(): pred[name]=p.ravel()
    pred.to_csv(out/(market+"_probabilities.csv"),index=False)
    joblib.dump({"features":cols,"threshold_grid":grid,"models":fitted,"anchor_residuals_2025":res,"anchor_default":default,"market":market,"trained_seasons":"2014-2024","calibration_season":2025},out/(market+"_research.joblib"),compress=3)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--raw",required=True);p.add_argument("--verified",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    v=pd.read_csv(a.verified); verified=set(v.game_id.astype(str))
    layers=load_sportsdataverse_cfb(a.raw,list(range(2014,2027)))
    teams,games=prepare_cfb_team_games(layers["adv_team_gamelog"],layers["adv_turnover"],layers["adv_situational"],layers["adv_defensive"],layers["power_index"])
    tables=build_cfb_training_tables(teams,games)
    report={"status":"research_only","design":"2014-2024 train; 2025 calibration; 2026 retrospective test; fixed synthetic thresholds, not FanDuel markets; pooled rows correlated; latest-vintage features","markets":{}}
    for market in GRIDS:
        report["markets"][market]=run(tables[market],market,out,verified)
        print(json.dumps({market:report["markets"][market]},indent=2),flush=True)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
