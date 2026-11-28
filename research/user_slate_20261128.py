"""User-selected slate, odds-free reference refits and shadow candidates.
Do not read prices or market lines. No official registry changes.
"""
import argparse,json,hashlib
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from prospective_stage_a_v01 import (fetch_schedule,eligible,new_rows,forecasts,reference,now,REF,HISTORY_CUTOFF,BUFFER,exact)
from wshlx_football.cfb_backfill import cutoff_team_gamelogs
from wshlx_football.cfb_features import load_sportsdataverse_cfb,prepare_cfb_team_games,build_cfb_training_tables
from wshlx_football.ingest.sportsdataverse import ingest_sportsdataverse_cfb
from wshlx_football.features import infer_feature_columns,assert_pregame_only
from wshlx_football.model import _regressors
from shadow_price_gate_v01 import sha
# Exact team pair IDs; no sportsbook lines or odds.
PAIRS=[("LSU @ Arkansas",99,8),("UCF @ Colorado",2116,38),("Duke @ Wake Forest",150,154),("South Carolina @ Clemson",2579,228),("Cincinnati @ BYU",2132,252),("USC @ UCLA",30,26),("Oklahoma @ Missouri",201,142),("Penn State @ Maryland",213,120)]
DATE="2026-11-28"

def expanded_schedule(date):
    """Use the scoreboard plus exact home-team season schedules to recover omissions."""
    result,meta=fetch_schedule(date)
    known={(x["away_id"],x["home_id"]) for x in result.values()}
    missing=[p for p in PAIRS if (p[1],p[2]) not in known]
    def lookup(pair):
        label,away,home=pair
        try:
            url=f"https://site.api.espn.com/apis/site/v2/sports/football/college-football/teams/{home}/schedule?season=2026&seasontype=2"
            with urlopen(Request(url,headers={"User-Agent":"wshlx-stage-a/1.0"}),timeout=15) as r: raw=r.read()
            schedule=json.loads(raw)
            for e in schedule.get("events",[]):
                c=e["competitions"][0]
                sides={x["homeAway"]:x for x in c["competitors"]}
                if set(sides)!={"home","away"}:continue
                if (int(sides["away"]["id"]),int(sides["home"]["id"]))!=(away,home):continue
                kickoff=pd.Timestamp(c.get("date",e["date"]))
                if kickoff.tz_convert("America/New_York").date().isoformat()!=date:continue
                gid=int(e["id"])
                summary_url="https://site.api.espn.com/apis/site/v2/sports/football/college-football/summary?"+urlencode({"event":gid})
                with urlopen(Request(summary_url,headers={"User-Agent":"wshlx-stage-a/1.0"}),timeout=15) as r: raw2=r.read()
                header=json.loads(raw2)["header"]; sc=header["competitions"][0]
                ss={x["homeAway"]:x for x in sc["competitors"]}
                if str(header["id"])!=str(gid) or (int(ss["away"]["id"]),int(ss["home"]["id"]))!=(away,home) or pd.Timestamp(sc["date"])!=kickoff:raise ValueError("summary mismatch")
                state=sc["status"]["type"]
                def number(value,key):
                    if isinstance(value,dict):value=value.get(key)
                    if isinstance(value,dict):value=value.get("id",value.get("number"))
                    try:return int(value)
                    except (ValueError,TypeError):return None
                season=header.get("season",e.get("season",{}))
                year=number(season,"year") if isinstance(season,dict) else number(schedule.get("season",{}),"year")
                season_type=number(season,"type") if isinstance(season,dict) else number(season,"type")
                if year is None:year=number(e.get("season",{}),"year")
                if year is None:year=number(schedule.get("season",{}),"year")
                if season_type is None:season_type=number(e.get("seasonType",schedule.get("season",{})),"type")
                if season_type is None:season_type=number(e.get("season",{}),"type")
                week=number(header.get("week",e.get("week",{})),"number")
                if week is None:week=number(sc.get("week",{}),"number")
                event={"event_id":gid,"kickoff":kickoff.isoformat(),"home_id":home,"away_id":away,"home_name":sides["home"]["team"]["displayName"],"away_name":sides["away"]["team"]["displayName"],"neutral_site":sc.get("neutralSite",c.get("neutralSite")),"season":year,"season_type":season_type,"week":week,"state":state.get("state"),"completed":state.get("completed"),"status_name":state.get("name")}
                return event,{"matchup":label,"schedule_url":url,"summary_url":summary_url,"schedule_sha256":hashlib.sha256(raw).hexdigest(),"summary_sha256":hashlib.sha256(raw2).hexdigest(),"retrieved_at":now().isoformat()}
            return None,{"matchup":label,"reason":"not found in team schedule"}
        except Exception as exc:return None,{"matchup":label,"reason":repr(exc)}
    with ThreadPoolExecutor(max_workers=6) as pool:
        checks=list(pool.map(lookup,missing))
    for e,_ in checks:
        if e is not None:result[e["event_id"]]=e
    meta["fallback_checks"]=[m for _,m in checks]
    print("SCHEDULE_FALLBACK",json.dumps(meta),flush=True)
    return result,meta

def summarize(p,res,seed,kind):
    rng=np.random.default_rng(seed)
    draws=np.rint(p+rng.choice(res,10000,replace=True)).astype(int)
    if kind!="home_margin":draws=np.maximum(draws,0)
    vals,counts=np.unique(draws,return_counts=True)
    return {"point":float(p),"simulations":10000,"distribution":[[int(v),int(c)] for v,c in zip(vals,counts)]}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--raw",required=True);ap.add_argument("--direct",required=True);ap.add_argument("--reference",required=True);ap.add_argument("--yardage",required=True);ap.add_argument("--output",required=True);a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    first,meta=expanded_schedule(DATE)
    selected=[]; skipped=[]
    for label,away,home in PAIRS:
        g=[g for g in first.values() if g["home_id"]==home and g["away_id"]==away]
        if len(g)!=1:skipped.append({"matchup":label,"reason":"not uniquely matched in schedule feed"});continue
        reason=eligible(g[0],now())
        if reason:skipped.append({"matchup":label,"event_id":g[0]["event_id"],"reason":reason});continue
        selected.append(g[0])
    print("SCHEDULE_AUDIT",json.dumps({"selected":selected,"skipped":skipped}),flush=True)
    ingest_sportsdataverse_cfb(range(2014,2027),a.raw,ref=REF)
    layers=load_sportsdataverse_cfb(a.raw,range(2014,2027))
    history=cutoff_team_gamelogs(layers["adv_team_gamelog"],str(HISTORY_CUTOFF))
    assert history.loc[history.season==2026,"game_id"].nunique()==838
    team,games=prepare_cfb_team_games(history,layers["adv_turnover"],layers["adv_situational"],layers["adv_defensive"],layers["power_index"])
    tables,accepted,skips=new_rows(team,games,layers["power_index"],selected);skipped.extend(skips)
    direct,ref,yards=[joblib.load(p) for p in (a.direct,a.reference,a.yardage)]
    preds=forecasts(tables,[direct,ref,yards]) if accepted else []
    sim=[]
    if accepted:
        train_tables=build_cfb_training_tables(team,games)
        f=train_tables["home_margin"];assert_pregame_only(f)
        tr=f[f.season<=2024];cal=f[f.season==2025]
        num,cat=infer_feature_columns(tr);cols=num+cat
        models=_regressors(num,cat,1908)
        for m in models:m.fit(tr[cols],tr.target.to_numpy(float))
        cp=reference(cal,models,cols,.2,"home_fpi_predicted_margin")
        margin_res=cal.target.to_numpy(float)-cp
        ft=tables["home_margin"];mp=reference(ft,models,cols,.2,"home_fpi_predicted_margin")
        tp=reference(tables["total_points"],ref["estimators"],ref["columns"],ref["model_weight"],ref["anchor"])
        fy=tables["team_total_offense_yards"]
        yp=reference(fy,yards["original_estimators"],yards["original_columns"],.9,"expected_team_offense_yards_pregame_ewm")
        compact=(yards["compact_models"]["compact_ridge"].predict(exact(fy,yards["compact_features"]))+yards["compact_models"]["compact_boost"].predict(exact(fy,yards["compact_features"])))/2
        for market,model,frame,points,res in [("home_margin","margin_reference_refit",ft,mp,margin_res),("total_points","totals_reference_refit",tables["total_points"],tp,ref["calibration_residuals"]),("team_total_offense_yards","yardage_reference_refit",fy,yp,yards["residuals"]["original_refit"]["calibration_residuals"]),("team_total_offense_yards","yardage_hybrid_exploratory",fy,(yp+compact)/2,yards["residuals"]["original_compact_blend"]["calibration_residuals"])]:
            for i,row in enumerate(frame.itertuples(index=False)):
                sim.append({"event_id":str(int(row.event_id)),"market":market,"entity_id":str(row.entity_id) if market=="team_total_offense_yards" else "GAME","model_id":model,**summarize(points[i],res,1908+int(row.event_id)%100000+i,market)})
    second,meta2=expanded_schedule(DATE);frozen=now()
    keep=[]
    for g in accepted:
        if second.get(g["event_id"])!=g or eligible(g,frozen):skipped.append({"event_id":g["event_id"],"reason":"not eligible on final pregame recheck"})
        else:keep.append(g)
    ids={str(g["event_id"]) for g in keep}
    preds=[p for p in preds if p["event_id"] in ids];sim=[p for p in sim if p["event_id"] in ids]
    report={"status":"shadow_only","frozen_at":frozen.isoformat(),"date":DATE,"source_ref":REF,"schedule":keep,"schedule_sources":[meta,meta2],"skipped":skipped,"probabilities":preds,"distributions":sim,"limitations":"Refitted original architecture, not archived production binaries. Independent marginal simulations, not joint score simulations. Rounded empirical residual draws; margin ties excluded and reported in downstream pricing. Direct challengers exact validated thresholds only. Other lines exploratory; 391 source-only games unresolved."}
    (out/"freeze.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("FREEZE_HASH",sha(report),flush=True)
    print("FREEZE_REPORT",json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
