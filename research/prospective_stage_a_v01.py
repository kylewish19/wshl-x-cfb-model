"""Odds-free prospective shadow inference; frozen research artifacts only.
Never updates fitted estimators, official registry, or betting ledger.
"""
import argparse, hashlib, json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
from wshlx_football.cfb_backfill import cutoff_team_gamelogs
from wshlx_football.cfb_features import (prepare_cfb_team_games, build_cfb_training_tables,
    load_sportsdataverse_cfb, add_pregame_elo, pregame_rest_days)
from wshlx_football.ingest.sportsdataverse import ingest_sportsdataverse_cfb
from wshlx_football.features import reject_price_features
from shadow_price_gate_v01 import sha, REGISTRY, EARLIEST_FREEZE

REF="4328931c1480da2ede1281a0a6417c4b988a207c"
HISTORY_CUTOFF=pd.Timestamp("2026-11-28T05:00:00Z")
BUFFER=timedelta(minutes=15)
MAX_HORIZON=timedelta(hours=48)
MIN_PRIOR=3

def now():return datetime.now(timezone.utc)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fetch_schedule(day):
    url="https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard?"+urlencode({"dates":day.replace("-",""),"groups":80,"limit":1000})
    with urlopen(Request(url,headers={"User-Agent":"wshlx-stage-a/1.0"}),timeout=45) as r: raw=r.read()
    observed=now()
    payload=json.loads(raw)
    assert "events" in payload and len(payload["events"])<1000
    result={}
    for e in payload["events"]:
        c=e["competitions"][0]
        sides={x["homeAway"]:x for x in c["competitors"]}
        if set(sides)!={"home","away"}:continue
        state=c.get("status",e.get("status",{})).get("type",{})
        week=e.get("week",payload.get("week",{})).get("number")
        season=e.get("season",payload.get("season",{}))
        k=pd.Timestamp(c.get("date",e["date"]))
        gid=int(e["id"])
        if gid in result:raise ValueError("duplicate scoreboard game ID")
        result[gid]={"event_id":gid,"kickoff":k.isoformat(),"home_id":int(sides["home"]["id"]),"away_id":int(sides["away"]["id"]),"home_name":sides["home"]["team"]["displayName"],"away_name":sides["away"]["team"]["displayName"],"neutral_site":c.get("neutralSite"),"season":season.get("year"),"season_type":season.get("type"),"week":week,"state":state.get("state"),"completed":state.get("completed"),"status_name":state.get("name")}
    return result,{"url":url,"retrieved_at":observed.isoformat(),"raw_response_sha256":hashlib.sha256(raw).hexdigest(),"scope":"ESPN FBS group 80; only sanitized schedule fields retained"}

def eligible(g,t):
    if g["state"]!="pre" or g["completed"] is not False or g["status_name"]!="STATUS_SCHEDULED":return "not scheduled pregame"
    if pd.Timestamp(g["kickoff"])<=t+BUFFER:return "kickoff within safety buffer or past"
    if pd.Timestamp(g["kickoff"])>HISTORY_CUTOFF+MAX_HORIZON:return "pinned history too stale"
    if g["season"]!=2026 or g["season_type"] not in (2,3) or not isinstance(g["week"],int) or type(g["neutral_site"]) is not bool:return "missing or unsupported schedule metadata"
    return None

def new_rows(team_games,games,power,events):
    trows=[];grows=[];accepted=[];skipped=[];used=set()
    names=team_games.sort_values("event_date").drop_duplicates("team_id",keep="last").set_index("team_id").team.to_dict()
    prior=team_games[team_games.season==2026].groupby("team_id").event_id.nunique().to_dict()
    p=power[pd.to_numeric(power.season,errors="coerce").eq(2026)].copy()
    p.game_id=pd.to_numeric(p.game_id,errors="coerce")
    p.team_id=pd.to_numeric(p.team_id,errors="coerce")
    for g in sorted(events,key=lambda e:e["kickoff"]):
        gid=g["event_id"];h,a=g["home_id"],g["away_id"]
        reason=None
        if h==a or h in used or a in used:reason="duplicate team in candidate slate"
        elif gid in set(games.event_id):reason="event already in historical data"
        elif min(prior.get(h,0),prior.get(a,0))<MIN_PRIOR:reason="insufficient 2026 team history"
        z=p[p.game_id.eq(gid)]
        if reason is None and (len(z)!=2 or set(z.team_id)!={h,a}):reason="no exact two-team pinned pregame FPI match"
        if reason is None:
            values=z[["teampredptdiff","gameprojection","matchupquality"]].apply(pd.to_numeric,errors="coerce")
            if not np.isfinite(values.to_numpy()).all() or not values.gameprojection.between(0,100).all():reason="invalid FPI fields"
        if reason:
            skipped.append({"event_id":gid,"reason":reason});continue
        kickoff=pd.Timestamp(g["kickoff"])
        for team,opp,home in [(h,a,True),(a,h,False)]:
            f=z[z.team_id.eq(team)].iloc[0]
            row={c:np.nan for c in team_games.columns}
            row.update({"event_id":gid,"event_date":kickoff,"season":2026,"week":g["week"],"season_type":g["season_type"],"team_id":team,"team":names[team],"opponent_id":opp,"opponent":names[opp],"is_home":home,"neutral_site":g["neutral_site"],"rest_days":pregame_rest_days(team_games,team,kickoff),"fpi_predicted_margin":float(f.teampredptdiff),"fpi_win_probability":float(f.gameprojection)/100,"fpi_matchup_quality":float(f.matchupquality),"total_offense_yards":0.})
            trows.append(row)
        row={c:np.nan for c in games.columns}
        row.update({"event_id":gid,"event_date":kickoff,"season":2026,"week":g["week"],"season_type":g["season_type"],"neutral_site":g["neutral_site"],"home_team_id":h,"home_team":names[h],"away_team_id":a,"away_team":names[a],"home_score":0.,"away_score":0.,"weekday":kickoff.day_name(),"month":kickoff.month,"is_postseason":g["season_type"]==3,"season_index":12})
        grows.append(row);accepted.append(g);used.update((h,a))
    if not accepted:return {},[],skipped
    elo=[c for c in games if c.startswith(("home_elo_","away_elo_"))]
    merged=pd.concat([games.drop(columns=elo),pd.DataFrame(grows).drop(columns=elo)],ignore_index=True)
    assert merged.event_id.is_unique
    tables=build_cfb_training_tables(pd.concat([team_games,pd.DataFrame(trows)],ignore_index=True),add_pregame_elo(merged))
    ids={g["event_id"] for g in accepted}
    for market,frame in tables.items():
        x=frame[frame.event_id.isin(ids)].copy().drop(columns=["target"])
        x["feature_asof"]=pd.Timestamp(now())
        assert (x.feature_asof<x.event_date).all()
        tables[market]=x
    assert len(tables["total_points"])==len(accepted)
    assert len(tables["team_total_offense_yards"])==2*len(accepted)
    return tables,accepted,skipped

def exact(frame,cols):
    reject_price_features(cols)
    assert "target" not in cols
    assert set(cols)<=set(frame.columns), sorted(set(cols)-set(frame.columns))
    return frame[cols]
def cdf(res,points,grid):
    return 1-np.searchsorted(np.sort(res),grid[None,:]-points[:,None],side="right")/len(res)
def reference(frame,models,columns,weight,anchor):
    x=exact(frame,columns);p=.75*models[0].predict(x)+.25*models[1].predict(x)
    a=pd.to_numeric(frame[anchor],errors="coerce").to_numpy(float)
    return np.where(np.isfinite(a),weight*p+(1-weight)*a,p)
def forecasts(tables,models):
    totals,ref,yards=models
    ft=tables["total_points"];fy=tables["team_total_offense_yards"]
    g=np.asarray(totals["threshold_grid"],float);k=len(g)
    x=np.column_stack([np.repeat(exact(ft,totals["features"]).to_numpy(float),k,axis=0),np.tile(g,len(ft))])
    logistic=totals["models"]["logistic"]
    p=logistic["estimator"].predict_proba(x)[:,1]
    z=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
    direct=np.minimum.accumulate(logistic["calibrator"].predict_proba(z[:,None])[:,1].reshape(len(ft),k),axis=1)
    rp=reference(ft,ref["estimators"],ref["columns"],ref["model_weight"],ref["anchor"])
    refp=cdf(ref["calibration_residuals"],rp,g)
    yg=np.asarray(yards["grid"],float)
    original=reference(fy,yards["original_estimators"],yards["original_columns"],.9,"expected_team_offense_yards_pregame_ewm")
    xc=exact(fy,yards["compact_features"])
    compact=(yards["compact_models"]["compact_ridge"].predict(xc)+yards["compact_models"]["compact_boost"].predict(xc))/2
    yp=(original+compact)/2
    yprob=cdf(yards["residuals"]["original_compact_blend"]["calibration_residuals"],yp,yg)
    result=[]
    for model,market,frame,grid,probs in [("totals_direct_logistic_v01","total_points",ft,g,direct),("totals_hybrid_v01","total_points",ft,g,(direct+refp)/2),("yardage_hybrid_v01","team_total_offense_yards",fy,yg,yprob)]:
        assert np.isfinite(probs).all() and np.all((probs>=0)&(probs<=1)) and np.all(np.diff(probs,axis=1)<=1e-10)
        for i,row in enumerate(frame.itertuples(index=False)):
            for j,threshold in enumerate(grid):
                result.append({"event_id":str(int(row.event_id)),"market":market,"entity_id":str(row.entity_id) if market!="total_points" else "GAME","threshold":float(threshold),"model_id":model,"p_over":float(probs[i,j]),"kickoff":pd.Timestamp(row.event_date).isoformat()})
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--date",default="");ap.add_argument("--event-ids",default="",help="Comma-separated exact ESPN event IDs; empty uses eligible feed slate");ap.add_argument("--raw",required=True);ap.add_argument("--direct",required=True);ap.add_argument("--reference",required=True);ap.add_argument("--yardage",required=True);ap.add_argument("--output",required=True);a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    date=a.date or now().astimezone(ZoneInfo("America/New_York")).date().isoformat()
    if date!=now().astimezone(ZoneInfo("America/New_York")).date().isoformat():raise ValueError("initial pilot limited to current Eastern date")
    first,meta1=fetch_schedule(date);started=now()
    wanted=[int(s.strip()) for s in a.event_ids.split(",") if s.strip()]
    if len(wanted)!=len(set(wanted)):raise ValueError("duplicate requested event ID")
    missing=[{"event_id":gid,"reason":"requested game absent from scoreboard feed"} for gid in wanted if gid not in first]
    if wanted:first={gid:first[gid] for gid in wanted if gid in first}
    skipped=missing+[{"event_id":g["event_id"],"reason":eligible(g,started)} for g in first.values() if eligible(g,started)]
    events=[g for g in first.values() if eligible(g,started) is None]
    manifest=ingest_sportsdataverse_cfb(range(2014,2027),a.raw,ref=REF)
    assert all(v["status"]=="ok" for v in manifest["datasets"].values())
    layers=load_sportsdataverse_cfb(a.raw,range(2014,2027))
    history=cutoff_team_gamelogs(layers["adv_team_gamelog"],str(HISTORY_CUTOFF))
    assert history.loc[history.season==2026,"game_id"].nunique()==838
    p=layers["power_index"]
    team,games=prepare_cfb_team_games(history,layers["adv_turnover"],layers["adv_situational"],layers["adv_defensive"],p)
    assert games.event_date.max()<HISTORY_CUTOFF
    tables,accepted,skips=new_rows(team,games,p,events);skipped.extend(skips)
    paths=[Path(a.direct),Path(a.reference),Path(a.yardage)]
    models=[joblib.load(x) for x in paths]
    predictions=forecasts(tables,models) if accepted else []
    second,meta2=fetch_schedule(date);frozen=now()
    if frozen<EARLIEST_FREEZE:raise ValueError("pre-research freeze timestamp")
    keep=[]
    for g in accepted:
        q=second.get(g["event_id"])
        if q!=g or eligible(g,frozen):skipped.append({"event_id":g["event_id"],"reason":"schedule changed or kickoff too close on recheck"})
        else:keep.append(g)
    ids={str(g["event_id"]) for g in keep}
    predictions=[x for x in predictions if x["event_id"] in ids]
    registry=json.loads(REGISTRY.read_text())
    a0={"registry_version":registry["version"],"frozen_at":frozen.isoformat(),"predictions":predictions}
    manifest_out={"status":"shadow_only","date":date,"source_ref":REF,"history_cutoff":str(HISTORY_CUTOFF),"requested_event_ids":wanted,"history_games_2026":838,"unreconciled_history_games":391,"schedule_first":meta1,"schedule_recheck":meta2,"supported_games":keep,"skipped":skipped,"artifact_file_sha256":{x.name:digest(x) for x in paths},"stage_a_sha256":sha(a0),"probability_rows":len(predictions),"limitations":["No live odds or official selections. Fixed pinned history, no new game outcomes; 391 source-only games unresolved. Exact evaluated thresholds only. No simulation of untested lines; analytic empirical CDF/direct probabilities. Future slate limited to FBS scoreboard and exact FPI rows. No claim of full slate coverage."]}
    (out/"stage_a.json").write_text(json.dumps(a0,indent=2,allow_nan=False)+"\n")
    (out/"manifest.json").write_text(json.dumps(manifest_out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(manifest_out,indent=2,allow_nan=False),flush=True)
    print("Stage A SHA256:",sha(a0),flush=True)
if __name__=="__main__":main()
