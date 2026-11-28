"""Retrospective LSU–Arkansas only. Pinned pregame inputs; never a prospective or official card."""
import argparse,json,hashlib
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from prospective_stage_a_v01 import (fetch_schedule,forecasts,reference,now,REF,HISTORY_CUTOFF,BUFFER,exact,MIN_PRIOR)
from wshlx_football.cfb_features import add_pregame_elo,pregame_rest_days
from wshlx_football.cfb_backfill import cutoff_team_gamelogs
from wshlx_football.cfb_features import load_sportsdataverse_cfb,prepare_cfb_team_games,build_cfb_training_tables
from wshlx_football.ingest.sportsdataverse import ingest_sportsdataverse_cfb
from wshlx_football.features import infer_feature_columns,assert_pregame_only
from wshlx_football.model import _regressors
from shadow_price_gate_v01 import sha
# Exact team pair IDs; no sportsbook lines or odds.
PAIRS=[("LSU @ Arkansas",99,8)]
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

def retrospective_rows(team_games,games,power,events):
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
        x["feature_asof"]=HISTORY_CUTOFF
        assert (x.feature_asof<x.event_date).all()
        tables[market]=x
    assert len(tables["total_points"])==len(accepted)
    assert len(tables["team_total_offense_yards"])==2*len(accepted)
    return tables,accepted,skipped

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
        g=g[0]
        assert g["event_id"]==401856758 and g["season"]==2026 and g["season_type"]==2 and isinstance(g["week"],int) and type(g["neutral_site"]) is bool
        assert HISTORY_CUTOFF<pd.Timestamp(g["kickoff"])<pd.Timestamp(now())
        # Keep schedule identity only. No score, play, state, or boxscore inputs.
        selected.append({k:v for k,v in g.items() if k not in ("state","completed","status_name")})
    print("SCHEDULE_AUDIT",json.dumps({"selected":selected,"skipped":skipped}),flush=True)
    ingest_sportsdataverse_cfb(range(2014,2027),a.raw,ref=REF)
    layers=load_sportsdataverse_cfb(a.raw,range(2014,2027))
    history=cutoff_team_gamelogs(layers["adv_team_gamelog"],str(HISTORY_CUTOFF))
    assert history.loc[history.season==2026,"game_id"].nunique()==838
    team,games=prepare_cfb_team_games(history,layers["adv_turnover"],layers["adv_situational"],layers["adv_defensive"],layers["power_index"])
    assert games.event_date.max()<HISTORY_CUTOFF
    assert not games.event_id.eq(401856758).any()
    assert not team.event_id.eq(401856758).any()
    tables,accepted,skips=retrospective_rows(team,games,layers["power_index"],selected);skipped.extend(skips)
    assert len(accepted)==1,skipped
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
    frozen=now()
    keep=accepted
    ids={str(g["event_id"]) for g in keep}
    preds=[p for p in preds if p["event_id"] in ids];sim=[p for p in sim if p["event_id"] in ids]
    report={"status":"retrospective_only","computed_at":frozen.isoformat(),"historical_input_cutoff":str(HISTORY_CUTOFF),"date":DATE,"source_ref":REF,"schedule":keep,"schedule_sources":[meta],"skipped":skipped,"probabilities":preds,"distributions":sim,"limitations":"Computed after kickoff using pinned input cutoff; cannot prove a pregame forecast existed. Refitted original architecture, not archived production binaries. Independent marginal simulations, not joint score simulations. Rounded empirical residual draws; margin ties excluded and reported in downstream pricing. Direct challengers exact validated thresholds only. Other lines exploratory; 391 source-only games unresolved."}
    (out/"freeze.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RETROSPECTIVE_HASH",sha(report),flush=True)
    print("RETROSPECTIVE_REPORT",json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
