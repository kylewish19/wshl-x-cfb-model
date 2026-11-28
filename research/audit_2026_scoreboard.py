"""Cross-feed coverage audit (ESPN scoreboard vs ESPN-derived SportsDataverse).
Not independent-provider validation. No training or registry writes.
"""
import argparse, json, hashlib, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode
import pandas as pd
from wshlx_football.cfb_backfill import cutoff_team_gamelogs
from wshlx_football.ingest.sportsdataverse import ingest_sportsdataverse_cfb

def get_scoreboard(day, out):
    q=urlencode({"dates":day.strftime("%Y%m%d"),"groups":80,"limit":1000})
    url="https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard?"+q
    for attempt in range(3):
        try:
            with urlopen(Request(url,headers={"User-Agent":"wshlx-coverage-audit/1.0"}),timeout=40) as r:
                raw=r.read()
            payload=json.loads(raw)
            if "events" not in payload: raise ValueError("missing events")
            if len(payload["events"])>=1000: raise ValueError("potential truncation")
            (out/(day.strftime("%Y%m%d")+".json")).write_bytes(raw)
            return payload["events"],{"url":url,"sha256":hashlib.sha256(raw).hexdigest(),"count":len(payload["events"])}
        except Exception:
            if attempt==2: raise
            time.sleep(2**attempt)

def score_row(event,cutoff):
    c=event["competitions"][0]
    kickoff=pd.Timestamp(c.get("date",event["date"]))
    if kickoff>=cutoff: return None
    state=c.get("status",event.get("status",{})).get("type",{})
    if not state.get("completed",False) or state.get("state")!="post": return None
    sides={x["homeAway"]:x for x in c["competitors"]}
    if set(sides)!={"home","away"}: raise ValueError("invalid competitors")
    h,a=sides["home"],sides["away"]
    return {"game_id":int(event["id"]),"kickoff":str(kickoff),"home_id":int(h["id"]),"away_id":int(a["id"]),"home_points":int(h["score"]),"away_points":int(a["score"]),"status":state.get("name")}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True)
    p.add_argument("--ref",required=True)
    p.add_argument("--cutoff",required=True)
    a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    raw=root/"scoreboard";raw.mkdir(exist_ok=True)
    cutoff=pd.Timestamp(a.cutoff)
    manifest=ingest_sportsdataverse_cfb([2026],root/"source",ref=a.ref)
    frame=pd.read_parquet(root/"source/adv_team_gamelog/2026.parquet")
    filtered=cutoff_team_gamelogs(frame,a.cutoff)
    rows={}
    for gid,g in filtered.groupby("game_id"):
        h=g[g.is_home.astype(bool)].iloc[0]; v=g[~g.is_home.astype(bool)].iloc[0]
        rows[int(gid)]={"home_id":int(h.team_id),"away_id":int(v.team_id),"home_points":int(h.points_for),"away_points":int(v.points_for)}
    score={}; failures=[]; requests=[]; conflicts=[]
    # Query every Eastern calendar day, including weekdays, to avoid skipping moved games.
    for day in pd.date_range("2026-08-01",cutoff.tz_convert("America/New_York").date(),freq="D"):
        try:
            events,meta=get_scoreboard(day,raw); requests.append(meta)
            for e in events:
                s=score_row(e,cutoff)
                if s is None: continue
                gid=s["game_id"]
                if gid in score and score[gid]!=s: conflicts.append(gid)
                score[gid]=s
        except Exception as exc:
            failures.append({"date":str(day.date()),"error":repr(exc)})
    common=set(rows)&set(score)
    mismatch=[]
    keys=("home_id","away_id","home_points","away_points")
    for gid in sorted(common):
        if any(rows[gid][k]!=score[gid][k] for k in keys):
            mismatch.append({"game_id":gid,"source":rows[gid],"scoreboard":score[gid]})
    missing=[score[g] for g in sorted(set(score)-set(rows))]
    extra=[{"game_id":g,**rows[g]} for g in sorted(set(rows)-set(score))]
    pd.DataFrame(list(score.values())).to_csv(root/"scoreboard_finals.csv",index=False)
    report={"source_ref":a.ref,"cutoff":a.cutoff,"retrieved_at":datetime.now(timezone.utc).isoformat(),"scope":"ESPN group 80 (FBS scoreboard); FCS-only games outside scope; ESPN-derived upstream, not independent provider","source_games":len(rows),"scoreboard_final_games":len(score),"matched_games":len(common),"score_or_team_mismatches":mismatch,"missing_from_source":missing,"source_only":extra,"scoreboard_conflicts":conflicts,"failed_dates":failures,"requests":requests,"source_layers":{k:v["status"] for k,v in manifest["datasets"].items()},"status":"review_required"}
    if not failures and not conflicts and not mismatch and not missing: report["status"]="all_retrieved_fbs_scoreboard_finals_matched"
    (root/"coverage_reconciliation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("requests","missing_from_source","source_only","score_or_team_mismatches")},indent=2))
    print("Missing from source:",len(missing),"Source only:",len(extra),"Mismatches:",len(mismatch),flush=True)
    if failures or conflicts or mismatch or missing or not score: raise SystemExit(1)
if __name__=="__main__": main()
