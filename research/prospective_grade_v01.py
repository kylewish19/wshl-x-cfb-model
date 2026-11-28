"""Grade frozen prospective shadow forecasts against completed ESPN game summaries.
Score and yardage grading are research-only, not sportsbook settlement.
"""
import argparse, hashlib, json, math
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from collections import defaultdict
from shadow_price_gate_v01 import sha,time,gate,REGISTRY,EARLIEST_FREEZE

FINAL={"STATUS_FINAL","STATUS_FINAL_OVERTIME"}
def integer(value):
    if type(value) is bool: raise ValueError("boolean statistic")
    n=int(value)
    if float(value)!=n: raise ValueError("noninteger statistic")
    return n

def extract(payload,event_id):
    header=payload["header"]
    if str(header["id"])!=str(event_id):raise ValueError("wrong summary event")
    c=header["competitions"][0]
    state=c["status"]["type"]
    if not state.get("completed") or state.get("state")!="post" or state.get("name") not in FINAL:
        return {"status":"pending","reason":"not a verified normal final"}
    sides={x["homeAway"]:x for x in c["competitors"]}
    if set(sides)!={"home","away"}:raise ValueError("unexpected competitors")
    ids={str(x["id"]) for x in sides.values()}
    if len(ids)!=2:raise ValueError("duplicate team IDs")
    score={str(x["id"]):integer(x["score"]) for x in sides.values()}
    if min(score.values())<0 or len(set(score.values()))!=2:raise ValueError("invalid final score")
    yards={};issues={}
    for item in payload.get("boxscore",{}).get("teams",[]):
        tid=str(item["team"]["id"])
        if tid not in ids or tid in yards or tid in issues:raise ValueError("unmatched/duplicate boxscore team")
        stats={s["name"]:s.get("displayValue",s.get("value")) for s in item.get("statistics",[])}
        try:
            total=integer(stats["totalYards"])
            # Require components to agree, avoiding silent repairs or differing definitions.
            rush=integer(stats["rushingYards"]); passing=integer(stats["netPassingYards"])
            if total!=rush+passing or not -100<=total<=900:raise ValueError("yardage total/components disagree or out of range")
            yards[tid]=total
        except (KeyError,TypeError,ValueError) as exc:issues[tid]=str(exc)
    for tid in ids:
        if tid not in yards and tid not in issues:issues[tid]="missing team boxscore"
    return {"status":"final","kickoff":c["date"],"team_scores":score,"total_points":sum(score.values()),"team_total_offense_yards":yards,"yardage_issues":issues}

def validate_freeze(a,manifest,registry):
    if sha(a)!=manifest["stage_a_sha256"]:raise ValueError("Stage A hash mismatch")
    if a["registry_version"]!=registry["version"]:raise ValueError("registry mismatch")
    frozen=time(a["frozen_at"])
    if frozen<EARLIEST_FREEZE:raise ValueError("pre-pilot freeze")
    allowed={c["id"]:c for c in registry["candidates"]}
    events={str(x["event_id"]):x for x in manifest["supported_games"]}
    seen=set()
    for row in a["predictions"]:
        gid=row["event_id"];event=events[gid]
        model=allowed[row["model_id"]]
        if model["market"]!=row["market"] or row["threshold"] not in model["thresholds"]:raise ValueError("unsupported prediction")
        if time(row["kickoff"])!=time(event["kickoff"]) or time(row["kickoff"])<=frozen:raise ValueError("invalid frozen kickoff")
        ids={"GAME"} if row["market"]=="total_points" else {str(event["home_id"]),str(event["away_id"])}
        if row["entity_id"] not in ids:raise ValueError("entity mismatch")
        p=row["p_over"]
        if type(p) not in (int,float) or not math.isfinite(p) or not 0<=p<=1:raise ValueError("invalid probability")
        key=(gid,row["market"],row["entity_id"],row["threshold"],row["model_id"])
        if key in seen:raise ValueError("duplicate forecast")
        seen.add(key)
    return events

def grade(a,manifest,registry,finals):
    events=validate_freeze(a,manifest,registry)
    rows=[]
    for row in a["predictions"]:
        f=finals.get(row["event_id"],{"status":"pending","reason":"no summary"})
        out=dict(row)
        if f["status"]!="final":
            out.update(status="pending",reason=f.get("reason","unavailable"))
        elif time(f["kickoff"])!=time(row["kickoff"]) or set(f["team_scores"])!={str(events[row["event_id"]]["home_id"]),str(events[row["event_id"]]["away_id"])}:
            out.update(status="review",reason="actual event identity or kickoff differs")
        else:
            value=f["total_points"] if row["market"]=="total_points" else f["team_total_offense_yards"].get(row["entity_id"])
            if value is None:out.update(status="review",reason="yardage unverified")
            else:
                y=int(value>row["threshold"]);p=row["p_over"]; clipped=min(1-1e-6,max(1e-6,p))
                out.update(status="graded",actual=value,outcome=y,brier=(p-y)**2,log_loss=-(y*math.log(clipped)+(1-y)*math.log(1-clipped)),correct=int((p>=.5)==bool(y)))
        rows.append(out)
    groups=defaultdict(list)
    for row in rows:
        if row["status"]=="graded":groups[row["model_id"]].append(row)
    metrics={k:{"graded_threshold_rows":len(v),"unique_games":len({r["event_id"] for r in v}),"brier":sum(r["brier"] for r in v)/len(v),"log_loss":sum(r["log_loss"] for r in v)/len(v),"accuracy":sum(r["correct"] for r in v)/len(v)} for k,v in groups.items()}
    return {"status":"shadow_only","stage_a_sha256":sha(a),"graded_rows":sum(r["status"]=="graded" for r in rows),"pending_rows":sum(r["status"]=="pending" for r in rows),"review_rows":sum(r["status"]=="review" for r in rows),"metrics":metrics,"rows":rows,"note":"Threshold rows correlated; no official record or betting profit."}

def fetch(event_id,out):
    url="https://site.api.espn.com/apis/site/v2/sports/football/college-football/summary?"+urlencode({"event":event_id})
    with urlopen(Request(url,headers={"User-Agent":"wshlx-shadow-grading/1.0"}),timeout=40) as r:raw=r.read()
    (out/(event_id+".json")).write_bytes(raw)
    return extract(json.loads(raw),event_id),{"url":url,"sha256":hashlib.sha256(raw).hexdigest(),"retrieved_at":datetime.now(timezone.utc).isoformat()}

def main():
    p=argparse.ArgumentParser();p.add_argument("--stage-a",required=True);p.add_argument("--manifest",required=True);p.add_argument("--output",required=True);args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);raw=out/"summaries";raw.mkdir(exist_ok=True)
    load=lambda p:json.loads(Path(p).read_text())
    a,m,reg=load(args.stage_a),load(args.manifest),load(REGISTRY)
    events=validate_freeze(a,m,reg)
    finals={};sources={}
    for gid in events:
        try:finals[gid],sources[gid]=fetch(gid,raw)
        except Exception as exc:finals[gid]={"status":"pending","reason":repr(exc)}
    report=grade(a,m,reg,finals);report["sources"]=sources;report["finals"]=finals
    (out/"grading_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("rows","sources","finals")},indent=2))
if __name__=="__main__":main()
