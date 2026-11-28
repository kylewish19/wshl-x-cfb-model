"""Stage B integration. Requires separately captured FanDuel quotes.
Never places wagers; no official ledger updates; no historical price reconstruction.
"""
import argparse,json,math
from pathlib import Path
from datetime import datetime,timezone,timedelta
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from shadow_price_gate_v01 import gate,sha,time,REGISTRY
from prospective_grade_v01 import validate_freeze

def now():return datetime.now(timezone.utc)
def key(r):
    return (r["event_id"],r["market"],r["entity_id"],float(r["threshold"]))
def scheduled(event):
    url="https://site.api.espn.com/apis/site/v2/sports/football/college-football/summary?"+urlencode({"event":event["event_id"]})
    with urlopen(Request(url,headers={"User-Agent":"wshlx-stage-b/1.0"}),timeout=20) as response:
        body=json.load(response)
    header=body["header"]
    c=header["competitions"][0]
    status=c["status"]["type"]
    sides={x["homeAway"]:str(x["id"]) for x in c["competitors"]}
    return (str(header["id"])==str(event["event_id"]) and sides=={"home":str(event["home_id"]),"away":str(event["away_id"])} and time(c["date"])==time(event["kickoff"]) and status.get("state")=="pre" and status.get("name")=="STATUS_SCHEDULED" and status.get("completed") is False)

def run(a,manifest,registry,quotes,check=scheduled,clock=now):
    events=validate_freeze(a,manifest,registry)
    if not isinstance(quotes,list):raise ValueError("quotes must be a list")
    known={key(p) for p in a["predictions"]}
    seen=set(); accepted=[]; rejected=[]; verified={}
    for q in quotes:
        reason=None
        try:
            k=key(q)
            side=q["side"]
            if q.get("sportsbook")!="FanDuel":raise ValueError("FanDuel only")
            if side not in ("over","under"):raise ValueError("unsupported side")
            if k not in known:raise ValueError("no exact frozen threshold/entity")
            if (k,side) in seen:raise ValueError("duplicate quote")
            seen.add((k,side))
            if not isinstance(q.get("evidence_id"),str) or not q["evidence_id"].strip():raise ValueError("missing source evidence reference")
            captured=time(q["captured_at"])
            t=clock()
            if not time(a["frozen_at"])<=captured<=t or t-captured>timedelta(minutes=30):raise ValueError("outside post-freeze quote window")
            if t+timedelta(minutes=2)>=time(events[k[0]]["kickoff"]):raise ValueError("kickoff passed or inside two-minute pricing buffer")
            if type(q["american_odds"]) is not int or abs(q["american_odds"])<100:raise ValueError("invalid American odds")
            if k[0] not in verified:verified[k[0]]=bool(check(events[k[0]]))
            if not verified[k[0]]:raise ValueError("game not verified scheduled")
            accepted.append(q)
        except (KeyError,ValueError,TypeError,OSError) as exc:reason=str(exc)
        if reason:rejected.append({"quote":q,"reason":reason})
    # Timestamp the actual invocation after status checks. Never backdate pricing.
    priced=clock()
    safe=[]
    for q in accepted:
        if priced+timedelta(minutes=2)>=time(events[q["event_id"]]["kickoff"]) or priced-time(q["captured_at"])>timedelta(minutes=30):
            rejected.append({"quote":q,"reason":"expired during verification"})
        else:safe.append(q)
    b={"stage_a_sha256":sha(a),"priced_at":priced.isoformat(),"sportsbook":"FanDuel","quotes":safe}
    report=gate(a,b,registry)
    report.update({"quoted_rows":len(quotes),"accepted_quotes":len(safe),"rejected_quotes":rejected,"unpriced_prediction_rows":sum(not any(key(p)==key(q) for q in safe) for p in a["predictions"]),"eligible_shadow_rows":sum(r["status"]=="eligible_shadow" for r in report["rows"]),"source_note":"Quote timestamps and evidence references supplied by operator; not independently authenticated by this software. No wagers or official records."})
    return b,report

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--stage-a",required=True);ap.add_argument("--manifest",required=True);ap.add_argument("--quotes",required=True);ap.add_argument("--output",required=True);args=ap.parse_args()
    load=lambda p:json.loads(Path(p).read_text())
    b,r=run(load(args.stage_a),load(args.manifest),load(REGISTRY),load(args.quotes))
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    (out/"stage_b.json").write_text(json.dumps(b,indent=2,allow_nan=False)+"\n")
    (out/"price_report.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k not in ("rows","rejected_quotes")},indent=2))
if __name__=="__main__":main()
