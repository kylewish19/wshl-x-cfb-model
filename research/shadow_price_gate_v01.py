"""Shadow-only price gate for already-frozen exact-threshold probabilities.
Does not fetch odds, infer probabilities, or create official bets.
"""
import argparse, hashlib, json, math
from datetime import datetime, timezone, timedelta
from pathlib import Path

REGISTRY=Path(__file__).with_name("prospective_registry_v01.json")
MIN_PROB=.55
MIN_EV=.03
MAX_QUOTE_AGE=timedelta(minutes=30)
EARLIEST_FREEZE=datetime.fromisoformat("2026-11-28T17:34:45+00:00")
def time(s):
    t=datetime.fromisoformat(s.replace("Z","+00:00"))
    if t.tzinfo is None: raise ValueError("timezone required")
    return t.astimezone(timezone.utc)
def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(obj): return hashlib.sha256(canonical(obj)).hexdigest()
def decimal(o):
    if type(o) is not int or abs(o)<100: raise ValueError("invalid American odds")
    return 1+o/100 if o>0 else 1+100/abs(o)
def text_id(x):
    if not isinstance(x,str) or not x.strip(): raise ValueError("nonempty string ID required")
    return x
def gate(stage_a,stage_b,registry):
    if stage_a["registry_version"]!=registry["version"]: raise ValueError("wrong registry")
    if stage_b["stage_a_sha256"]!=sha(stage_a): raise ValueError("freeze hash mismatch")
    frozen=time(stage_a["frozen_at"]); priced=time(stage_b["priced_at"])
    if frozen<EARLIEST_FREEZE or priced<frozen: raise ValueError("not prospective or pricing predates freeze")
    if priced>datetime.now(timezone.utc)+timedelta(minutes=2): raise ValueError("future pricing timestamp")
    if stage_b["sportsbook"]!="FanDuel": raise ValueError("FanDuel only")
    candidates={c["id"]:c for c in registry["candidates"]}
    def key(r):
        return (text_id(r["event_id"]),text_id(r["market"]),text_id(r["entity_id"]),float(r["threshold"]))
    predictions={}
    for r in stage_a["predictions"]:
        k=key(r); model=candidates[r["model_id"]]
        if model["market"]!=k[1] or k[3] not in model["thresholds"]: raise ValueError("unvalidated threshold/model")
        if (k[1]=="total_points" and k[2]!="GAME") or (k[1]!="total_points" and k[2]=="GAME"): raise ValueError("incorrect entity scope")
        if time(r["kickoff"])<=frozen: raise ValueError("post-kickoff freeze")
        p=r["p_over"]
        if type(p) not in (int,float) or not math.isfinite(p) or not 0<=p<=1: raise ValueError("invalid probability")
        if (k,r["model_id"]) in predictions: raise ValueError("duplicate frozen prediction")
        predictions[k,r["model_id"]]=r
    quotes={}
    for q in stage_b["quotes"]:
        k=key(q); side=q["side"]
        if side not in ("over","under"): raise ValueError("unsupported side")
        if q["sportsbook"]!="FanDuel": raise ValueError("non-FanDuel quote")
        text_id(q["evidence_id"])
        captured=time(q["captured_at"])
        if not frozen<=captured<=priced or priced-captured>MAX_QUOTE_AGE: raise ValueError("stale or pre-freeze quote")
        decimal(q["american_odds"])
        if (k,side) in quotes: raise ValueError("duplicate quote")
        quotes[k,side]=q
    rows=[]
    for (k,m),r in predictions.items():
        for side in ("over","under"):
            q=quotes.get((k,side))
            if q is None: continue
            if priced>=time(r["kickoff"]): raise ValueError("post-kickoff pricing")
            p=r["p_over"] if side=="over" else 1-r["p_over"]
            d=decimal(q["american_odds"]); ev=p*d-1
            rows.append({"event_id":k[0],"market":k[1],"entity_id":k[2],"threshold":k[3],"model_id":m,"side":side,"probability":p,"american_odds":q["american_odds"],"break_even":1/d,"ev":ev,"evidence_id":q["evidence_id"],"status":"eligible_shadow" if p>=MIN_PROB and ev>=MIN_EV-1e-12 else "pass"})
    # Keep one alternate per model, game and market, including both teams in yardage.
    # This is a research diagnostic, not a staking or official selection system.
    seen=set()
    for r in sorted(rows,key=lambda r:(-r["ev"],-r["probability"],r["event_id"],r["entity_id"],r["threshold"],r["side"])):
        if r["status"]!="eligible_shadow": continue
        k=(r["model_id"],r["event_id"],r["market"])
        if k in seen:r["status"]="correlated_pass"
        else:seen.add(k)
    return {"status":"shadow_only","stage_a_sha256":sha(stage_a),"stage_b_sha256":sha(stage_b),"priced_at":stage_b["priced_at"],"policy":{"minimum_probability":MIN_PROB,"minimum_ev":MIN_EV,"max_quote_age_minutes":30,"official_quality_gate":"not evaluated; all outputs shadow only"},"rows":rows}
def main():
    p=argparse.ArgumentParser();p.add_argument("--stage-a",required=True);p.add_argument("--stage-b",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    load=lambda f:json.loads(Path(f).read_text())
    report=gate(load(a.stage_a),load(a.stage_b),load(REGISTRY))
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
