"""Stage B: compare a frozen prop card with FanDuel prices. Never changes the card."""
import argparse, json, sys, hashlib
import joblib, pandas as pd
from predict import key
def imp(a): return -a / (100 - a) if a < 0 else 100 / (100 + a)
def dec(a): return 1 + (100 / -a if a < 0 else a / 100)
def run(card, odds, bundle):
    c = json.load(open(card)); o = json.load(open(odds)); B = joblib.load(bundle)["props"]
    assert hashlib.sha256(json.dumps(c["picks"], sort_keys=True).encode()).hexdigest() == c["sha256"]
    P = {(key(p["player"]), p["stat"]): p for p in c["picks"]}; rows, miss = [], set()
    for x in o["prices"]:
        p = P.get((key(x["player"]), x["stat"]))
        if not p: miss.add((x["player"], x["stat"])); continue
        q = B[p["stat"]]["dist"].over(p["projection"], x["line"]); v = p["last10"]
        mk = None
        if x.get("under") is not None: a, b = imp(x["over"]), imp(x["under"]); mk = a / (a + b)
        for side, pr, pp, m in (("Over", x["over"], q, mk), ("Under", x.get("under"), 1 - q, None if mk is None else 1 - mk)):
            if pr is None: continue
            h = sum((t > x["line"]) if side == "Over" else (t < x["line"]) for t in v)
            rows.append(dict(player=p["player"], team=p["team"], stat=p["stat"], side=side, line=x["line"], price=pr, model=round(pp, 4), need=round(imp(pr), 4), edge=round(pp - imp(pr), 4), ev=round(pp * dec(pr) - 1, 4),
                             fair_market=None if m is None else round(m, 4), hit=h, n=len(v), projection=p["projection"], rank=p["opp_rank"], question=bool(p.get("question")), main=x.get("under") is not None))
    return pd.DataFrame(rows), miss
if __name__ == "__main__":
    a = argparse.ArgumentParser(); [a.add_argument("--" + x, required=True) for x in ("card", "odds", "bundle", "out")]; a = a.parse_args()
    d, miss = run(a.card, a.odds, a.bundle); d.to_csv(a.out, index=False); print(len(d), "priced; no pick for", sorted(miss))
