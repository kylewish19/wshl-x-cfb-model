"""Grade a frozen prop card. The card is never edited; grades go to a new file.
A player with no box-score row did not record a play: marked VOID, not a loss."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from build import load_box

a = argparse.ArgumentParser()
for x in ("card", "root", "out"): a.add_argument("--" + x, required=True)
a = a.parse_args()
c = json.load(open(a.card))
assert hashlib.sha256(json.dumps(c["picks"], sort_keys=True).encode()).hexdigest() == c["sha256"], "card was changed after it was frozen"
box = load_box(Path(a.root), [2026]).set_index(["game_id", "athlete_id"]); done = set(box.index.get_level_values(0))
rows, legs = [], []
for p in c["picks"]:
    k = (p["game_id"], p["athlete_id"]); r = {x: p[x] for x in ("game_id", "player", "team", "stat", "prop", "projection", "median")}
    if p["game_id"] not in done: r["result"] = "PENDING"; rows.append(r); continue
    if k not in box.index: r["result"] = "VOID"; rows.append(r); continue
    y = float(box.loc[k, p["stat"]]); r.update(result="GRADED", actual=y, miss=round(y - p["projection"], 2)); rows.append(r)
    n = len(p["last10"])
    for l, q in p["ladder"].items():
        l = float(l); legs.append(dict(player=p["player"], stat=p["stat"], line=l, chance=q, hit=bool(y > l), last10=sum(x > l for x in p["last10"]) / max(n, 1), n=n))
g = pd.DataFrame([r for r in rows if r["result"] == "GRADED"]); L = pd.DataFrame(legs); out = {"card": Path(a.card).name, "sha256": c["sha256"], "counts": pd.Series([r["result"] for r in rows]).value_counts().to_dict()}
if len(g):
    out["average_miss"] = g.assign(m=g.miss.abs()).groupby("stat").m.mean().round(2).to_dict()
    L["band"] = (L.chance * 10).astype(int).clip(0, 9); out["said_vs_hit"] = {f"{b*10}-{b*10+10}%": {"n": len(t), "said": round(t.chance.mean(), 3), "hit": round(t.hit.mean(), 3)} for b, t in L.groupby("band")}
    s = L[(L.chance >= .8) & (L.last10 >= .8) & (L.n >= 8) & (L.stat != "pass_int")].sort_values("line").groupby(["player", "stat"]).tail(1)
    out["no_sweat"] = {"hit": int(s.hit.sum()), "of": len(s), "misses": s[~s.hit][["player", "stat", "line"]].to_dict("records")}
out["rows"] = rows; Path(a.out).write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k != "rows"})
