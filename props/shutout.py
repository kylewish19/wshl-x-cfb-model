"""Chance a receiver is shut out (no catch). Box scores only list players who caught one, so the prop
models never see those nights and run high on small-role receivers. This scales the chance down afterwards.
It never changes a frozen card; it writes a separate file the chart reads. Fitted on 2016-2025, checked on 2026."""
import argparse, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

WIN = 6
def X(f): return np.c_[np.log(f.avg), f.gap, f.pg == "RB"].astype(float)

def history(d):
    d = d[(d.season >= 2016) & d.pg.isin(["WR", "TE", "RB"]) & (d.rec > 0)].sort_values(["athlete_id", "season", "team_games"]); R = []
    for (t, s, a), x in d.groupby(["team_id", "season", "athlete_id"]):
        have = dict(zip(x.team_games.astype(int), x.rec.astype(float))); G = sorted(have)
        if len(G) < 4: continue
        for i in range(G[0] + 3, G[-1] + 1):
            prev = [have.get(j) for j in range(max(G[0], i - WIN), i)]
            if prev[-1] is None or (i not in have and i + 1 not in have): continue   # two straight misses is treated as an injury
            k = [p for p in prev if p is not None]; R.append((s, x.pg.iloc[0], np.mean(k), 1 - len(k) / len(prev), int(i not in have)))
    return pd.DataFrame(R, columns="season pg avg gap zero".split())

def main():
    a = argparse.ArgumentParser()
    for x in ("data", "card", "out"): a.add_argument("--" + x, required=True)
    a = a.parse_args(); d = pd.read_parquet(a.data, columns=["season", "team_id", "athlete_id", "pg", "rec", "team_games", "future"] if "future" in pd.read_parquet(a.data).columns else ["season", "team_id", "athlete_id", "pg", "rec", "team_games"])
    h = history(d); tr, te = h[h.season < 2026], h[h.season == 2026]; m = LogisticRegression(C=100).fit(X(tr), tr.zero)
    print("2026 check: said", round(m.predict_proba(X(te))[:, 1].mean(), 3), "actual", round(te.zero.mean(), 3))
    c = json.load(open(a.card)); cur = d[d.season == 2026]; last = cur.groupby("team_id").team_games.max(); out = {}
    for p in c["picks"]:
        if p["stat"] not in ("rec", "rec_yds"): continue
        x = cur[(cur.athlete_id == p["athlete_id"]) & (cur.rec > 0)].sort_values("team_games").tail(WIN)
        if x.empty: continue
        n = int(last[x.team_id.iloc[-1]]); first = int(cur[(cur.athlete_id == p["athlete_id"]) & (cur.rec > 0)].team_games.min()); w = [g for g in range(max(first, n - WIN + 1), n + 1)]
        k = x[x.team_games.isin(w)]
        f = pd.DataFrame([dict(pg=p["pos"], avg=(k if len(k) else x).rec.astype(float).mean(), gap=1 - len(k) / len(w))]); out[p["athlete_id"]] = round(float(m.predict_proba(X(f))[0, 1]), 3)
    json.dump({"note": "chance of no catch, applied to catch, receiving yard and receiver TD chances in the chart", "players": out}, open(a.out, "w"), indent=1); print(len(out))
if __name__ == "__main__": main()
