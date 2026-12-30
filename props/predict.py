"""Odds-blind prop picks for upcoming games. Freezes a JSON card with a hash.

Lines are the model's own reference numbers (nearest half to the projected median) plus a ladder,
so FanDuel prices can be checked afterwards without changing anything here.
"""
import argparse, hashlib, json, unicodedata
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np, pandas as pd
from build import assemble, STATS
from model import eligible

LADDER = {"pass_yds": [149.5, 174.5, 199.5, 224.5, 249.5, 274.5, 299.5], "pass_cmp": [14.5, 16.5, 18.5, 20.5, 22.5, 24.5], "pass_att": [22.5, 25.5, 28.5, 31.5, 34.5, 37.5],
          "pass_td": [0.5, 1.5, 2.5], "pass_int": [0.5, 1.5], "rush_yds": [24.5, 39.5, 49.5, 59.5, 74.5, 99.5], "rush_att": [7.5, 9.5, 11.5, 13.5, 15.5, 17.5],
          "rec": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5], "rec_yds": [14.5, 24.5, 39.5, 49.5, 59.5, 74.5, 99.5], "rush_rec_yds": [39.5, 59.5, 74.5, 99.5], "tds": [0.5, 1.5]}


def key(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower()
    return " ".join(t for t in n.replace(".", "").replace("'", "").replace("-", " ").split() if t not in ("jr", "sr", "ii", "iii", "iv", "v"))


def upcoming(root, sched, ids, avail):
    s = pd.read_parquet(sched); s = s[s.game_id.isin(ids)]
    log = pd.read_parquet(root / "adv_team_gamelog/parquet/adv_team_gamelog_2026.parquet")
    names = log.drop_duplicates("team_id", keep="last").assign(t=lambda x: x.team_id.astype(int)).set_index("t").team.to_dict()
    f = pd.read_parquet(root / "power_index/parquet/power_index_2026.parquet")
    f = f.assign(g=pd.to_numeric(f.game_id), t=pd.to_numeric(f.team_id)).set_index(["g", "t"]).teampredptdiff.astype(float).to_dict()
    box = pd.read_parquet(root / "player_box/parquet/player_box_2026.parquet")
    box = box[(box.athlete_id > 0) & box.category.isin(["passing", "rushing", "receiving"])]
    dates = log.assign(g=log.game_id.astype("int64"), t=log.team_id.astype("int64"), d=pd.to_datetime(log.start_date, utc=True, format="ISO8601"))[["g", "t", "d"]]
    gr, pr, notes = [], [], []
    for r in s.itertuples():
        for t, o, home in ((int(r.home_id), int(r.away_id), True), (int(r.away_id), int(r.home_id), False)):
            gr.append(dict(game_id=int(r.game_id), season=2026, week=int(r.week), season_type=3, team_id=t, team=names[t], opponent_id=o, opponent=names[o],
                           is_home=home, neutral_site=bool(r.neutral_site), date=pd.Timestamp(r.start_date), fpi_margin=f.get((int(r.game_id), t), np.nan)))
            a = avail.get(names[t], {}); out, inn = {key(x) for x in a.get("out", [])}, {key(x) for x in a.get("in", [])}
            last = set(dates[dates.t == t].sort_values("d").g.tail(3))
            b = box[box.team_id == t]
            pool = b[b.game_id.isin(last) | b.athlete_name.map(key).isin(inn)].drop_duplicates("athlete_id", keep="last")
            seen = set(b.athlete_name.map(key))
            notes += [f"{names[t]}: '{x}' not found in 2026 box scores" for x in sorted((out | inn) - seen)]
            for p in pool.itertuples():
                if key(p.athlete_name) not in out:
                    pr.append(dict(game_id=int(r.game_id), season=2026, team_id=t, athlete_id=int(p.athlete_id), athlete_name=p.athlete_name, future=True))
    fp = pd.DataFrame(pr)
    from build import load_positions
    fp = fp.merge(load_positions(root, [2026]), on=["athlete_id", "season"], how="left")
    q = fp.pos.fillna("")
    fp["pg"] = np.where(q == "QB", "QB", np.where(q.isin(["RB", "FB"]), "RB", np.where(q == "TE", "TE", np.where(q == "WR", "WR", "OT"))))
    return pd.DataFrame(gr), fp, notes


def main():
    a = argparse.ArgumentParser()
    for x in ("root", "schedule", "bundle", "avail", "out"): a.add_argument("--" + x, required=True)
    a.add_argument("--games", required=True); a.add_argument("--status", default="test picks - not official"); a = a.parse_args()
    root = Path(a.root); av = json.load(open(a.avail)); ids = [int(x) for x in a.games.split(",")]
    fg, fp, notes = upcoming(root, a.schedule, ids, av["teams"])
    now = datetime.now(timezone.utc)
    assert (fg.date > now).all(), "a requested game has already kicked off"
    d = assemble(root, (fg, fp)); B = joblib.load(a.bundle)
    hist = d[~d.future & (d.season == 2026)]
    # opponent rank: production allowed per game this season among FBS-size samples (1 = gives up the most)
    allow = hist[hist.pg.isin(["QB", "RB", "WR", "TE"])].groupby(["opponent_id", "game_id", "pg"])[["pass_yds", "rush_yds", "rec", "rec_yds", "tds"]].sum().reset_index()
    fbs = set(pd.read_parquet(a.schedule).query("home_division=='fbs'").home_id.astype(int))
    allow = allow[allow.opponent_id.isin(fbs)].groupby(["pg", "opponent_id"])[["pass_yds", "rush_yds", "rec", "rec_yds", "tds"]].mean()
    rk = allow.groupby("pg").rank(ascending=False, method="min")
    rows = []
    f = d[d.future]
    for stat, b in B["props"].items():
        e = f[eligible(f, b["rule"])]
        if e.empty: continue
        mu = b["model"].predict(e[B["features"]])
        for r, m in zip(e.itertuples(), mu):
            med = b["dist"].median(m)
            if stat == "tds": line = 0.5
            else:
                c = [np.floor(med) - .5, np.floor(med) + .5, np.floor(med) + 1.5]
                line = float(max(.5, min(c, key=lambda x: abs(b["dist"].over(m, x) - .5))))
            past = hist[hist.athlete_id == r.athlete_id].sort_values("date").tail(10)
            v = past[stat].tolist()
            col = {"pass_yds": "pass_yds", "pass_cmp": "pass_yds", "pass_att": "pass_yds", "pass_td": "tds", "rush_yds": "rush_yds", "rush_att": "rush_yds", "rec": "rec", "rec_yds": "rec_yds", "rush_rec_yds": "rush_yds", "tds": "tds"}.get(stat)
            try: rank = int(rk.loc[(r.pg, r.opponent_id), col]) if col and not (stat == "pass_td") else None
            except KeyError: rank = None
            rows.append(dict(game_id=int(r.game_id), kickoff=str(r.date), team=r.team, opponent=r.opponent, player=r.athlete_name, athlete_id=int(r.athlete_id), pos=r.pg,
                             stat=stat, prop=b["label"], projection=round(float(m), 2), median=round(med, 1), ref_line=line, p_over=round(b["dist"].over(m, line), 4),
                             ladder={str(x): round(b["dist"].over(m, x), 4) for x in LADDER[stat]}, last10=[round(x) for x in v], season_avg=round(float(getattr(r, stat + "_szn")), 1),
                             question=key(r.athlete_name) in {key(x) for x in av["teams"].get(r.team, {}).get("question", [])}, games=int(r.season_g), missed=int(r.missed), opp_rank=rank))
    card = {"status": a.status, "model": B.get("version", "cfb-props-v1"), "trained_through": B["trained_through"], "frozen_at": now.isoformat(),
            "availability": av, "notes": notes, "picks": sorted(rows, key=lambda x: (x["kickoff"], x["team"], x["stat"], -x["projection"]))}
    card["sha256"] = hashlib.sha256(json.dumps(card["picks"], sort_keys=True).encode()).hexdigest()
    p = Path(a.out); assert not p.exists(), "a frozen card is never overwritten"
    p.write_text(json.dumps(card, indent=1)); print(len(rows), "picks", card["sha256"][:12], notes)


if __name__ == "__main__":
    main()
