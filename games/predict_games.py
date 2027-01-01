"""Odds-blind game picks (winner, spread, total, team yards) from the retrained v0.2.0 models.
Same architecture and settings as the original; only the data is newer."""
import argparse, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from prospective_stage_a_v01 import new_rows
from wshlx_football.cfb_features import load_sportsdataverse_cfb, prepare_cfb_team_games


def main():
    a = argparse.ArgumentParser()
    for x in ("filtered", "power", "schedule", "models", "games", "out", "status"): a.add_argument("--" + x, required=True)
    a = a.parse_args(); ids = [int(x) for x in a.games.split(",")]
    L = load_sportsdataverse_cfb(a.filtered, range(2014, 2027))
    team, games = prepare_cfb_team_games(L["adv_team_gamelog"], L["adv_turnover"], L["adv_situational"], L["adv_defensive"], L["power_index"])
    s = pd.read_parquet(a.schedule); s = s[s.game_id.isin(ids)]
    now = datetime.now(timezone.utc)
    ev = [dict(event_id=int(r.game_id), kickoff=r.start_date, home_id=int(r.home_id), away_id=int(r.away_id), neutral_site=bool(r.neutral_site), week=int(r.week), season_type=3)
          for r in s.itertuples() if pd.Timestamp(r.start_date) > now]
    tables, ok, skipped = new_rows(team, games, pd.read_parquet(a.power), ev)
    M = {m: joblib.load(Path(a.models) / f"cfb_{m}_v0.2.0.joblib") for m in tables}
    P = {m: (t, M[m].predict(t), M[m].simulate(t, 10000)) for m, t in tables.items()}
    nm = team.sort_values("event_date").drop_duplicates("team_id", keep="last").set_index("team_id").team.to_dict()
    out = []
    for g in ok:
        r = {"game_id": g["event_id"], "kickoff": g["kickoff"], "home": nm[g["home_id"]], "away": nm[g["away_id"]]}
        for m in ("home_margin", "total_points"):
            t, p, d = P[m]; i = int(np.flatnonzero(t.event_id.to_numpy() == g["event_id"])[0]); d = np.rint(d[i])
            if m == "home_margin":
                r["home_margin"] = round(float(p[i]), 1); w = (d > 0).sum(); r["home_win"] = round(float(w / ((d != 0).sum())), 4)
                r["home_cover"] = {str(x): round(float((d > -x).mean()), 4) for x in np.arange(-24.5, 25, 1)}
            else:
                r["total"] = round(float(p[i]), 1); r["over"] = {str(x): round(float((d > x).mean()), 4) for x in np.arange(30.5, 80, 1)}
        t, p, d = P["team_total_offense_yards"]
        for side in ("home", "away"):
            i = int(np.flatnonzero((t.event_id.to_numpy() == g["event_id"]) & (t.entity_id.astype(str).to_numpy() == str(g[side + "_id"])))[0])
            r[side + "_yards"] = round(float(p[i])); r[side + "_yards_over"] = {str(x): round(float((d[i] > x).mean()), 4) for x in np.arange(249.5, 551, 25)}
        out.append(r)
    card = {"status": a.status, "model": "cfb v0.2.0 architecture, retrained", "trained_through": str(team.event_date.max()), "frozen_at": datetime.now(timezone.utc).isoformat(), "skipped": skipped, "games": out}
    card["sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    p = Path(a.out); assert not p.exists(); p.write_text(json.dumps(card, indent=1)); print(skipped)
    for r in out: print(f"{r['away']} vs {r['home']}: home margin {r['home_margin']:+} home win {r['home_win']:.0%} total {r['total']} yards {r['away_yards']}/{r['home_yards']}")


if __name__ == "__main__":
    main()
