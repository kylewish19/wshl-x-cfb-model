"""WSHL_X CFB player props: build pregame player-game features from SportsDataverse files.

One row per (player, game) in which the player took the field (appears in any box-score
category), so projections are "if he plays". Every feature is shifted: only earlier games.
No sportsbook line or price is read anywhere in this file.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

SEASONS = range(2014, 2027)
STATS = ["pass_att", "pass_cmp", "pass_yds", "pass_td", "pass_int", "rush_att", "rush_yds",
         "rush_td", "rec", "rec_yds", "rec_td", "tds", "rush_rec_yds"]
TEAM_STATS = ["pass_att", "pass_cmp", "pass_yds", "pass_td", "pass_int", "rush_att", "rush_yds", "rush_td", "pts"]


def num(s):
    return pd.to_numeric(s, errors="coerce")


def load_box(root, seasons=SEASONS):
    keep = []
    for y in seasons:
        b = pd.read_parquet(root / f"player_box/parquet/player_box_{y}.parquet")
        b["season"] = y
        keep.append(b[[c for c in ["game_id", "season", "team_id", "athlete_id", "athlete_name", "category",
                                   "completions/passingAttempts", "passingYards", "passingTouchdowns", "interceptions",
                                   "rushingAttempts", "rushingYards", "rushingTouchdowns", "receptions",
                                   "receivingYards", "receivingTouchdowns"] if c in b]])
    b = pd.concat(keep, ignore_index=True)
    b = b[b.athlete_id > 0]
    ca = b["completions/passingAttempts"].astype("string").str.extract(r"^(\d+)\s*/\s*(\d+)$")
    P, R, C = b.category.eq("passing"), b.category.eq("rushing"), b.category.eq("receiving")
    b["pass_cmp"], b["pass_att"] = num(ca[0]).where(P), num(ca[1]).where(P)
    for new, old, m in [("pass_yds", "passingYards", P), ("pass_td", "passingTouchdowns", P), ("pass_int", "interceptions", P),
                        ("rush_att", "rushingAttempts", R), ("rush_yds", "rushingYards", R), ("rush_td", "rushingTouchdowns", R),
                        ("rec", "receptions", C), ("rec_yds", "receivingYards", C), ("rec_td", "receivingTouchdowns", C)]:
        b[new] = num(b[old]).where(m)
    base = [s for s in STATS if s not in ("tds", "rush_rec_yds")]
    g = b.groupby(["game_id", "season", "team_id", "athlete_id"], sort=False)
    d = g[base].sum(min_count=0).fillna(0).reset_index()
    d["athlete_name"] = g.athlete_name.first().values
    d["tds"] = d.rush_td + d.rec_td
    d["rush_rec_yds"] = d.rush_yds + d.rec_yds
    return d


def load_games(root, seasons=SEASONS):
    t = pd.concat([pd.read_parquet(root / f"adv_team_gamelog/parquet/adv_team_gamelog_{y}.parquet",
                   columns=["game_id", "season", "week", "season_type", "start_date", "team_id", "team", "opponent_id",
                            "opponent", "is_home", "neutral_site", "points_for", "points_against"]) for y in seasons])
    t["date"] = pd.to_datetime(t.start_date, utc=True, format="ISO8601")
    for c in ("game_id", "team_id", "opponent_id"):
        t[c] = t[c].astype("int64")
    f = pd.concat([pd.read_parquet(root / f"power_index/parquet/power_index_{y}.parquet",
                   columns=["game_id", "team_id", "teampredptdiff"]) for y in seasons])
    f = f.apply(num).dropna(subset=["game_id", "team_id"]).astype({"game_id": "int64", "team_id": "int64"})
    f = f.drop_duplicates(["game_id", "team_id"], keep="last").rename(columns={"teampredptdiff": "fpi_margin"})
    t = t.drop_duplicates(["game_id", "team_id"], keep="last").merge(f, on=["game_id", "team_id"], how="left")
    return t.drop(columns="start_date"), f


def load_positions(root, seasons=SEASONS):
    out = []
    for y in seasons:
        p = root / f"cfb_rosters/parquet/cfb_rosters_{y}.parquet"
        if not p.exists():
            continue
        r = pd.read_parquet(p)
        idc = next(c for c in ("athlete_id", "player_id", "id") if c in r)
        pc = next((c for c in ("position_abbreviation", "position") if c in r), None)
        if pc:
            out.append(pd.DataFrame({"athlete_id": num(r[idc]), "season": y, "pos": r[pc].astype("string")}))
    q = pd.concat(out).dropna(subset=["athlete_id"]).astype({"athlete_id": "int64"})
    return q.drop_duplicates(["athlete_id", "season"], keep="last")


def ewm_shift(df, keys, cols, hl, suf):
    df = df.sort_values(["date", "game_id"], kind="stable")
    k = df[keys]
    sh = df.groupby(k, sort=False)[cols].shift(1)
    r = sh.groupby(k, sort=False).ewm(halflife=hl, min_periods=1).mean().droplevel(0)
    return r.add_suffix(suf).reindex(df.index)


def vacated(d, tg):
    """Recent usage share of teammates who are missing from this game.

    A regular = played in one of the team's previous two games with a real role. Missing = no row
    in this game. Receivers must also miss the next game, so a zero-catch night is not mistaken
    for an absence (a team's final game has no next game, so there one missing game is enough).
    """
    n = tg[["game_id", "team_id", "season", "date"]].sort_values(["date", "game_id"]).copy()
    n["idx"] = n.groupby(["team_id", "season"]).cumcount()
    x = d[["game_id", "team_id", "season", "athlete_id", "pg", "date", "sh_pass", "sh_rush", "sh_rec", "sh_pass_p2", "sh_rush_p2", "sh_rec_p2"]].merge(
        n[["game_id", "team_id", "idx"]], on=["game_id", "team_id"])
    for s in ("sh_pass", "sh_rush", "sh_rec"):  # usage as known after the game: half this game, half before
        x[s + "_now"] = 0.5 * x[s].fillna(0) + 0.5 * x[s + "_p2"].fillna(x[s]).fillna(0)
    have = x[["team_id", "season", "athlete_id", "idx"]].drop_duplicates()
    last = n.groupby(["team_id", "season"]).idx.max().rename("last").reset_index()
    c = pd.concat([x.assign(idx=x.idx + k, k=k) for k in (1, 2)]).sort_values("k").drop_duplicates(["team_id", "season", "athlete_id", "idx"])
    c = c.merge(have.assign(here=1), on=["team_id", "season", "athlete_id", "idx"], how="left")
    c = c.merge(have.assign(idx=have.idx - 1, nxt=1), on=["team_id", "season", "athlete_id", "idx"], how="left").merge(last, on=["team_id", "season"])
    c = c[c.here.isna() & (c.idx <= c["last"])]
    gone = c.nxt.isna()
    c["vac_pass"] = c.sh_pass_now.where((c.pg == "QB") & (c.sh_pass_now >= .4), 0)
    c["vac_rush"] = c.sh_rush_now.where(c.pg.isin(["QB", "RB"]) & (c.sh_rush_now >= .12), 0)
    c["vac_rec"] = c.sh_rec_now.where(gone & (c.sh_rec_now >= .12), 0)
    v = c.groupby(["team_id", "season", "idx"])[["vac_pass", "vac_rush", "vac_rec"]].sum().reset_index()
    return v.merge(n[["game_id", "team_id", "season", "idx"]], on=["team_id", "season", "idx"])[["game_id", "team_id", "vac_pass", "vac_rush", "vac_rec"]]


def assemble(root, upcoming=None, seasons=SEASONS):
    """upcoming: DataFrame of future team rows (same columns as load_games) plus
    a dict-free roster table chosen in predict.py; targets there are NaN."""
    box = load_box(root, seasons)
    games, _ = load_games(root, seasons)
    pos = load_positions(root, seasons)
    # keep anyone who has ever thrown, run or caught it; pure defenders and kickers add nothing
    box = box[box.groupby("athlete_id")[["pass_att", "rush_att", "rec"]].transform("sum").sum(axis=1) > 0]
    box = box.merge(pos, on=["athlete_id", "season"], how="left")
    # role from production when the roster has no position
    role = np.select([box.pass_att >= 5, box.rush_att > box.rec, box.rec > 0], ["QB", "RB", "WR"], "OT")
    p = box.pos.fillna("")
    box["pg"] = np.where(p.isin(["QB"]), "QB", np.where(p.isin(["RB", "FB", "HB", "TB"]), "RB",
                np.where(p.isin(["TE"]), "TE", np.where(p.isin(["WR"]), "WR", role))))
    if upcoming is not None:
        fut_games, fut_players = upcoming
        games = pd.concat([games, fut_games], ignore_index=True)
        box = pd.concat([box, fut_players], ignore_index=True)
        box["future"] = box.future.fillna(False).astype(bool) if "future" in box else False
    d = box.merge(games.drop(columns="season"), on=["game_id", "team_id"], how="inner")
    if "future" not in d:
        d["future"] = False
    d = d.sort_values(["date", "game_id", "team_id", "athlete_id"], kind="stable").reset_index(drop=True)

    # --- team and opponent context -------------------------------------------------
    done = d[~d.future]
    tg = done.groupby(["game_id", "team_id"], as_index=False)[[s for s in TEAM_STATS if s != "pts"]].sum()
    tg = games.merge(tg, on=["game_id", "team_id"], how="left").rename(columns={"points_for": "pts"})
    opp = tg[["game_id", "team_id", *TEAM_STATS]].rename(columns={"team_id": "opponent_id", **{s: "a_" + s for s in TEAM_STATS}})
    tg = tg.merge(opp, on=["game_id", "opponent_id"], how="left").sort_values(["date", "game_id", "team_id"]).reset_index(drop=True)
    tcols = TEAM_STATS + ["a_" + s for s in TEAM_STATS]
    roll = ewm_shift(tg, "team_id", tcols, 4, "_t")
    tg = pd.concat([tg, roll], axis=1)
    tg["team_games"] = tg.groupby(["team_id", "season"]).cumcount()
    tg["rest"] = tg.groupby("team_id").date.diff().dt.total_seconds().div(86400).clip(0, 60)
    # defence vs position: production allowed to QB / RB / WR / TE, opponent-adjusted later by the model
    vp = done.groupby(["game_id", "opponent_id", "pg"])[["rush_yds", "rec", "rec_yds", "tds"]].sum().unstack("pg", fill_value=0)
    vp.columns = [f"dvp_{s}_{g}" for s, g in vp.columns]
    vp = vp[[c for c in vp if c.split("_")[-1] in ("RB", "WR", "TE", "QB")]].reset_index().rename(columns={"opponent_id": "team_id"})
    vcols = [c for c in vp if c.startswith("dvp_")]
    tg = tg.merge(vp, on=["game_id", "team_id"], how="left").sort_values(["date", "game_id", "team_id"]).reset_index(drop=True)
    vr = ewm_shift(tg, "team_id", vcols, 4, "")
    tg[vcols] = vr[vcols]

    own = tg[["game_id", "team_id", "team_games", "rest", *[s + "_t" for s in tcols]]]
    dfn = tg[["game_id", "team_id", *["a_" + s + "_t" for s in TEAM_STATS], *vcols]].rename(
        columns={"team_id": "opponent_id", **{"a_" + s + "_t": "opp_a_" + s for s in TEAM_STATS}, **{c: "opp_" + c for c in vcols}})
    d = d.merge(own, on=["game_id", "team_id"], how="left").merge(dfn, on=["game_id", "opponent_id"], how="left")

    # --- player history ------------------------------------------------------------
    tot = tg[["game_id", "team_id", "pass_att", "rush_att", "pass_cmp"]].rename(columns={"pass_att": "T_pa", "rush_att": "T_ra", "pass_cmp": "T_pc"})
    d = d.merge(tot, on=["game_id", "team_id"], how="left")
    d["sh_pass"] = d.pass_att / d.T_pa.replace(0, np.nan)
    d["sh_rush"] = d.rush_att / d.T_ra.replace(0, np.nan)
    d["sh_rec"] = d.rec / d.T_pc.replace(0, np.nan)
    d = d.sort_values(["date", "game_id", "team_id", "athlete_id"], kind="stable").reset_index(drop=True)
    cols = STATS + ["sh_pass", "sh_rush", "sh_rec"]
    for hl in (2, 6):
        d = pd.concat([d, ewm_shift(d, "athlete_id", cols, hl, f"_p{hl}")], axis=1)
    g = d.groupby("athlete_id", sort=False)
    d = pd.concat([d, g[STATS].shift(1).add_suffix("_last"),
                   pd.concat({f"{s}_l3": g[s].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean()) for s in STATS}, axis=1)], axis=1)
    d["career_g"] = g.cumcount()
    gs = d.groupby(["athlete_id", "season"], sort=False)
    d["season_g"] = gs.cumcount()
    d = pd.concat([d, pd.concat({f"{s}_szn": gs[s].transform(lambda x: x.shift(1).expanding().mean()) for s in STATS}, axis=1)], axis=1)
    d["new_team"] = (d.team_id != g.team_id.shift(1)).astype(int)
    d["missed"] = (d.team_games - d.season_g).clip(0)
    d = d.merge(vacated(d, tg), on=["game_id", "team_id"], how="left")
    vc = ["vac_pass", "vac_rush", "vac_rec"]
    d[vc] = d[vc].fillna(0.0)
    d["yds_per_att"] = d.pass_yds_p6 / d.pass_att_p6.replace(0, np.nan)
    d["yds_per_rush"] = d.rush_yds_p6 / d.rush_att_p6.replace(0, np.nan)
    d["yds_per_rec"] = d.rec_yds_p6 / d.rec_p6.replace(0, np.nan)
    d["is_home_i"] = d.is_home.astype(float)
    d["neutral_i"] = d.neutral_site.astype(float)
    d["post_i"] = (d.season_type == 3).astype(float)
    for q in ("QB", "RB", "WR", "TE"):
        d["is_" + q] = (d.pg == q).astype(float)
    return d


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a = a.parse_args()
    d = assemble(Path(a.root))
    d.to_parquet(a.out, index=False)
    print(d.shape, d.date.max(), d.pg.value_counts().to_dict())


if __name__ == "__main__":
    main()
