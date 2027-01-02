"""Pick chart workbook (NBA/NFL layout): no sweat legs, props + last 10, alternate numbers, matchups, games, test results."""
import json, sys, collections
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter as L
R = "/home/claude/wshl-x-cfb-model/data/"
SHORT = {"Miami Hurricanes": "Miami", "Utah Utes": "Utah", "Florida Gators": "Florida", "Nebraska Cornhuskers": "Nebraska", "SMU Mustangs": "SMU", "UCLA Bruins": "UCLA", "USC Trojans": "USC",
 "Ole Miss Rebels": "Ole Miss", "Baylor Bears": "Baylor", "Missouri Tigers": "Missouri", "Iowa Hawkeyes": "Iowa", "Notre Dame Fighting Irish": "Notre Dame", "BYU Cougars": "BYU", "Georgia Bulldogs": "Georgia",
 "Texas Longhorns": "Texas", "Wake Forest Demon Deacons": "Wake Forest", "Oklahoma Sooners": "Oklahoma", "Wisconsin Badgers": "Wisconsin", "Memphis Tigers": "Memphis", "Louisiana Tech Bulldogs": "Louisiana Tech",
 "Ohio Bobcats": "Ohio", "North Dakota State Bison": "North Dakota State", "Iowa State Cyclones": "Iowa State", "LSU Tigers": "LSU"}
U = {"pass_yds": "passing yards", "pass_cmp": "completions", "pass_att": "pass attempts", "pass_td": "passing TDs", "pass_int": "interceptions", "rush_yds": "rushing yards", "rush_att": "rush attempts",
     "rec": "receptions", "rec_yds": "receiving yards", "rush_rec_yds": "rush + rec yards", "tds": "TDs"}
HEAD, YEL, GRN, RED = (PatternFill("solid", fgColor=c) for c in ("1F2A44", "FFF2B3", "CFEBD3", "F6D0CC"))
# usage: build_chart.py OUT REPORT "props.json|games.json|status" [more sets]   (paths under data/)
props, gm = [], []
for a in sys.argv[3:]:
    pf, gf, st = a.split("|")
    for src, dst, k in ((pf, props, "picks"), (gf, gm, "games")):
        x = json.load(open(R + src))[k]; [r.update(st=st) for r in x]; dst += x
for x in props + gm:
    if x["game_id"] == 401874321: x["kickoff"] = "2027-01-02T21:00:00Z"   # Rose Bowl, postponed from Friday
props[:] = [x for x in props if pd.Timestamp(x["kickoff"]) > pd.Timestamp.now(tz="UTC")]; gm[:] = [x for x in gm if pd.Timestamp(x["kickoff"]) > pd.Timestamp.now(tz="UTC")]
# receivers can be shut out, which box scores never show the prop models: scale those chances down (props/shutout.py)
import os
for a in sys.argv[3:]:
    sf = R + a.split("|")[0].replace("-props.json", "-shutout.json")
    if os.path.exists(sf):
        z = json.load(open(sf))["players"]; ids = {(x["game_id"], x["athlete_id"]) for x in json.load(open(R + a.split("|")[0]))["picks"]}
        for p in props:
            q = z.get(str(p["athlete_id"]))
            if q and (p["game_id"], p["athlete_id"]) in ids and (p["stat"] in ("rec", "rec_yds") or p["stat"] == "tds" and p["pos"] in ("WR", "TE")):
                p["ladder"] = {k: v * (1 - q) for k, v in p["ladder"].items()}
for x in props + gm: x["kickoff"] = str(pd.Timestamp(x["kickoff"]))
gm.sort(key=lambda g: g["kickoff"])
G = {g["game_id"]: g for g in gm}
def when(k): return pd.Timestamp(k).tz_convert("America/New_York").strftime("%a %b %-d, %-I:%M %p")
def gname(i): return f"{SHORT[G[i]['away']]} vs {SHORT[G[i]['home']]}"
def fair(p): p = min(max(p, .01), .99); return round(-100 * p / (1 - p)) if p >= .5 else round(100 * (1 - p) / p)
def num(s, l): return "Anytime TD" if s == "tds" and l == .5 else f"{int(l + .5)}+ {U[s]}"
def ok(c, p): return f'=IF({c}="","",IF(IF({c}<0,-{c}/(100-{c}),100/(100+{c}))<{p},"Yes","No, too expensive"))'
props.sort(key=lambda p: (p["kickoff"], p["game_id"], p["team"], p["player"]))
wb = Workbook(); wb.remove(wb.active)
def sheet(name, cols, rows, widths, fmts={}, rank=None, yellow=()):
    ws = wb.create_sheet()
    ws.title = name; ws.append(cols)
    for r in rows: ws.append(r)
    for c in ws[1]: c.fill, c.font, c.alignment = HEAD, Font(bold=True, color="FFFFFF"), Alignment(wrap_text=True, vertical="center")
    for i, w in enumerate(widths, 1): ws.column_dimensions[L(i)].width = w
    for r in range(2, ws.max_row + 1):
        for c, f in fmts.items(): ws.cell(r, c).number_format = f
        for c in yellow: ws.cell(r, c).fill = YEL
        if rank:
            v = ws.cell(r, rank).value
            if isinstance(v, int): ws.cell(r, rank).fill = GRN if v <= 35 else RED if v >= 100 else PatternFill()
    ws.freeze_panes = "B2"; ws.auto_filter.ref = ws.dimensions
    return ws
# 1. No sweat: nobody questionable, and nobody whose own starting QB is questionable (lesson of Dec 31, SMU)
QB_DOUBT = {p["team"] for p in props if p.get("question") and p["pos"] == "QB"}
for a in sys.argv[3:]: QB_DOUBT |= set(json.load(open(R + a.split("|")[0])).get("availability", {}).get("qb_notes", {}))   # first-time, hurt or rotating starters
legs = []
for p in props:
    v = p["last10"]
    if len(v) < 8 or p["stat"] == "pass_int" or p.get("question") or p["team"] in QB_DOUBT: continue
    b = [(float(l), q, sum(x > float(l) for x in v)) for l, q in p["ladder"].items() if q >= .8 and sum(x > float(l) for x in v) / len(v) >= .8]
    if b: legs.append((p, *b[-1]))
legs.sort(key=lambda t: (t[0]["kickoff"][:13], -t[1 + 1]))
rows = [[f"{p['player']} {num(p['stat'], l)}", q, None, None, f"{h} of {len(p['last10'])}", fair(q), p["opp_rank"], p["projection"], ", ".join(map(str, p["last10"])), gname(p["game_id"]), when(p["kickoff"]), "Questionable" if p.get("question") else p["st"]] for p, l, q, h in legs]
for i, r in enumerate(rows, 2): r[3] = ok(f"C{i}", f"B{i}")
sheet("No sweat legs", ["Leg", "Our chance", "FanDuel price (type it in)", "Good price?", "Hit in last 10", "Fair price", "Matchup rank", "Projection", "Last 10 games (oldest to newest)", "Game", "Kickoff (ET)", "Status"],
      rows, [36, 10, 14, 16, 11, 10, 10, 11, 36, 24, 21, 17], {2: "0%", 3: "+0;-0", 6: "+0;-0", 8: "0.0"}, rank=7, yellow=(3,))
# 2. Props
rows = [[p["player"], p["prop"], p["projection"], None, None, p["median"], p["season_avg"], ", ".join(map(str, p["last10"])), p["opp_rank"], p["pos"], SHORT[p["team"]], SHORT[p["opponent"]], when(p["kickoff"]), "Questionable" if p.get("question") else p["st"]] for p in props if p["stat"] != "tds"]
for i, r in enumerate(rows, 2): r[4] = f'=IF(D{i}="","",IF(F{i}>D{i},"Over",IF(F{i}<D{i},"Under","No lean")))'
sheet("Props and last 10", ["Player", "Prop", "Projection", "FanDuel line (type it in)", "Model side", "Midpoint", "Season avg", "Last 10 games (oldest to newest)", "Matchup rank", "Pos", "Team", "Opponent", "Kickoff (ET)", "Status"],
      rows, [24, 18, 11, 14, 10, 10, 10, 38, 10, 6, 18, 18, 21, 17], {3: "0.0", 4: "0.0", 6: "0.0", 7: "0.0"}, rank=9, yellow=(4,))
# 3. Alternate numbers
rows = []
for p in props:
    for l, q in p["ladder"].items():
        l = float(l)
        if .08 <= q <= .97: rows.append([p["player"], num(p["stat"], l), q, None, None, fair(q), f"{sum(x > l for x in p['last10'])} of {len(p['last10'])}", p["opp_rank"], gname(p["game_id"]), "Questionable" if p.get("question") else p["st"]])
for i, r in enumerate(rows, 2): r[4] = ok(f"D{i}", f"C{i}")
sheet("Alternate numbers", ["Player", "Number", "Our chance", "FanDuel price (type it in)", "Good price?", "Fair price", "Hit in last 10", "Matchup rank", "Game", "Status"], rows, [24, 24, 10, 14, 16, 10, 11, 10, 26, 17], {3: "0%", 4: "+0;-0", 6: "+0;-0"}, rank=8, yellow=(4,))
# 4. Games
rows = []
note = {401874432: 'Wisconsin QB Colton Joseph may play one half; Oklahoma without WRs Sategna and Harris', 401874433: 'Both starting QBs are first-timers; the model does not know that', 401923399: 'Ohio QB Nick Poulos out; NDSU QB Nathan Hayes playing hurt; windy',
        401874395: 'LSU missing its top receivers; Leavitt may share snaps with Longstreet', 401874321: 'Moved from Friday; soggy field'}
for g in gm:
    h, a = SHORT[g["home"]], SHORT[g["away"]]; fav, p = (h, g["home_win"]) if g["home_win"] >= .5 else (a, 1 - g["home_win"])
    rows.append([f"{a} vs {h}", fav, p, fair(p), f"{fav} by {abs(g['home_margin']):.1f}", g["total"], f"{a} {g['away_yards']}, {h} {g['home_yards']}", note.get(g["game_id"], ""), when(g["kickoff"]), g["st"]])
sheet("Game picks", ["Game", "Model winner", "Our chance", "Fair price", "Model margin", "Model total", "Team yards", "Watch out", "Kickoff (ET)", "Status"], rows, [28, 18, 10, 10, 24, 10, 34, 42, 21, 17], {3: "0%", 4: "+0;-0", 6: "0.0"})
# 5. Matchups
m = collections.OrderedDict()
for p in props:
    if p["opp_rank"] and p["stat"] in ("pass_yds", "rush_yds", "rec", "rec_yds") and p["pos"] in ("QB", "RB", "WR", "TE"): m[(p["kickoff"], SHORT[p["opponent"]], p["pos"], p["prop"])] = p["opp_rank"]
rows = [[d, f"{pos} {pr.lower()}", r, "Soft" if r <= 35 else "Tough" if r >= 100 else "Average", when(k)] for (k, d, pos, pr), r in sorted(m.items(), key=lambda t: t[1])]
sheet("Matchups", ["Defense", "What they allow", "Rank (1 = gives up the most)", "Matchup", "Kickoff (ET)"], rows, [22, 26, 16, 12, 21], rank=3)
# 6. Tests
rep = json.load(open(sys.argv[2]))
rows = [[x["label"], x["2026"]["n"], round(x["2026"]["mae_model"], 2), round(x["2026"]["mae_season_avg"], 2), x["2026"]["side_hit"], x["2025"]["side_hit"]] for x in rep.values()]
sheet("How it tested", ["Prop", "2026 tests", "Model's average miss", "Season average's miss", "Right side of his season average, 2026", "Same test, 2025"], rows, [22, 12, 14, 14, 20, 14], {3: "0.00", 4: "0.00", 5: "0%", 6: "0%"})
# 7. Results so far
U2 = dict(U, tds="TDs"); rows = []
for d, card, gr, lab in (("Wed Dec 30", "picks/2026-12-30-props.json", "grades/2026-12-30-props.json", "Locked"), ("Thu Dec 31", "picks/early/2026-12-31_to_2027-01-02-props.json", "grades/2026-12-31-props-early-look.json", "Early look, not locked"),
                        ("Fri Jan 1", "picks/2027-01-01-props.json", "grades/2027-01-01-props.json", "Locked")):
    for p, g in zip(json.load(open(R + card))["picks"], json.load(open(R + gr))["rows"]):
        v = p["last10"]
        if g["result"] != "GRADED" or len(v) < 8 or p["stat"] == "pass_int": continue
        b = [(float(l), q) for l, q in p["ladder"].items() if q >= .8 and sum(x > float(l) for x in v) / len(v) >= .8]
        if b: rows.append([f"{p['player']} {num(p['stat'], b[-1][0])}", "Hit" if g["actual"] > b[-1][0] else "Miss", g["actual"], b[-1][1], SHORT[p["team"]], d, lab])
ws = sheet("Results so far", ["No sweat leg", "Result", "What he did", "Our chance", "Team", "Date", "Status"], rows, [36, 10, 12, 10, 14, 14, 24], {4: "0%"})
for r in range(2, ws.max_row + 1): ws.cell(r, 2).fill = GRN if ws.cell(r, 2).value == "Hit" else RED
print("results", sum(r[1] == "Hit" for r in rows), len(rows))
wb.save(sys.argv[1]); print({s: wb[s].max_row - 1 for s in wb.sheetnames})
