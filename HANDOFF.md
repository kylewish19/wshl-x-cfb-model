# WSHL_X College Football: current state (read this first)

Updated December 30, 2026, evening ET.

## Rules
- Never restart, replace the original models, change frozen picks or reset records.
- Picks are made odds-blind first; FanDuel prices are checked after. FanDuel is the only book.
- Player props were blocked by the original v0.2.0 package. Kyle asked for them on December 30, 2026. They live in `props/`, separate from the original code, which is unchanged.
- Everything here is a test pick until it proves itself on live games. No official bets.

## Where things stand
- **Data:** all 953 games on file for 2026 (through Houston-Oregon, December 29) with full player box scores. Source: SportsDataverse cfbfastR-cfb-data, commit `c5bc6cf3aa824581df4737d03fe71f3e59f25ebe`. The game models use 948 of them; 5 had score records that did not match both ways.
- **Player props v2** (`props/`): 11 props. Trained on 2015 onward, tested on 2025 and 2026 seasons it had not seen. Beat season averages on every prop both years. Not yet tested against FanDuel lines.
- **No sweat rule** (model 80%+ and hit in 8+ of last 10): 86% in 2025, 86% in 2026, 85% in bowls.
- **Game models** (`games/`): original design, retrained through December 29. Against closing lines in 2026, spread and total sides were 48% right. No proven edge. They do not know who is out.
- **November 28 test slates:** graded in `data/grades/`. The 7-game slate went 3-4 on winners.
- **November model files:** kept as the `cfb-november-archive` Actions artifact until about March 30, 2027.

## Frozen cards
| Card | Frozen (ET) | Model |
|---|---|---|
| `data/picks/2026-12-30-props.json` | Dec 30, 6:29 PM | props v1 |
| `data/picks/2026-12-30-games.json` | Dec 30, 6:54 PM | games retrain |

`data/picks/early/` holds early looks for December 31 to January 2. They are **not** locked. Rerun and lock on game day after checking injuries.

## Daily steps
1. Pull the newest source files (player_box, adv_team_gamelog, power_index, cfb_rosters, cfb_schedules).
2. Grade the last card: `python props/grade.py --card CARD --root SOURCE/cfb --out data/grades/NAME.json`
3. Check who is out and write `data/availability/DATE.json`.
4. `python props/build.py`, then `python props/train.py`, then `python props/predict.py` (run from `props/`). It refuses to overwrite a card or pick a game that has started.
5. `python games/predict_games.py` for winners, totals and team yards.
6. Commit and push before kickoff, then build the chart with `charts/build_chart.py`.

Packages: numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, pyarrow 22.0.0, scipy 1.16.3, joblib 1.5.2, openpyxl.

## Next
- Grade Miami-Utah. Lock December 31 games (first kickoff noon ET). SMU QB Kevin Jennings is a true question mark.
- Add the `FD_ODDS_API_KEY` secret to this repo so FanDuel prices can be pulled, then start tracking props against real lines.
- Backup quarterbacks with little history (Zollers, Bennett, Noland, Calwise) get no passing props.
- Trained prop and game model files are not in this repo because it is public.
