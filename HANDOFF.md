# WSHL_X College Football: current state (read this first)

Updated January 1, 2027, 10:00 AM ET.

## Rules
- Never restart, replace the original models, change frozen picks or reset records.
- Picks are made odds-blind first; FanDuel prices are checked after. FanDuel is the only book.
- Player props were blocked by the original v0.2.0 package. Kyle asked for them on December 30, 2026. They live in `props/`, separate from the original code, which is unchanged.
- Everything here is a test pick until it proves itself on live games. No official bets.

## Where things stand
- **Data:** all 960 games on file for 2026 (through Baylor-Missouri, December 31) with full player box scores. Source: SportsDataverse cfbfastR-cfb-data, commit `29ab73bc86134df22a66e6b494ae1c7429322df0`. The game models use 955 of them; 5 had score records that did not match both ways.
- **Player props v2** (`props/`): 11 props. Trained on 2015 onward, tested on 2025 and 2026 seasons it had not seen. Beat season averages on every prop both years. Not yet tested against FanDuel lines.
- **No sweat rule** (model 80%+ and hit in 8+ of last 10): 86% in 2025, 86% in 2026, 85% in bowls.
- **Game models** (`games/`): original design, retrained through December 31. Against closing lines in 2026, spread and total sides were 48% right. No proven edge. They do not know who is out.
- **November 28 test slates:** graded in `data/grades/`. The 7-game slate went 3-4 on winners.
- **November model files:** kept as the `cfb-november-archive` Actions artifact until about March 30, 2027.

## Frozen cards
| Card | Frozen (ET) | Model |
|---|---|---|
| `data/picks/2026-12-30-props.json` | Dec 30, 6:29 PM | props v1 |
| `data/picks/2026-12-30-games.json` | Dec 30, 6:54 PM | games retrain |
| `data/picks/2027-01-01-props.json` | Jan 1, 9:51 AM | props v2 refit through Dec 31 |
| `data/picks/2027-01-01-games.json` | Jan 1, about 9:56 AM | games refit through Dec 31 |

`data/picks/early/` holds early looks for December 31 to January 2. They are **not** locked. Rerun and lock on game day after checking injuries.

## Results
- **Dec 30, locked:** no sweat legs 17-4. Winner right (Utah).
- **Dec 31, early looks that were never locked:** no sweat legs 37-8, winners 3-1. Keep these separate from the locked record.
- **Lesson:** SMU went 0-6 on no sweat legs after questionable QB Kevin Jennings left after two passes. The no sweat tab now leaves out questionable players, and everyone on a team whose QB is questionable.

## Daily steps
1. Pull the newest source files (player_box, adv_team_gamelog, power_index, cfb_rosters, cfb_schedules).
2. Grade the last card: `python props/grade.py --card CARD --root SOURCE/cfb --out data/grades/NAME.json`
3. Check who is out and write `data/availability/DATE.json`.
4. `python props/build.py`, then `python props/train.py`, then `python props/predict.py` (run from `props/`). It refuses to overwrite a card or pick a game that has started.
5. `python games/predict_games.py` for winners, totals and team yards.
6. Commit and push before kickoff, then build the chart with `charts/build_chart.py`.

Packages: numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, pyarrow 22.0.0, scipy 1.16.3, joblib 1.5.2, openpyxl.

## Next
- Grade January 1. Lock January 2 games (first kickoff noon ET): Oklahoma-Wisconsin, Memphis-Louisiana Tech, Ohio-North Dakota State, Iowa State-LSU. Use fresh injury checks; the early looks for that day are out of date.
- Waiting on Kyle's laptop: the odds key and making the repo private.
- Add the `FD_ODDS_API_KEY` secret to this repo so FanDuel prices can be pulled, then start tracking props against real lines.
- Backup quarterbacks with little history (Zollers, Bennett, Noland, Calwise) get no passing props.
- Trained prop and game model files are not in this repo because it is public.
