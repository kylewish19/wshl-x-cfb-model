# WSHL_X College Football: current state (read this first)

Updated January 2, 2027, 9:30 AM ET.

## Rules
- Never restart, replace the original models, change frozen picks or reset records.
- Picks are made odds-blind first; FanDuel prices are checked after. FanDuel is the only book.
- Player props were blocked by the original v0.2.0 package. Kyle asked for them on December 30, 2026. They live in `props/`, separate from the original code, which is unchanged.
- Everything here is a test pick until it proves itself on live games. No official bets.

## Where things stand
- **Data:** all 962 games on file for 2026 (through BYU-Georgia, January 1) with full player box scores. Source: SportsDataverse cfbfastR-cfb-data, commit `2d4d9e217fda53833becbb95037e7a51f0858944`. Game model coverage is in `data/games_retrain_coverage.json`.
- **Player props v2** (`props/`): 11 props. Trained on 2015 onward, tested on 2025 and 2026 seasons it had not seen. Beat season averages on every prop both years. First check against FanDuel main lines (Jan 1, two games, 59 lines): 34-25, +2.8 units, and no more accurate than FanDuel's own prices. Too small to call an edge.
- **No sweat rule** (model 80%+ and hit in 8+ of last 10): 86% in 2025, 86% in 2026, 85% in bowls.
- **Game models** (`games/`): original design, retrained through January 1. Against closing lines in 2026, spread and total sides were 48% right. No proven edge. They do not know who is out.
- **November 28 test slates:** graded in `data/grades/`. The 7-game slate went 3-4 on winners.
- **November model files:** kept as the `cfb-november-archive` Actions artifact until about March 30, 2027.

## Frozen cards
| Card | Frozen (ET) | Model |
|---|---|---|
| `data/picks/2026-12-30-props.json` | Dec 30, 6:29 PM | props v1 |
| `data/picks/2026-12-30-games.json` | Dec 30, 6:54 PM | games retrain |
| `data/picks/2027-01-01-props.json` | Jan 1, 9:51 AM | props v2 refit through Dec 31 |
| `data/picks/2027-01-01-games.json` | Jan 1, 9:55 AM | games refit through Dec 31 |
| `data/picks/2027-01-02-props.json` | Jan 2, 9:21 AM | props v2 refit through Jan 1 |
| `data/picks/2027-01-02-games.json` | Jan 2, 9:23 AM | games refit through Jan 1 |

`data/picks/early/` holds early looks for December 31 to January 2. They are **not** locked. Rerun and lock on game day after checking injuries.

## Results
- **Dec 30, locked:** no sweat legs 17-4. Winner right (Utah).
- **Dec 31, early looks that were never locked:** no sweat legs 37-8, winners 3-1. Keep these separate from the locked record.
- **Jan 1, locked (Iowa-Notre Dame, BYU-Georgia):** no sweat legs 18-3, winners 2-0. Chat leans 10-9, +1.2 units (`data/grades/2027-01-01-leans.json`). Kyle's own three-leg parlay (Carr yards, Carr completions, Faison yards) hit all three legs.
- **Texas-Wake Forest was postponed by weather to Saturday, January 2, 4:00 PM ET.** Its picks stay on the frozen January 1 card (61 props pending) and must be graded from there, not relocked.
- **Lesson (Jan 1):** box scores only list receivers who caught a pass, so chances on small-role receivers ran high, and a receiver who played without a catch grades VOID here but loses at FanDuel. `props/shutout.py` now lowers those chances in the chart (fit 2016-2025; in 2026 it said 13.8%, actual 13.3%). Frozen cards are not touched.
- **Tried and not adopted (Jan 2):** a healthy-workload feature (75th percentile of the last six games) for players coming off injury-shortened games. Accuracy was unchanged, so the model stayed as it was.
- **Lesson:** SMU went 0-6 on no sweat legs after questionable QB Kevin Jennings left after two passes. The no sweat tab now leaves out questionable players, and everyone on a team whose QB is questionable. Since Jan 2 that includes first-time, hurt or rotating starters, listed under `qb_notes` in the availability file.

## Daily steps
1. Pull the newest source files (player_box, adv_team_gamelog, power_index, cfb_rosters, cfb_schedules).
2. Grade the last card: `python props/grade.py --card CARD --root SOURCE/cfb --out data/grades/NAME.json`
3. Check who is out and write `data/availability/DATE.json`.
4. `python props/build.py`, then `python props/train.py`, then `python props/predict.py` (run from `props/`). It refuses to overwrite a card or pick a game that has started.
   Then `python props/shutout.py` writes the shutout file the chart reads.
5. `python games/predict_games.py` for winners, totals and team yards.
6. Commit and push before kickoff, then build the chart with `charts/build_chart.py`.

Packages: numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, pyarrow 22.0.0, scipy 1.16.3, joblib 1.5.2, openpyxl.

## Next
- Grade January 2 (four bowls on the January 2 card, Texas-Wake Forest on the January 1 card). Next games: Montana State-South Dakota State January 11, Notre Dame-Utah semifinal January 15.
- Waiting on Kyle's laptop: the odds key and making the repo private.
- Add the `FD_ODDS_API_KEY` secret to this repo so FanDuel prices can be pulled, then start tracking props against real lines.
- Backup quarterbacks with little history (Zollers, Bennett, Noland, Calwise) get no passing props.
- Trained prop and game model files are not in this repo because it is public.
