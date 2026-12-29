# Plan: 0.6, the next big update

Kept by the trainworld orchestrator, rewritten in place. **No date.** Smaller updates may go out before it when Anita calls one.
0.5.2.1 is live since 2026-12-27 17:36 (notes/plan-0.5.2.1.md).

## The aim

The new modes and the new long trips, together (Anita, 12-25: "the new long trips / demand changes should ideally go in 0.6, alongside
new modes ... itll be a big update"). New modes go first among the sim work (hers, 12-27).

## On master

The new long trips (code b9808a32b, rows 1996bff4d, freeze 20261227-104222). New train numbers (T-7996, T-8014), the modes' looks and
stops (T-7998), hidden behind the next rules. Four timing rules (T-8024), stops and waypoints stored alike, part A (T-8011).

## Still wanted in it

| Task | For players | State 12-28 13:10 |
|---|---|---|
| T-7997 | Track upkeep follows trains | done |
| T-7883 (closed), T-8181 | Cable cars | all six stages on master, its changelog item still to write; cables straight between towers (hers, 12-28): not published before that |
| T-7999 | Maglev | done |
| T-8002 | The Modes window shows every mode's figures | ready, in the landing line |
| T-8016 | An old game short of cars buys them when it opens | done |
| T-8004 | The modes' numbers judged on the new long trips | done |
| T-7985 | Old lines offered Metro on first load | planned, after T-7469 |
| T-8017, T-8050, T-8054 | Waypoints work like stops, lines have no ends | done |
| T-7751 | Trains turn where there is room | done |
| T-7302 | The old line drawing goes | done |
| T-7916 | The loading card's time left | done |
| T-8006 | A click doesn't wait behind a slow hover | done |
| T-7723 | Driving in the hills | with a world data pack run |
| T-7559 | Europe's open borders at 10% | world data, night of 12-28 |
| T-7911 | Click the platforms a line turns back on | six landings, approved 12-28; publish none of landings 3 to 5 without 6 |
| T-3850 | Friends | server part built, game part building; needs the server deploy first |

## Before publishing

- Anita tries it on 8800 and OKs every new text she hasn't seen (`artifacts/trainworld/new-text-2026-12-27.txt`) and the start-menu line.
- Memory measured on the big save against 0.5.2.1 (demand_mem --next first has to use the game's riders a car, end of notes/T-8014.md).
- A new freeze, its rows and packs together (T-7995's lesson: code, rows and freeze from one base), the trials of `docs/orchestrator/publish.md`.
- Changelog: c014, c015, c042 looked at again; lines that shipped in 0.5.2.1 stay hidden.
- Changelog, owed: T-7781's line (area track), "pointing at a waypoint draws the route the line would take without it". The tool refused it by mistake; it goes in once Anita has settled T-8040.
- T-8117: a cable car line's texts say cabins, all languages.
- Old saves: what the new rules do to a running company (upkeep up, 8 of 2,167 lines a train or more fewer).

## After it

T-7795 (the switch that hides the modes goes), T-3988, T-3523, T-3453, T-2511.
