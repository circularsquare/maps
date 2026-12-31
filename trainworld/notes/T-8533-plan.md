# T-8533 plan: a line runs on the side its own tracks show

Pipeline, a few lines in one build program and its library half, one docs paragraph. The game does not change; saves and running games stay as they are.
Written 12-31 against T-8405's tree at e662639fd (not master). Nothing was built or run in the pipeline; the figures come from T-8405's stored measurements
(`artifacts/trainworld/scratch/t8405-trial/meas.json`, 75 city extracts, 930 track groups).

## This differs from the task's text
The task says seven lines get a stated side in `realauto.json`. **This plan states none: a rule gets all seven right.** `realauto.json` gets one entry of the kind it already has, for Chicago.
notes/T-8405-lines.md turned down "each line's own measure decides" because it also turned five groups for the worse, and no threshold told them apart.
One thing does: **four of those five are metros** (Chengdu 18/19, Rome C, Mumbai 7, Saint Petersburg 6). The seven, and Shaoxing, are trams, light rail or main trains.
My reading of why (not checked): metros are mostly in tunnels, where nobody can trace the two tracks from a photo.

| Rule tried on the 930 groups (a stated side wins in each) | Groups that change |
|---|---|
| Every line with a strong measure follows it | 13: the 9 below and the 4 metros |
| **Only trams, light rail and main trains do** | **9: the seven lines (7 groups), Hangzhou's Shaoxing line, Kolkata tram 1** |

The nine are the same with 40 or 80 samples and with 80, 90 or 97% on one side. At 20 samples Bucharest's airport train can join; at 100 Stockholm 21 and Kolkata 1 drop out.

**Weighed against a list.** For the list: it can't turn a line nobody looked at (Kolkata 1), and it needs no entry for Chicago (below). Against it: a second kind of entry with names to match (Sao Paulo's is just "8"), the same
Rust change anyway, and hand work for every new city. The rule needs no names, and its mistakes show in the report. A wrong one is mended with the entry T-8405 already has, a side for the kind.

## Model
**Every line votes for one side: the stated one, else its own if it isn't a metro and its tracks show it clearly, else its kind's. Track joined together takes the side with more trains.**

What wins when they differ, first to last:
1. `left` as true or false in `realauto.json`: every line of the city.
2. `left` for the line's kind: every line of that kind.
3. The line's own measure, if it is a tram, light rail or commuter line, with at least 40 samples (about 2 km of double track, both ways counted) and 90% of them on one side.
4. Its kind's measured side, then the city's (T-8405, unchanged).

**Shared track:** nothing new. The line votes with its trains an hour like any other and can lose, as Berlin's RB27 does (3.8 trains an hour against 98). All seven lines, and Shaoxing, share
track only with lines of their own side, so each gets its side.
**Chicago must be stated.** Its three UP lines measure left and share one group of ten line patterns with trains that measure right: 18.1 trains an hour against 18.1. A tie keeps right, but the next extract could tip
all ten to the left. So its entry gets `"left": {"commuter": false}`: all stay right, as after T-8405, and the report names the three.

Track rules: 0 rows added, 0 removed, 0 reworded.

## The lines, decided
| Line | Gets | Samples on that side | Other evidence |
|---|---|---|---|
| Rome, Roma Viterbo (Urbana) | left | 243 of 243 | Italy's railways keep left (T-3297.md); its suburban half, stored as commuter, measures left 496 of 496 |
| Stockholm 21 | left | 88 of 88 | Sweden's railways keep left (T-3297.md) |
| Budapest H8, H9 | left | 966 of 966, 239 of 239 | the drawing only; not among the 63 |
| Buenos Aires tram P | right | 239 of 240 | roads keep right there |
| Sao Paulo 8, 9 | right | 794 of 795, 716 of 716 | the drawing only |
| Hangzhou, Shaoxing line (an eighth) | left | 2,615 of 2,615 | China's main railways keep left where its metros keep right (T-3297.md), and it is stored as a main train |

Not turned, and named in the report: Rome C, Mumbai 7, Chengdu 19 and Saint Petersburg 6 (metros); Cairo 2 and 3 and its monorail, Kitakyushu's monorail, Madrid's trains and Chicago's UP lines (stated); Berlin RB27 (outvoted).
**Kolkata tram 1** (93 of 93 right, 2.5 m apart) would turn, and the trial judged that wrong. Kolkata isn't among the 63; whoever adds it gives it `"left": {"tram": true}`.
In the 63 the rule turns 7 groups in 5 cities: Buenos Aires, Hangzhou, Rome, Sao Paulo (3), Stockholm. The seven hand-made networks don't use this code.

## Steps
1. `pipeline/realside.py`
   - `line_side` returns its two counts, left and right, in place of the sign. `running_side` takes the sign from them for its votes as now, and also returns each route's kind and counts.
   - `side`: a route of a tram, light rail or commuter kind that isn't stated, with a strong measure other than its kind's side, is added to `other` by its route key. So `other` holds kinds
     and routes, and **a route in it runs opposite to its kind**. `build_one` passes the list on unchanged.
   - `side` also returns `odd`: every strong line, metros and stated ones too, that measures other than its kind's side, with route, name, measured side, counts and whether it follows them.
2. `sim/src/bin/realsave.rs#main`: a line runs on the other side when exactly one of its kind and its route is in `--other-side`. The header's sentence on the option says so.
3. `sim/src/real_finish.rs#keep_sides`: takes each line's id, route, other side or not, and trains an hour; the `other_side` argument goes. The log line for a line that lost the vote starts
   with its route and says "runs opposite to its side". The grouping, vote and turn stay as they are.
4. `pipeline/realauto.py#report`: keeps the `odd` lines that are in the built network, and marks those named in the log's last `realsave` run as outvoted. `#table`: prints them under the city's row.
5. `pipeline/realauto.json`: Chicago's entry, as above.
6. `docs/architecture.md` "Running side and track kinds": the third kind of vote and why metros are left out, two sentences; `--other-side` names kinds and routes.

**The report's line**, one per city that has any:
```
      own side: Roma Viterbo (Urbana) left (243 of 243). Drawn otherwise: C runs left, drawn right (409 of 409)
      own side: none. Drawn otherwise: RB27 runs right, drawn left (56 of 56), outvoted on shared track
```
The first half is what to look at in a new city (a Kolkata), the second what the rule left alone. Madrid's has 12 names; print them all.

## Readers (T-8405's tree)
Owner of a line's side after the change: `realside.side`. `keep_sides` only counts.
- `line_side`: `pipeline/realside.py:60`, `pipeline/test_realauto_places.py:186`
- `running_side`: `pipeline/realside.py:75`, `pipeline/test_realauto_places.py:182` (reads the first value only), `pipeline/realauto.py:14` (text)
- `side()` and its `other`: `pipeline/realauto.py:215-222`, `:350`, `:407`; `pipeline/test_realauto_places.py:196-209`, `:433` (a stand-in with `left` and `other` only; `report` is replaced there too)
- `--other-side`: `sim/src/bin/realsave.rs:3,6,614`, `pipeline/realauto.py:222`, `docs/architecture.md:1141`
- `keep_sides`: `sim/src/bin/realsave.rs:615`, `sim/src/real_finish.rs:229,269` (tests)
- "runs opposite to its kind": printed at `sim/src/real_finish.rs:70`; no script reads it today

## Deletes
- `keep_sides`'s `other_side` argument. No old path stays: `--other-side` has one caller.

## Tests
- `test_realauto_places.py`, new `test_a_line_with_clear_tracks_keeps_its_own_side`, built like `test_each_kind_has_its_own_side`, shapes about 3 km long. It must show: a light rail line drawn left among
  trams on the right puts its route in `other`; the same line drawn short (under 40 samples) doesn't; a metro drawn otherwise doesn't but is in `odd`; a stated kind and a stated true or false both keep it out.
- `test_side_from_two_directions`: its "no side" case expects two zero counts in place of 0 (changed expected result, approved here). `test_each_kind_has_its_own_side` stays as it is: its shapes have about 20 samples.
- `real_finish.rs`: the two `t8405` tests pass the new arguments, same expected results. No new Rust test.
- Run: `venv/Scripts/python.exe trainworld/pipeline/test_realauto_places.py`, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test real_finish`, and one build of the `realsave` program so step 2 compiles. No `--full`: no code the game runs changes.
- Once, a script in the worker's scratch folder: `side` on the stored extracts `osm_<id>.json`, under `artifacts/trainworld/scratch/`: rom, sto in `t8405-trial/sided`; bue, cic in `t8073b/out`; hag, sao, chg, mad in `t8248b/out`;
  bud in `t8193/out`. The routes in `other` are the table's and no metro; Chicago and Madrid have none. If not, stop and report the city and line.

## Orchestrator's run before landing (workers can't run realsave)
Build Rome and Stockholm from the tree into a scratch folder, from the extracts in `t8405-trial/sided` (about half a minute each once the program is built), and compare with the saves there with `cmp.py`. Land when Roma Viterbo and
Stockholm 21 run on the left, every other line keeps the side it had, no line is gone or stopped, and the report prints the line above. The other three cities are seen in the rebuild of the 63.

## With T-8515 and T-8518
| Shared file | T-8533 | T-8515 | T-8518 |
|---|---|---|---|
| `realauto.py` | `report`, `table` | `cmd_ship`, `save_service`, `lost_service`, new `compare`, usage text | none |
| `realauto.json` | Chicago's entry | none | none |
| `realsave.rs` | `main`: header sentence, the vote's row, the `keep_sides` call | `load` shared, new `--rates`, one branch at the top of `main` | `main`: the dead-end loop |
| `real_finish.rs` | `keep_sides`, the two `t8405` tests | none | new `give_terminals`, two other tests |
| `architecture.md` | "Running side and track kinds" | "Real networks", new sentences | the Terminal sentence, further down |

- The only function all three edit is `realsave.rs#main`, in places about 30 lines or more apart, so the text merges cleanly. T-8518 should put `give_terminals` below `fit_trains`, not beside `keep_sides`.
- **T-8515 beside either of the others is fine.** T-8533 and T-8518 are both short and in the same two Rust files: run them one after the other, by the same builder if that suits.
- `tasks.py launch` compares function names and may refuse `main` for two open trees. Then: **T-8518, T-8533, T-8515**. T-8515 last costs nothing, since its proof uses finished saves.
- All three on master before the 63 are rebuilt. None needs another's result.

## What the player will see
In a new game on Buenos Aires, Hangzhou, Rome, Sao Paulo or Stockholm, one or two lines run on the other side than they would after T-8405, as on the map. Running games don't change. No text. No changelog item of its own: T-8405's covers it.

## Not asked for
Nothing.

## Edit time, derived state, goals
Nothing runs in the game. Derived state: none, `side` is worked out from the extract at each build and report, as now. Goals: none further away; no refusal is added.

## Left out, for the orchestrator
**Madrid's trains and trams will be rebuilt on the wrong side.** Its entry says `"left": true` for every kind. Metro measures left (12 lines to 0), trains right (10 to 0), trams and light rail right (4 to 0), and T-3297.md's
source says the same: Spain right, Madrid's metro left. Changing the entry to `{"metro": true}` turns 5 groups and needs no code. I'd do it before the 63, as its own small change with a look at Madrid.

## Production files
- `trainworld/pipeline/realside.py`
- `trainworld/pipeline/realauto.py`
- `trainworld/pipeline/realauto.json`
- `trainworld/pipeline/test_realauto_places.py`
- `trainworld/sim/src/real_finish.rs#keep_sides#real_lines#t8405_each_group_keeps_its_kinds_side#t8405_shared_track_takes_the_side_with_more_trains`
- `trainworld/sim/src/bin/realsave.rs#main`
- `trainworld/docs/architecture.md`

## Estimate and builder
40 minutes: 20 for code, tests and docs, 20 for the program's build and the test run on a busy machine. The orchestrator's two cities add about 5. Gemini Neon, as for T-8518: known files and an easy check.

VERDICT: simplest

## Added by the orchestrator (12-31 06:35)
Madrid is part of this build: its entry in `realauto.json` goes from `"left": true` to `"left": {"metro": true}` (trains measure right 10 to 0, trams and light rail 4 to 0, metro left 12 to 0). The order is T-8518, then this one; T-8515 beside either. The orchestrator builds Rome, Stockholm and Madrid before the landing.
From the check (notes/T-8533-check.md, PASS WITH FIXES), all three taken:
- `running_side` counts every kind in `OSM_KIND` for the report, monorail too (Cairo, Kitakyushu); only trams, light rail and trains may follow their own tracks.
- With Madrid's new entry its trains, trams and light rail go by their kinds' measured side: no Madrid line in `odd`, and `other` holds kinds, no route keys. This replaces the two notes on Madrid above.
- Compile with `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`. A line without a `route` value counts as having no side of its own; it doesn't stop the build.
