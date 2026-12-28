# T-8187 plan: a running line with an unbuilt stop gets its riders

**Call made mid-build, 12-28 15:45 (orchestrator, to t8187):** The core is right. Two findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t8187-T-8187-code-written-20261228154242600250-opus.md, both about trains that reverse partway along a run. (1) Your marks filter in build.rs:223-230 changes run times on lines with no unbuilt station at all: keep master's marks (all of node_s) and add only the bare nodes that aren't already in run.stop_idx. No line without an unbuilt stand-in may change against master. (2) check_visits: leave out of 'stood' the bare nodes that walk.entries() contains, so its assert doesn't panic on such a reversal; the price keeps counting them as stops, since routing doesn't change. Then finish what is left: the t3348 test and the Rust tests near service/build.rs as filters, agent_cargo.py wasm, the Boston game run on a copy of 3jez86gn.save (lines 49 Green Line A and 55 Orange Line: riders after the calculation, and the planned stations passed), changelog item, gates. Report the riders of both lines before (none) and after. If you can't start a game in this run, build the WASM, leave the game run and name it in the report: I have it run from outside.

**After the check (12-28, notes/T-8187-check.md, PASS WITH FIXES). These win over the text below:**
1. R44 already names 5 tests, the most a row may have: put the new case into an existing R44 test (`t3348_split_legs_stop_each_way_on_its_own_leg` in `wasm/perdir_tests.rs`, if it fits there) instead of adding a sixth. No row of track-rules.md is added.
2. Build the tree's WASM (`agent_cargo.py wasm`) before the Boston game run.
3. A train that reverses at an unbuilt stand-in: `bare` in `build.rs` filters `reversals` against `visits.entries()`, made before `build_run`. Take it from the stops the run really makes, so `run.turn` and `bare` agree.
A loop's last stop needs nothing extra (check, point 3).

Written 12-28 by reading master and tree t8155's note. No test, build or game was run. One small script (not in the repo) read the bytes of save files on disk.
Paths are under `trainworld/` unless whole.

**Differs from the task and from the coordinator's guess:**
- **The unbuilt stops are not in the line's stop list.** Every listed stop of both Boston lines is built. Going out, the train stops at a *different*, planned station that stands in for the listed one (a stand-in, R44). A line with an unbuilt listed stop does not run, and that is right.
- **So the service list should not leave a stop out.** That would need every per-stop array cut (hop times, dwell, spans, gaps, islands, fares) and the riders would still not match the trains, which stop there today. The fix is one step earlier: trains don't stop at a station that isn't built. The riders' side then needs no change.

## What the save shows
Read from `artifacts/trainworld/scratch/t8155/3jez86gn.save` (54 rail lines, 1,010 stations):

| line | run | stops at (planned) | in place of (listed, built) | apart, straight line |
|---|---|---|---|---|
| 49 Green Line A | out | 3257 Union Square | 3258 Islington St | about 210 m |
| 49 Green Line A | out | 3261 Washington St | 3263 Wirt St | about 150 m |
| 55 Orange Line | out | 3398 Boylston Square | 3397 Chinatown | about 130 m |

- All three are Auto stand-ins (no player pin), all on the way out. The way back stops at the listed station.
- 4 more lines have an unbuilt listed stop. That fits the builder's count: 58 lines, 54 running, 52 with riders.
- The builder's note calls 3398 "Chinatown"; in the save it is Boylston Square, standing in for Chinatown.

## Why it runs, and why it gets no riders
1. `sim/src/track/net/paths.rs#stops_built` checks the listed stops. `#back_built` checks the return run's own stations. Nothing checks the outward run's own stations, so the line counts as constructed.
2. `sim/src/track/wasm/links.rs#line_parts` has the same gap: Construct on a line builds the return run's own stations and not the outward run's.
3. `app/src/workers/clockDemand.ts#buildSnapshot` lists built stations only (`demand_stations`) but gives the line's outward stations from `line_fwd_stops`, 3257 included.
4. `app/src/workers/demandPack.ts#packService` drops a line that names a station not in the list. No entry, so no riders and an empty panel.

**What trains do there today, by the code:** they stop. `service/build.rs#build_run` treats the planned station as a normal stop, so the clock and the run times include its dwell. The pass test (`net/stations.rs#run_passes_as`) looks at planned platforms of a built station, not at whether the station itself is built. The builder's first test confirms this on master.

## When a line gets one
- **Construct on the line** (gap 2 above): a new line whose outward run uses a stand-in is built without it, and starts running.
- **The track chip in the stop list** (`wasm/stopchip.rs#set_stop_pick`) offers planned stations too.
- **A stored stand-in is kept** by later edits (`runs.rs#autofill_in`), and loading an older save can add one (`runs.rs#stops_on_route`); neither asks whether the station is built.
- Which one happened in Boston can't be read from the save. Auto stand-ins between two separate stations point at the old-save path. That is my inference.
- A listed stop that is planned (added, replaced or moved) makes the line wait for Construct. T-7352 stands: nothing here changes how a running line is routed.

**Is "running" right for these lines?** Yes, keep it. The strict reading (also check the outward stand-ins in `stops_built`) would stop both Boston lines, about 30 trains each game, on loading the update. Rejected for that reason (GOALS.md, Saves 1 asks the same of converted 0.4 lines).

## The rule
**A run makes no stop at a station that isn't built: it goes past, and the stop counts for the listed station's place in the list.**

One owner: `service/build.rs#build_run`, where it works out `stopped`. After `apply_end_once`, on a constructed line (`on.built`), a stop whose station isn't built becomes not stopped, and its `run.away` entry names the line's listed station (`net.line_stops`, by row through `row_of`) instead of the stand-in. That uses what the model already has for "this run doesn't stop here": `away` and `pass`. Nothing simpler does it: a fix in `packService` or `buildSnapshot` alone leaves trains standing at a planned station that riders can't use.

What follows with no edit of its own:

| reader | today | after |
|---|---|---|
| run times and clock (`service/build.rs` dwell list, `profile::run`) | dwell at the planned station | goes past, no dwell |
| `track/span.rs#line_span` | rider can board there | `SPAN_PASS`: nobody boards or gets off going out |
| `track/service.rs#stop_node` | planned station | listed station |
| `wasm/snapshot.rs#line_fwd_stops` | names the planned station | same as the listed stops, so empty |
| `clockDemand.ts#buildSnapshot` | sends 3257 | sends 3258 |
| `demandPack.ts#packService`, 3 tests (stops, `backRun`, `back`) | drops the whole line | never sees an unbuilt station |
| departures (`wasm/service.rs`, 2 places) | lists the train there | skips it (`away`) |
| `wasm/kept.rs` service hash | includes `away` | service counted as changed |
| `sim/src/demand/network.rs#pack_save_net` (figure tool, T-8043) | uses listed stops, never dropped the line | same stops, shorter run times |

- `line_back_stops` and `line_back_run_stops` can't name an unbuilt station on a running line (`back_built`).
- Inactive cities also shorten the station list, but `inactive.rs#line_inactive` stops such a line running, so it isn't dropped by surprise.
- Buses take their stops from `bus::plan`; ferries need every port built. Neither changes.
- When the station is built later, `world/history.rs#lines_touched` already rebuilds lines whose runs name it, so the stop comes back by itself.

**Second edit, `wasm/links.rs#line_parts`:** add the outward run's own stations (`runs::run_nodes`, run 0) beside the return's. Then Construct on a line builds every station its trains stop at, and its price says so. This also gives the Boston player a way to build them from the line.

Leave `packService`'s test as it is. It is a safety net for a service that is wrong, and after this it should not fire for a running line.

## A line left with fewer than two built stops
Can't happen on a running line: `stops_built` needs every listed stop built, and an open line's ends always stand at their listed station. A loop may have a stand-in as its first stop. `perdir.rs#apply_end_once` already lets a run go past its first stop, so the same marking should hold there, but I found no case where a loop's last stop is passed. The builder reads that path; if it doesn't hold, stop (below).

## What the player will see
- Both Boston lines get riders and money after the next calculation.
- Their trains go past the three planned stations on the way out until the player builds them. Trips get slightly shorter, so the trains needed can change slightly.
- Islington St, Wirt St and Chinatown are served on the way back only until then. That matches the trains.
- Construct on such a line now includes the planned station and its price.
- No new text. The stop list's track chip still names the planned station as the pick, which is what the line will use once it is built.

## Which saves have such lines
Counted by reading each save's stored runs (current save format only):
- Boston: 2 lines.
- Held saves: 35 of 41 read, **0 lines**. The other 6 are in the 0.4 format, which the script doesn't read.
- Players' saves on disk: 14 read, **0 lines**; 110 are in the 0.4 format, not read.

The 0.4 saves get their stand-ins while loading, so 0 is not proved for them. No count is needed before building: the rule is the same either way.

## Test (fails today)
In `sim/src/track/wasm/stand_in_tests.rs`, one test on the file's own `rig()` and `line()`: listed at `west`, the outward run stands at `east`. It cites docs/track-and-service.md "Per-direction stops and smart allocation" and rule R44.
1. Construct everything except station `east`. Assert the line is running (true today).
2. Assert `line_fwd_stops` is empty, `runs[0]` passes the middle stop, and `line_span` marks it `SPAN_PASS`. All three fail today.
3. Assert the trip out is shorter than after step 4.
4. `construct_line`: `east` is built (fails today) and the outward run stops there again.

If `rig()` can't leave `east` planned (its two platforms are one station), use two one-way stations side by side, as in `t3348_split_legs_stop_each_way_on_its_own_leg` (`wasm/perdir_tests.rs`).

## Done
1. `python trainworld/tools/agent_cargo.py test stand_in_tests`, then `python trainworld/tools/agent_cargo.py test --full` (run times change).
2. One game run on the Boston save: `node trainworld/checks/play.mjs start artifacts/trainworld/scratch/t8155/3jez86gn.save --port <n> --cores 3`. After the final, all 54 running lines have an entry (52 on master, in T-8155's note), and 49 and 55 carry riders.
3. No app file changes, so no typecheck is needed.

**Riders at landing** (row "Trip figures, sim"): the landing runs the comparison, no figure diff in the tree. Expected: no change on any save without such a line. In Boston lines 49 and 55 gain riders and nearby lines lose some to them. The held-save check should be unchanged: stored routes and stop counts aren't touched.

**Stop and report if:** a held or figure save without such a line changes against master in the same run; `agent_cargo.py test --full` fails a test that passes on master and isn't about a planned stand-in; or a loop's first stop can't be passed by `away`. Don't loosen a test and don't move the fix into `packService`.

## Deletes
Nothing. No saved field, no new state, no new setting.

## Goals and rules
- GOALS: riders follow what the trains do. No goal is traded.
- Track-rule rows: 0 added, 0 removed. R44 (which station a run stops at) and R78 (what Construct on a line includes) keep their wording; the new test goes in R44's test list.
- docs/track-and-service.md, "Per-direction stops": one sentence, that a run goes past a stand-in that isn't built, and Construct on the line builds it.

## Not asked for, left alone
- `set_stop_pick`, `autofill_in` and `stops_on_route` choosing planned stations. With the rule above that is harmless.
- `cars_fit` still counts the planned station's platform length, so a short one can limit the train before it is built.

## Overlap
No uncommitted change to `service/build.rs`, `wasm/links.rs` or `stand_in_tests.rs` in trees t7911, t8043, t8155, t8179, t8184 or t8185. Commits already made in those trees were not compared.

## Production files
- trainworld/sim/src/track/service/build.rs#build_run
- trainworld/sim/src/track/wasm/links.rs#line_parts
- trainworld/sim/src/track/wasm/perdir_tests.rs#*
- trainworld/docs/track-and-service.md
- trainworld/docs/track-rules.md (R44's test list)

## Changelog
`venv\Scripts\python.exe trainworld/tools/changelog.py add "lines that used a planned station in one direction get riders again" --area demand --fix --task T-8187 --by t8187`

## Estimate
About 40 minutes with the full Rust tests and one game run. A guess: two small edits and one test; `landings.jsonl` holds no minutes. Edit time in the game: one check per stop when a line's service is built, nothing per frame. Builder: one worker, Sonnet or Neon.

VERDICT: simplest
