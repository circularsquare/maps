# T-6210 plan: what the first network derive of an old save spends its time on

Written 12-12 against master fb763fc6f (T-6209 landed 7a0076304), read only; nothing here was run. Paths are under
`trainworld/sim/src/track/`. Logs are under `artifacts/trainworld/scratch/`.

## Where the time goes

The step the loading card calls "deriving the network" is the first half of `TrackWorld::reload_with` (world/load.rs):
the whole derive, `faces_onto_pieces`, `home_saved`, `find_bundles`, `migrate_runs`, `keep_backs`, the return fill
(the per-line loop that calls `CycleInput::on_track`), and a second whole derive when the fill wrote anything.

**Measured**
- Day-324, whole step: 19.1 s (T-6179 stage 2), 12.1 s (T-6179 final native run, 12-11), 22 s in the browser (T-6179
  game run). All three are from before T-6252/T-6253 made each cycle search state cheaper, and before T-6209.
- Day-324, part by part (T-6179 run 3): the whole derive took 0.15 s and `keep_backs` 0.16 s. That test timed "derive,
  bundles, run migration, kept returns, old-station merge, ..." (T-6179 "Before rerun 1"). It had no return fill, because
  the fill is inline in `reload_with` and the test could not call it.
- Day-212 (same level 41, 44 lines): the whole of `TrackWorld::loaded` took 0.4-0.9 s.
- Korea day-1737, same step: 1.00-1.62 s (t6209/korea-test.log, t6252b/tree-test.log). The t6274 probe
  (t6274/probe-test.log:119) puts 0.72 s of a 1.37 s step in cycle searches: 625,546 states, 2 searches stopped at
  the cap (`CYCLE_SETTLE_MAX`, 200,000 states). The two capped searches account for 400k of those states.
- No day-324 step table exists after T-6252: t6209/settle-test.log has only its mended and broken lists.

**Inferred (step 1 measures it)**
- The return fill is about 11.8 of day-324's 12.1 s. The parts timed without it came to 0.31 s.
- `faces_onto_pieces`, `home_saved`, `find_bundles` and `migrate_runs` were never timed on day-324. In code each is a
  single pass over stations, pieces or lines (`find_bundles` uses a 100 m grid), with no search.
- So the whole-network derive is about 1% of the step. Storing what it derives would save about 0.15 s.
- Today's figure is probably lower than 12 s: the fill's cost is cycle searches, and T-6252/T-6253 cut the mend's
  searches by about a third and then 40%.

## Why the fill costs what it does (from code)
- The fill searches a two-way rail line only when its stored return is missing, or fails `check_route_with`, and
  `keep_backs`' partner lookup also fails, and run 0 passes on its own (world/load.rs `reload_with`).
- On an old save (`cycle_lenient`) the check skips the "runs join" test. A stored return that only fails to join is
  therefore kept without a search. So the fill searches lines that hold no return, or hold one whose stops,
  platforms or one-track stops fail. Day-324 is level 41: saved 11-22 to 11-27, after T-3954 stored returns (11-21) and
  before stations were anchors. The fill judges its returns before `merge_old_stations`, while stations are still nodes.
- A search that finds a cycle stops early. One that finds none runs to the 200,000-state cap, and an exact loop then
  searches a second time with a relaxed lap. A found cycle is still thrown away when its run 0 differs from the saved
  path.
- What follows on a lenient load:
  - A line the fill closes counts as "ran" for `merge_old_stations` (load.rs:332) and `lay_old_passing`
    (passing.rs:444), and is not mended.
  - A line it can't close stays NoWayBack. The passing edit searches it again if the line is on a cut piece (impact.rs
    `rederive_ops`, Why::Broken). The mend searches it a third time: mend.rs:68 counts NoWayBack as ran.

## Simplest model and invariant
- **Invariant: a load searches a line's return only where the save holds none that runs, and at most once on any one
  network.**
- Today, within the fill:
  - The first half holds unless returns fail only because they are judged before the load's own conversions (stations
    still nodes, run rows migrated). Step 1 shows which.
  - The second half holds: each line is searched once on the fill's network. The searches after it (the passing edit,
    the mend) run on changed networks.
- **Why no change in load.rs keeps the same results**, so this plan is step 1 only:
  - *Skip the fill on lenient loads, leaving the mend to own missing returns.* The mend's `lay_line` lays Terminal
    scissors and cycle crossovers before it writes runs. Lines the fill closes on existing track today would get new
    track. The merge's and passing's `ran` would also lose them, and both undo or fall back on what `ran` protects.
  - *Move the fill after the merge and passing tracks.* This has the same `ran` problem. The passing edit's
    `rederive_ops` also assumes an edited line that runs holds its return (its debug_assert).
  - *Bound the search by cost.* This changes which returns are accepted. Her T-6179 lines ran 2-4 hour detour cycles,
    and that is a routing rule a player reasons about.
  - *Store what the derive works out.* It is about 0.15 s, about 1% of the step.
  - So if failed searches dominate, the cost is inside the search: a search that cannot close a cycle still settles up
    to 200,000 states. That is net/cycle.rs, which tree t6274 holds.

## Step 1: the probe (temporary, removed before the report)
- In `reload_with`, only when `load` is true, print with `eprintln!` (no `progress::step`: those show on the loading
  card) the seconds of each part:
  - the whole derive
  - `faces_onto_pieces`
  - `home_saved`
  - `find_bundles`
  - `migrate_runs`
  - `keep_backs`
  - the fill loop
  - the derive after the fill
- For each line the fill searches, print one row:
  - the line id
  - whether it held a stored return before the loop and, if so, the issue `check_route_with` gave
  - the milliseconds in autofill or seed, and in `on_track`
  - found or not
  - kept, or which condition dropped it: path moved, stops moved, or the strict check
- Also print counts of the lines skipped because their stored return passes, because they run once or have no path,
  and because run 0 fails.
- Run `t6179_day324_loads_in_time` on the tree. The orchestrator runs it if Astra's sandbox refuses (T-6272). In the
  same session, run the same test on master.
- Optional, one run: the same probe on Korea (`--save`, path in t6274/runs.ps1), to show the split on a newer save.

**Stop rules (step 1 always ends in a report; no production change in this task)**
- **The probe moved something.** Its mended and broken lists, or any line's digest line, differ from master's run in
  the same session. Stop and report: the probe has a side effect.
- **D: the parts outside the fill take at least half of the step.** Report the table. The next task stores the
  biggest part once instead of deriving it on every load.
- **F-kept: searches whose cycle was kept take at least half of the fill.** This is needed work, and its cost per
  state is T-6274's. Close T-6210 with the table, and note in T-6274's line that the first load's fill gains the same.
- **F-lost: searches that kept nothing take at least half of the fill.** Split them by whether the line held a stored
  return.
  - **A: mostly lines that held one.** Next task: "a saved return is judged on the network the load's conversions
    make". That changes the merge's and passing's `ran`, so lines may route differently. It is the orchestrator's
    call, with an ack, because how lines route is a rule a player reasons about.
  - **B: mostly lines that held none.** Next task, in track-rework after T-6274 lands: "a cycle search that cannot
    close fails fast" (net/cycle.rs), with the same routes and the same lines mended.

## Readers (from a search)
- `reload_with`: world/load.rs:18 (`loaded`), :24 (`reload`); wasm/saves.rs:173 (level 18 and older only). Owner:
  world/load.rs.
- The fill's `CycleInput::on_track` call: world/load.rs:69. Other callers, untouched: load.rs:278, :310, :791;
  passing.rs:405; wasm/crossovers.rs:1751; wasm/mend.rs:195; wasm/saves.rs:71. Owner: net/cycle.rs (t6274's).
- `keep_backs`: load.rs:47; tests runs_tests.rs:492, oneleg_tests.rs:1021. `migrate_runs`: load.rs:45; tests
  runs_tests.rs:430/454/488, mend_tests.rs:516.
- The "ran" sets the fill feeds: load.rs:332 (`merge_old_stations`), loops.rs:473 (`lay_old_loops`), passing.rs:444
  (`lay_old_passing`), wasm/mend.rs:68 (`mend_old_cycles`).

## Deletes
- The probe's prints, before the report. The tree's load.rs diff must be empty at the end.

## What the player will see
Nothing from this task: it measures and leaves no code. The follow-up it picks can shorten the "deriving the network"
step of an old save's first load. On T-6179's runs that step was 12 of 117 s natively (about 10%) and 22 of 213 s from
pick to map in the browser (about 10%). Today's share is probably lower. A save that loaded once and was saved again
does not pay most of it again: its returns are stored.

## Edit time
No change. The probe runs only inside a load, and is removed.

## Derived state
None.

## Production files
None kept. Launch with the probe's file and the note:

`--files "trainworld/sim/src/track/world/load.rs#reload_with,trainworld/notes/T-6210.md"`

Clear of t6274 (net/cycle.rs, fxhash.rs, wasm/touched.rs, wasm/kept.rs) and t6275 (app/src/map/lineBands.ts,
corridors.ts). wasm/load_timing_tests.rs is only run, not edited.

## Done command and tests
- `T6179_SECS=900 venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6179_day324_loads_in_time -- --ignored --nocapture`
  on the tree with the probe, and on master in the same session.
- After removing the probe: `git diff` on load.rs is empty, and `node trainworld/checks/gates.mjs --change docs`.
- Budget: "Loading, memory", but no benchmarks: no production change. Fixture: her day-324 save at the path in
  `t6179_day324_loads_in_time`; nothing new.

## Estimate and builder
- Similar finished Astra probes and sim fixes (notes/agent-tokens.jsonl): t6253p probe 19 min, T-6253 6.9 and 23.8 min,
  T-6145 14.8 min. Add the day-324 runs: about 1-3 min each now, two or three of them, which the orchestrator may have
  to run (T-6272).
- **About 30 min. Builder: Astra.** The TASKS line's 45-60 min assumed a speedup in the same task. This plan stops
  after the measurement, because no speedup in load.rs keeps the same routes.
- Order: independent of t6274 and t6275, so it can start now. T-6274 will lower the absolute seconds, but should not
  change which class of search dominates.

VERDICT: not a build plan. The simplest same-result model ("search a return only where the save holds none that runs,
once per network") already holds in the fill, as far as the code shows. What is left is either inside the search
(net/cycle.rs, after T-6274) or a routing change for old saves (the orchestrator's call), and step 1 says which.
edit time ok
derived state: none
visible: nothing from this task; its follow-up shortens an old save's first "deriving the network" step (about 10% of
day-324's load on 12-11)
gaps: the fill's share is inferred from a part-by-part test that left the fill out, and is from before T-6252/T-6253;
step 1 measures it
