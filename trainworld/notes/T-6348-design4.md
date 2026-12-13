# T-6348 + T-6393, design 4: one stop walk for price, turns and timetable (read-only, 12-13; nothing run)

For ask a-2026-12-13-46. Builds on notes/T-6348-diag3.md (verdict: one shared stop walk), T-6348-design3.md,
T-6348-plan.md, T-6393-plan.md and tree t6348's diff (base 157046812). Rows: R24 (stop only at a platform serving the
arrival track and way), R49 (a set one-way stop stays), "a set stop is kept at any cost", R21, R28.
Paths are under `trainworld/sim/src/track/`.

## (1) Diag3's side finding, settled on master's code: a live bug

On master, t5348's L2 never stops at D. `build_run` (service/build.rs:134-138) calls `match_run` with run 1's stops
[C, D, A]. `must` is empty: the only reversal is past E at a track end or stub, a `free_turn`, so `stop_reversals`
drops it. `match_kept`'s first `match_stops` is greedy, so D lands on the eastbound pass. `sides_ok` fails there:
D is in `ones` with the return side (`ones_of`, `can_one_stop`). The per-stop retry (perdir.rs:341-349) calls the
same greedy `match_stops` again, which can only return that same pass, so D stays unkept: `run.away`,
`run.pass[1] = true`. The tree leaves `match_run` alone, and its failing assertion printed the same away list
(diag3: "stop 1 away" in all four failures). What that does today:
- `with_ends` drops D from the timetable (no dwell). The rider network (`demand_islands`, wasm/demand.rs:186), the
  spacing pass (gap_pass.rs:690) and the line strip (span.rs:315 `SPAN_PASS`) all treat it as passed.
- The stop list, the platform circle and the router's price still count D as served.
**Shape players can hit:** a set one-way stop (a clicked platform, or a shift-click one-way) at a station the run
first passes going the other way, then serves after turning back further on. Example: a line ends at C but runs on
to turn back at a track end or at another line's station, and the player clicks the return platform of a station in
between. The mirror case at a line's start does the same (the line leaves its first stop the wrong way, the T-5200
shape). t5348 only checks that D is in the stop list, so no test catches it.

## Simplest model and invariant

**Model.** One function answers "where does this run serve each of its stops". `runs.rs` `serve_walk(net, stops:
&[RunStop], vias, path) -> Visits { at: Vec<u32>, served: Vec<bool> }`: stop 0 at entry 0, then stop i at the first
entry after stop i-1 and its waypoints where `stand_at(stop.stand())` holds. That entry is "arriving on the right
track, from the right side, at the set platform". A stop with no such entry is unserved. `RunStop::stand()` gains the
one-way side: `Stand.side = Some(side)` when `one && side < 2`, checked in `stand_at`. That is the "plus the one-way
side". Pinned stops already carry theirs. The retry diag3 asked for comes free: a visit on the wrong side never
matches, so the walk goes on to the later visit. The router already works this way. A state whose entry stands at its
layer must leave the layer (cycle.rs:904, `if at_stop { ku + 1 }`), so the router stops at exactly the entry the walk
finds, for paths it makes. For paths it never made (old saves, `line_back`, base paths) the walk is still the answer.

**Why nothing simpler.** Storing the router's indices on the line was ruled out in diag3 (old saves and `line_back`
need the walk anyway). Keeping `match_run` and pinning it to the router by test is the two-matchers state that took
21, 4, 3 and 4 failures without converging. The walk is the tree's `turn_stop_indices` with a served flag added.

**Invariant.** For every run and its path, `serve_walk` is the only place that says which stops it serves and at
which entry. The router's stops on any cycle it returns equal `serve_walk` on that cycle. The price
(`cycle_cost`/`lap_price`), the turn walk (`run_turns`), the timetable (`stop_idx`, `away`, `pass`, `turn`) and the
dwells all read that one `Visits`. So the free turns priced equal the free turns stood, with no tolerance.

## (3) What moves for players, step by step

1. **The bug shape above (applies on load):** trains stop at the set one-way stop on the pass that matches it.
   Riders can board and disembark there, and the round trip gets one dwell longer (the line's dwell, 30 s by default).
2. **Design3's shape (applies on load):** a station the run passes without stopping no longer splits a stretch for a
   lend or a fresh departure. Those trains stop standing a second turnaround, up to 3 min quicker a round trip.
3. **An unpinned one-way stop the player set** (old one-way marks are migrated this way, migrate_runs/`ones_from_old_pins`)
   keeps its arrival side when the line is next rerouted. Before, the router only leaned 0.05 s toward that side, and
   `settle_auto` then wrote down whichever side it used. With automatic crossovers off and no way to that side, the
   line shows broken, as the track rules say for a set stop. Stored routes don't move on load (R32).
4. **A stand-in stop** (R44) that the router stood at the station it serves: the timetable now dwells where the router
   stood, not at the node `match_run` matched. Rare.
5. **A stop after a waypoint:** `settle_auto` records the platform where the train really stands. Before, it searched
   without the waypoints. Rare.
**Whose timetables change:** saves with shape 1 or 2 change on load. Saves with shape 3 change on their next edit.
I can't name the saves without running anything. Stage L0's probe counts them on her saves and the perf saves, and the
orchestrator's NYC figure diff at landing shows the lines that move most. No controls, no in-game text. One changelog
item (shape 1, area lines, `--fix`): "Trains now stop at a one-way stop they first pass going the other way."

## (4) Files, functions, readers, deletes

Production: `runs.rs#Stand#stand_at#RunStop::stand#serve_walk#settle_auto`,
`net/cycle.rs#append_layers#Layer#Pass::stops#priced_stops#route_cycle_search` (`turn_stop_indices` moves out),
`net/validate.rs#run_turns#end_turns_on#end_turns`, `service/build.rs#build_run`, `perdir.rs#place_passed` (the
nearest-node placement for unserved stops, cut out of `match_kept`). L3 also touches `net/validate.rs#check_run#check_one_track`,
`net/paths.rs#stop_places`, `platgoal.rs#run_places#platform_misses`, `wasm/lines.rs#pass_slots#passed_stations`.
`Layer::Stop` holds the `Stand` itself, so the router and the walk build it in one place (`RunStop::stand`).

Readers, by search (master a7b7befee plus the tree):

| Reader | Today | After |
|---|---|---|
| router, cycle.rs `Pass::new` (tree `append_layers`), `stops` :800 | `RunStop::stand`, first match forced | same, with the one-way side |
| `cycle_cost`, `lap_price` (tree `priced_stops`) | tree `turn_stop_indices` | `serve_walk` |
| validate.rs `run_turns`, `end_turns_on`, `end_turns` (balloon_tests.rs :225, :333) | indices passed in or walked | `serve_walk` |
| build.rs `build_run` :134-151, :187, :200 | `match_run` + `stop_reversals` | `serve_walk`, merged onto its stop list |
| runs.rs `settle_auto` :739-763 | its own `stand_at` loop, no waypoints | `serve_walk` entries |
| L3: validate.rs `check_run` :384, `check_one_track` :448; paths.rs `stop_places` :219 (polylines.rs:307); platgoal.rs :171, :201; lines.rs `pass_slots` :1441 (R67), `passed_stations` :657 | `match_run` | `serve_walk` |
| stays: perdir.rs `way_stops` :412 and :453, :476, :530, :608, :625; runs.rs `autofill_in` :559; migrate_runs.rs :33; vias.rs :123, :300, :340; route_search.rs :146, :174, :217, :304; detour.rs :27; paths.rs :155, :165 | `match_run` on station lists with no RunStops | unchanged, named as a copy for the code health review |

**build_run's merge.** The sim's stop list stays as it is: simple lines pad it with the other direction's one-way
stops (`routed_back_stops`, `fwd_stops`), and the timetable rows, gap_pass, span and demand index by it. Walk the
run's own `RunStop`s, then merge in order: a sim entry equal to the next run stop's `node` or `serves` takes its
`at` and `served`. Every other entry is away and placed by `place_passed`. `end_once` still clears stop 0, and
`end_back` (T-5200) is unchanged. Under `cfg(test)`, assert that the run's stops are a subsequence of the sim list.

**Deleted:** in `build_run`, the `match_run` call and its `stop_reversals`, design3's served-pair filter, and the
two-sided recompute in the test block. cycle.rs `turn_stop_indices` (moved). `settle_auto`'s own walk loop. If the
suite is green at L2: T-6348-plan step 6 (the slot-bound allowance, `route_with`'s margin and retry,
`stop_edit_tests.rs` `t6342_near_miss_retries_unbounded`, DECISIONS.md's T-6342 pricing lie). At L3, the listed
`match_run` calls. `match_kept`/`match_lent` stay for the station-list readers. The L0 collector and probe are removed
by the stage that no longer needs them.

## (5) Tree t6348: kept as the base

Keep it. Its diff is most of the shared parts: `TurnState`/`Turn`/`Lends` (T-6393's single reversal rule),
`run_turns`, `open_end_turns` over `CycleRuns`, `append_layers` (one Stand list for the router and the walk),
`turn_stop_indices` (becomes `serve_walk`), `assert_price` with `cost_s` carried out to `price_slots`, the per-run
shunt cache, `t5348_corridor` and the untracked `cycle_price_tests.rs`. Master has not touched any of its sim files
since 157046812 (30 commits, only conns/costs/spread/save/other wasm files), so the rebase should be clean. The only
part that gets rewritten is design3's build_run filter. The tree's `registry.json` and `market-rows.json` changes are
not T-6348's: restore them before landing.

## (6) Stages and landings (Opus: a quiet wrong stop survives; minutes from T-6342/T-6348 runs of 6-15 min each)

L0-L2 are stages in tree t6348. They land as one commit (`--task T-6348,T-6393`), because the tree's assertion fails
until L2. L3 is its own landing.
- **L0, list every disagreement (about 25 min).** Rebase the tree. Add the test-only collector (item 7) and an
  ignored probe test. The probe loads `T-007-real-nyc.save`, the other perf saves and her saves in docs/test-scenes.md,
  and counts per save the runs where `serve_walk` and `match_run` disagree on served stops or entries. One full run
  with the collector on, one probe run. Write the table to notes/T-6348-log.md. No production change.
- **L1, one stand rule, one walk on the price side (about 45 min).** `Stand.side`, `serve_walk` in runs.rs,
  `Layer::Stop` holding the Stand, `priced_stops` and `run_turns` reading the walk, `settle_auto` reading it. Under
  `cfg(test)` in `route_cycle_search`, assert that the router's stop entries (from its states' `k`) equal
  `serve_walk`. This goes beside `assert_price`, also only when the search has no candidates.
- **L2, the timetable reads the walk (about 45 min).** `build_run`'s merge, `end_turns_on` given `Visits.at`,
  `turn`/`pass`/`away` from it. The two-sided assertion stays (`assert_eq!`, full lists): priced turns from
  `cycle_cost`'s `run_turns` against the sim's `end_turns`. Re-run the collector and expect an empty file. Then
  remove the collector, do plan step 6 if the suite is green, add a regression test (t5348 with D clicked: run 1 does
  not pass D and stands a dwell there), and file the changelog item. Rows: R24's and R49's code columns gain
  `serve_walk`. No new row: the fix makes the code match R24, R49 and "a set stop is kept".
- **L3, the editor reads the walk (about 50 min, own landing).** The L3 rows in the readers table: the line check,
  the drawn stop spots, R67's passed platforms and the passed-stations list. Without this, those can still disagree
  with where trains stop on shape 1 (D drawn and numbered at the wrong pass). Remove the probe.
Total about 2 h 45 min. Done command per stage: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`,
then `node trainworld/checks/gates.mjs --change fix`. Row: trip figures, sim. The orchestrator runs the NYC figure diff.
**Stop rule:** if a rerun of the collector is not empty, or the router assertion fails, stop and report the line, run,
class and both lists. Never add a tolerance or change an expected value.

## (7) The test: the collector runs first

In `build_run`'s `cfg(test)` block (the tree's): when `TW_PRICE_SIM_LOG` names a file, append one JSON line per
disagreement instead of panicking (open in append mode per line, since test threads run in parallel). Fields: test
thread name, line, run, both free-turn lists, the price's indices (`turn_stop_indices` on the run's own stops), the
sim's `stop_idx` and `away`, `serve_walk`'s `at` and `served`. Class: (a) served sets differ, (b) same served set
but different entries, (c) same entries but different turns, (d) the entries differ but the turn lists happen to
agree. Without the variable, the `assert_eq!` stays as written. One full run lists the whole disagreement surface.
Classes a, b and d are what L1-L2 remove. Class c is `TurnState`'s (lends, `came_in`) and goes in the log as its own
list for L2 to clear.

## What the player will see

A stop you set to one direction, at a station the train first passes going the other way before turning back further
on, now gets served: trains stop there on their way back, and riders can board and disembark. Before, the line listed
the stop but its trains ran through without stopping. Those lines' round trips get one dwell longer. Lines that run
through a station without stopping on their way to turn back stop standing a second turnaround there, up to 3 minutes
quicker a round trip. Both change timetables when a save loads. A one-way stop you set keeps its direction the next
time the line is rerouted. Nothing else moves: no new controls or text, and one changelog fix.

VERDICT: build the one shared stop walk (`serve_walk` over `RunStop::stand` with the one-way side) on tree t6348 as the
base. Stages L0-L2 (about 2 h) land together and fix a live bug on master (set one-way stops passed the other way
first are never stopped at). L3 (about 50 min) moves the editor's own readers onto it.
