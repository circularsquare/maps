# T-6348 + T-6393, design 4: one stop walk for price, turns and timetable (read-only, 12-13; nothing run)

For ask a-2026-12-13-46 (Anita's message: notes/T-6348-ask.md). Builds on notes/T-6348-diag3.md (verdict: one shared
stop walk), T-6348-design3.md, T-6348-plan.md, T-6393-plan.md and tree t6348's diff (base 157046812). Review:
notes/T-6348-design4-review.md (PASS with fixes; findings 1-5 and 7-9 are folded in below, 6 and 10 are in the ask).
Rows: R24 (stop only at a platform serving the arrival track and way), R49 (a set one-way stop stays), R27 (where a
train may turn back), "a set stop is kept at any cost", R21, R28. No rule's wording changes; R24's, R49's and R27's
code columns gain the walk. Paths are under `trainworld/sim/src/track/`.

## (1) Diag3's side finding, settled on master's code: a live bug

On master, t5348's L2 never stops at D. `build_run` (service/build.rs:134-135) calls `match_run` with run 1's stops
[C, D, A] and `must` empty: the only reversal is past E at a track end or stub, a `free_turn`, so `stop_reversals`
(net/validate.rs:544, compile.rs:1091) drops it. The greedy `match_stops` (net.rs:1599-1613) puts D on the eastbound
pass. `sides_ok` fails there (perdir.rs:324): D is in `ones` with the return side (`ones_of`, `can_one_stop`). The
per-stop retry (perdir.rs:341-349) runs the same greedy match on the same list, so D ends unstopped at the nearest node
(:364): `run.away`, `run.pass[1] = true`. The tree's failing assertion printed the same away list (diag3: "stop 1 away"
in all four failures). Unverified: that `can_one_stop(D)` holds for the test's station (perdir.rs:215-220). Today:
- `with_ends` drops D from the timetable (no dwell, build.rs:306, :321). The rider network (`demand_islands`,
  wasm/demand.rs:186), the spacing pass (gap_pass.rs:690) and the line strip (span.rs:315 `SPAN_PASS`) treat it as passed.
- The stop list, the platform circle and the router's price still count D as served. Nothing reports it: `check_run`
  discards `stopped` (validate.rs:384) and `has_unserved` checks only run membership (runs.rs:1036).
**Shape players can hit:** a set one-way stop (a clicked platform, or a shift-click one-way) at a station the run
first passes going the other way, then serves after turning back further on. Example: a line ends at C but runs on
to turn back at a track end or at another line's station, and the player clicks the return platform of a station in
between. The mirror case at a line's start does the same (the line leaves its first stop the wrong way, the T-5200
shape). t5348 only checks that D is in the stop list, so no test catches it. A cousin with no one-way mark: a clicked
platform on a stop in both runs, first passed the other way. With no `legs` the side check is skipped (perdir.rs:324),
so the train stops at the first pass, on the platform the player did not click (shape 6 below).

## Simplest model and invariant

**Model.** One function answers "where does this run serve each of its stops". `runs.rs` `serve_walk(net, stands:
&[Stand], vias, path) -> Visits { at: Vec<u32>, served: Vec<bool> }`: stop 0 at entry 0; stop i (0 < i < last) at the
first entry after stop i-1 and its waypoints where `stand_at` holds; the last stop only at the path's last entry, as
`settle_auto` (runs.rs:742-744) and `check_run` (validate.rs:380) require today. "Stand_at holds" is "arriving on the
right track, from the right side, at the set platform". A stop with no such entry is unserved.

**One stand list.** The router's layers and the walk read one list built in one place: `run_stands(c, r)`, the
tree's `append_layers` Stand list. A stop with a stored `RunStop` gives `RunStop::stand()`. A stop with none (a loop
with no stored run 1, whose run 1 comes from `c.runs[1]`: cycle.rs:115-116, :636) gives a bare Stand of its node:
`serves` = node, no pin, no side, as the router's layer does today. `Layer::Stop` holds that Stand. propose.rs
`into_cands` (:200-214), which keeps its own copy of the side and place test and destructures `Layer::Stop`, calls
`stand_at` on the same Stand.

**The one-way side.** `RunStop::stand()` sets `Stand.side = Some(side)` when the stop's stored `one` flag is set (the
player's mark, R49) and `side < 2`. `stand_at` applies it only where `can_one_stop(serves)` holds, so a station one-way
by its own track stays R24's alone, as today. Pinned stops already carry their side. The retry diag3 asked for comes
free: a visit on the wrong side never matches, so the walk goes on to the later visit. The sim's old one-way set,
`ones_of` (runs.rs:780-791: a stop in one run only, `can_one_stop`, never reads `one`), stays for the station-list
readers below. They differ on a stop stored in one run only without the mark (an Auto stop R50 or E23 placed): the
timetable side-checked it before and no longer does; it stands by R24 and its stored place. On paths the router made
the two agree, because `settle_auto` writes down the side the router used. An unpinned one-way stop's side is still
overwritten by `settle_auto` (runs.rs:750-753; with the side in the Stand that writes the same side back) and reset by
`autofill_in`'s `keep_role` (runs.rs:454-455) when the stop becomes or stops being an end. After a reset, the next
route picks the direction by whichever pass the quickest cycle reaches first.

**The router agrees by construction.** A router state whose entry stands at its layer must leave the layer (cycle.rs:904,
`if at_stop { ku + 1 }`), so the router stops at exactly the entry the walk finds, for paths it makes. The one place
it leaves a layer without that test is a proposed crossover (cycle.rs:913-915, `into_cands`); with the shared Stand and
the `price_slots` assertion (L1) that is checked too. For paths it never made (old saves, `line_back`, base paths) the
walk is still the answer.

**Where a train may turn back (R27).** `match_run` also refused a run whose reversal is neither free nor at a stop
(`must`, build.rs:134-135, validate.rs:383-386). That check moves beside the walk: `reversals_ok(net, path, &Visits,
lends)`, true when every `path_reversals` entry is a served entry (`Visits.at` where `served`), a `free_turn` over the
run's stops, or a turn the turn walk lends (`Lends`). `build_run` returns None on false, as on `match_run`'s None
today, and L3's `check_run` reports it. One shape moves: a stored path the old matcher matched at a later pass where
the train reverses (tests.rs:1903, `match_stops(&[5, 1, 6, 1, 7], &[5, 1, 7], &[3])`) is served at the first pass
whose stand holds, so that reversal is no longer at a stop. The router never makes such a path (it takes the first
pass), so only old stored routes can have it. L0's probe counts them (class e).

**Blueprint platforms.** `stand_at` counts every platform (runs.rs:71); the timetable passes platforms still in the
blueprint on a running line (`run_passes_as(.., on.running)`, build.rs:140, net/stations.rs:829-845, T-5066). Both
stay: `pass[j] = !served[j] || run_passes_as(..)[j]`. The turn walk and the price read `served` only, on both sides,
as `stops_at` (build.rs:151) and `turn` (:200) do today, so the two-sided assertion does not fire on blueprint tests.

**Why nothing simpler.** Storing the router's indices on the line was ruled out in diag3 (old saves and `line_back`
need the walk anyway, and stored entries need repair after every path remap). Keeping `match_run` and pinning it to the
router by test is the two-matchers state that took 21, 4, 3 and 4 failures without converging. The walk is the tree's
`turn_stop_indices` with a served flag, the last-stop rule and the one-way side added.

**Invariant.** For every run and its path, `serve_walk` is the only place that says which stops the run serves and at
which entry, for the price (`cycle_cost`/`lap_price`), the turn walk (`run_turns`), the timetable (`stop_idx`, `away`,
`pass`, `turn`) and dwells, `settle_auto`, and after L3 the editor readers in the table. The router's stops on any
cycle it returns, candidates applied, equal `serve_walk` on that cycle. So the free turns priced equal the free turns
stood, with no tolerance. The station-list helpers marked "stays" are named copies for the code health review; the
three line readers marked "task" are a filed follow-up.

## (3) What moves for players, step by step

1. **The bug shape (applies on load):** trains stop at the set one-way stop on the pass that matches it. Riders can
   board and disembark there, and the round trip gets one dwell longer (the line's dwell, 30 s by default).
2. **Design3's shape (applies on load):** a station the run passes without stopping no longer splits a stretch for a
   lend or a fresh departure. Those trains stop standing a second turnaround, up to 3 min quicker a round trip.
3. **A one-way stop the player set, not pinned** (old one-way marks are migrated this way, migrate_runs/`ones_from_old_pins`),
   keeps its arrival side when the line is next rerouted. Before, the router only leaned 0.05 s toward that side, and
   `settle_auto` then wrote down whichever side it used. With automatic crossovers off and no way to that side, the
   stop is unserved (see "unserved set stops"). Stored routes don't move on load (R32). Exception: after `keep_role`
   resets its side, the next route picks the direction (model above).
4. **A stand-in stop** (R44) that the router stood at the station it serves: the timetable now dwells where the router
   stood, not at the node `match_run` matched. Rare.
5. **A stop after a waypoint:** `settle_auto` records the platform where the train really stands. Before, it searched
   without the waypoints. Rare.
6. **A clicked platform on a stop in both runs, first passed the other way (applies on load):** trains stop on the
   clicked platform on the later pass instead of the other platform on the first pass. Riders board on the platform
   the player picked; the dwell moves from the first pass to the later one.
7. **An old stored route that reverses at a later pass of a stop** (class e): see the stop rule in L0.
**Whose timetables change:** saves with shapes 1, 2 or 6 change on load. Shape 3 changes on the next edit. I can't
name the saves without running anything: L0's probe counts them on her saves and the perf saves, and the
orchestrator's NYC figure diff at landing shows the lines that move most. No controls, no in-game text. One changelog
item (area lines, `--fix`): "Trains now stop at the platform you set, even when they pass the station going the other
way first."

**Unserved set stops (review finding 6, waits on Anita).** After the fix, a set stop (pinned or one-way) with no
matching entry on a stored path is still dropped from the timetable, listed, and not shown broken. That breaks
track-rules lines 20-22 ("the line shows as broken") in other shapes: a platform removed, a place mismatch. L3's
`check_run` can refuse it, at the cost of one more route search per such line on every load until T-6324. L0's probe
counts these lines (class f). Whether L3 does it is in the ask.

## (4) Files, functions, readers, deletes

Production: `runs.rs#Stand#stand_at#RunStop::stand#run_stands#serve_walk#reversals_ok#settle_auto`,
`net/cycle.rs#append_layers#Layer#Pass::stops#priced_stops#route_cycle_search` (`turn_stop_indices` moves out),
`net/propose.rs#into_cands`, `wasm/platforms.rs#price_slots`, `net/validate.rs#run_turns#end_turns_on#end_turns`,
`service/build.rs#build_run`, `runs.rs#run_stops_opt_of` (its association passed out to `build_run`),
`perdir.rs#place_passed` (the nearest-node placement for unserved stops, cut out of `match_kept`). L3 also touches
`net/validate.rs#check_run#check_one_track`, `net/paths.rs#stop_places#stop_platforms_built`,
`platgoal.rs#run_places#platform_misses`, `wasm/lines.rs#pass_slots#passed_stations`, `vias.rs#vias_now` and the hop
test at vias.rs:123.

Readers, by search (master a7b7befee plus the tree, and the review's additions):

| Reader | Today | After |
|---|---|---|
| router, cycle.rs `Pass::new` (tree `append_layers`), `stops` :800 | `RunStop::stand`, first match forced | `run_stands`, with the one-way side |
| propose.rs `into_cands` :200-214 | own copy of the side and place test | `stand_at` on the layer's Stand (L1) |
| `cycle_cost`, `lap_price` (tree `priced_stops`) | tree `turn_stop_indices` | `serve_walk` |
| validate.rs `run_turns`, `end_turns_on`, `end_turns` (balloon_tests.rs :225, :333) | indices passed in or walked | `serve_walk` |
| build.rs `build_run` :134-151, :187, :200 | `match_run` + `stop_reversals` | `serve_walk` + `reversals_ok`, by the passed association |
| runs.rs `settle_auto` :739-763 | its own `stand_at` loop, no waypoints | `serve_walk` entries |
| L3: validate.rs `check_run` :384, `check_one_track` :448; paths.rs `stop_places` :219 (polylines.rs:307), `stop_platforms_built` :155, :165 (whether a line may run); platgoal.rs :171, :201; lines.rs `pass_slots` :1441 (R67), `passed_stations` :657; vias.rs :123 (callers wasm/crossovers.rs:2154, wasm/vias.rs:283: does a cycle pass a waypoint in its hop), :300 and :340 (`vias_now` rewrites a waypoint's stored hop) | `match_run` | `serve_walk` |
| task: perdir.rs :604 (`path_serves`) and :625 (return-run waypoints, `back_vias_ok`); wasm/detour.rs:27 (the crossover detour offer's hops); wasm/route_search.rs:174 (turn-back offers) | `match_run` / `path_serves` on the line's own run and path | follow-up task, below |
| stays: perdir.rs `way_stops` :412 and :453, :476, :530, :608; runs.rs `autofill_in` :559, and `path_serves` at :538, :624 (R50's "the run that passes it", before stops are placed); migrate_runs.rs :33; route_search.rs :146, :217, :304; direct `match_stops`: net/edit.rs:326 (`branch_end`), wasm/lines.rs:1309, wasm/route_search.rs:237 (`every_pass`) | `match_run` / `match_stops` / `path_serves` on station lists with no RunStops | unchanged, named as copies for the code health review |

**Follow-up task (the orchestrator files it; line track-simplify, P3).** Title: "Offers and the way-back check read
where trains stop". Context: after T-6348, three readers still match a line's own run against its path their own way:
the turn-back offers, the crossover detour offer, and the check that a reused way back passes run 1's waypoints in
their hops. Goal: on a line with a one-way stop its train first passes the wrong way, those offers and that check
judge the stops where the trains stop, so a waypoint between the two passes is filed in the right hop and an offer
isn't made or refused on a stop the train doesn't make.

**build_run's association.** The sim's stop list stays as it is: simple lines pad it with the other direction's
one-way stops (`routed_back_stops`, `fwd_stops`), and the timetable rows, gap_pass, span and demand index by it. That
padded list is built by `run_stops_opt_of` (runs.rs:827-841, through `run_nodes` at build.rs:341 and runs.rs:1103),
which already knows each entry's RunStop. Pass that association out (`Vec<Option<usize>>`, the run-stop index per sim
entry), as `platform_set` does (runs.rs:165-170). An entry with `Some(i)` takes `Visits.at[i]` and `served[i]`; an
entry with `None` is away and placed by `place_passed`. No re-matching by node or `serves`, so a padded station a
later stand-in serves can't take the stand-in's visit, and no subsequence assertion is needed. `end_once` still
clears stop 0, and `end_back` (T-5200) is unchanged.

**Deleted:** in `build_run`, the `match_run` call and its `stop_reversals`, design3's served-pair filter, and the
two-sided recompute in the test block. cycle.rs `turn_stop_indices` (moved). `settle_auto`'s own walk loop.
`into_cands`' own stand test. If the suite is green at L2: T-6348-plan step 6 (the slot-bound allowance,
`route_with`'s margin and retry, `stop_edit_tests.rs` `t6342_near_miss_retries_unbounded`, DECISIONS.md's T-6342
pricing lie). At L3, the listed `match_run` calls. `match_kept`/`match_lent` stay for the station-list readers. The L0
collector and probe are removed by the stage that no longer needs them.

## (5) Tree t6348: kept as the base

Keep it. Its diff is most of the shared parts: `TurnState`/`Turn`/`Lends` (T-6393's single reversal rule),
`run_turns`, `open_end_turns` over `CycleRuns`, `append_layers` (one Stand list for the router and the walk, becomes
`run_stands`), `turn_stop_indices` (becomes `serve_walk`), `assert_price` with `cost_s` carried out to `price_slots`,
the per-run shunt cache, `t5348_corridor` and the untracked `cycle_price_tests.rs`. Master has not touched any of its
sim files since 157046812 (30 commits, only conns/costs/spread/save/other wasm files), so the rebase should be clean.
The only part that gets rewritten is design3's build_run filter. The tree's `registry.json` and `market-rows.json`
changes are not T-6348's: restore them before landing.

## (6) Stages and landings (Opus: a quiet wrong stop survives; minutes from T-6342/T-6348 runs of 6-15 min each)

L0-L2 are stages in tree t6348. They land as one commit (`--task T-6348,T-6393`), because the tree's assertion fails
until L2. L3 is its own landing. Between the landings the editor is no worse than today.
- **L0, list every disagreement (about 30 min).** Rebase the tree. Add the test-only collector (item 7) and an
  ignored probe test. The probe loads `T-007-real-nyc.save`, the other perf saves and her saves in docs/test-scenes.md,
  and counts per save the runs where `serve_walk` and `match_run` disagree on served stops or entries, with two
  classes of its own: (e) a stop `match_run` placed at a reversal entry that the walk serves at an earlier pass, and
  (f) a set stop the walk leaves unserved. One full run with the collector on, one probe run. Write the table to
  notes/T-6348-log.md. No production change. **Stop rule for class e:** none on her saves and the perf saves, then
  `reversals_ok` refuses them like any stray reversal; any, then stop and report (save, line, run, both entry lists)
  before L1, since it is a choice about old routes.
- **L1, one stand rule, one walk on the price side (about 55 min).** `Stand.side`, `run_stands`, `serve_walk` and
  `reversals_ok` in runs.rs, `Layer::Stop` holding the Stand, `into_cands` on `stand_at`, `priced_stops` and
  `run_turns` reading the walk, `settle_auto` reading it. Under `cfg(test)` in `route_cycle_search`, assert that the
  router's stop entries (from its states' `k`) equal `serve_walk`, beside `assert_price`, when the search has no
  candidates. In `price_slots` under `Bound::Check`, assert the same on the applied path, which covers candidates.
- **L2, the timetable reads the walk (about 45 min).** `build_run` on the passed association, `reversals_ok`,
  `end_turns_on` given `Visits.at`, `turn`/`pass`/`away` from it (blueprint rule above). The two-sided assertion stays
  (`assert_eq!`, full lists): priced turns from `cycle_cost`'s `run_turns` against the sim's `end_turns`. Re-run the
  collector and expect an empty file. Then remove the collector, do plan step 6 if the suite is green, add a
  regression test (t5348 with D clicked: run 1 does not pass D and stands a dwell there), and file the changelog item.
  Rows: R24's, R49's and R27's code columns gain `serve_walk` / `reversals_ok`. No new row: the fix makes the code
  match R24, R49, R27 and "a set stop is kept".
- **L3, the editor reads the walk (about 65 min, own landing).** The L3 rows in the readers table: the line check and
  whether a line may run, the drawn stop spots, R67's passed platforms, the passed-stations list, and the waypoint hop
  readers. Without this, those can still disagree with where trains stop on shape 1 (D drawn and numbered at the
  wrong pass, a waypoint between D's two passes filed in the wrong hop). If Anita says yes to finding 6, `check_run`
  also refuses a set stop the walk leaves unserved. Remove the probe.
Total about 3 h 15 min if no stop rule fires (first sized at 2 h 45; the folded review fixes add `into_cands` and its
assertion at L1 and the waypoint and may-it-run readers at L3). Budget 3 h 15 to 3 h 45: L0 waits on two full runs
plus the probe, L2 carries an unsized class c and plan step 6, and a stop rule fired in each of the four earlier
rounds. Done command per stage: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then
`node trainworld/checks/gates.mjs --change fix`. Row: trip figures, sim. The orchestrator runs the NYC figure diff.
**Stop rule:** if a rerun of the collector is not empty, or a router assertion fails, stop and report the line, run,
class and both lists. Never add a tolerance or change an expected value.

## (7) The test: the collector runs first

In `build_run`'s `cfg(test)` block (the tree's): when `TW_PRICE_SIM_LOG` names a file, append one JSON line per
disagreement instead of panicking (open in append mode per line, since test threads run in parallel). Fields: test
thread name, line, run, both free-turn lists, the price's indices (`turn_stop_indices` on the run's own stops), the
sim's `stop_idx` and `away`, `serve_walk`'s `at` and `served`. Class: (a) served sets differ, (b) same served set
but different entries, (c) same entries but different turns, (d) the entries differ but the turn lists happen to
agree. Without the variable, the `assert_eq!` stays as written. One full run lists the whole disagreement surface.
Classes a, b and d are what L1-L2 remove. Class c is `TurnState`'s (lends, `came_in`) and goes in the log as its own
list for L2 to clear. Classes e and f are the probe's (L0).

## What the player will see

A stop you set to one direction, at a station the train first passes going the other way before turning back further
on, now gets served: trains stop there on their way back, and riders can board and disembark. Before, the line listed
the stop but its trains ran through without stopping. Those lines' round trips get one dwell longer. A platform you
clicked at a station both directions stop at is used even when the train passes it the other way first; before, the
train stopped at the first pass, on the other platform. Lines that run through a station without stopping on their way
to turn back stop standing a second turnaround there, up to 3 minutes quicker a round trip. These change timetables
when a save loads. A one-way stop you set keeps its direction the next time the line is rerouted. Nothing else moves:
no new controls or text, and one changelog fix. Whether a set stop the train can no longer reach shows the line as
broken is Anita's call (finding 6).

VERDICT: build the one shared stop walk (`serve_walk` over one stand list with the one-way side) on tree t6348 as the
base. Stages L0-L2 (about 2 h 10 min) land together and fix a live bug on master (set one-way stops passed the other
way first are never stopped at). L3 (about 65 min) moves the editor's own readers onto it.
