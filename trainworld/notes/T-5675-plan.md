# T-5675 plan: readers work from the runs (stage 84-3a)

Revised 12-08 against T-5674 as it landed (ffe4f18b0) and Neon's check (notes/T-5675-check.md). Line numbers are from master at ffe4f18b0. Paths are under `trainworld/sim/src/track/`. Builder: Gemini Neon.

## Simplest model and invariant
- **The stored runs are the one answer to "which station does run r stop at for stop j".** One read, `runs::run_nodes(runs, stops, r)`, replaces every reader that works it out again from `stops`, the path and the `picks` copy (`way_stops`, `fwd_stops_of`, `back_way_stops`, `picks_with`).
- **Invariant:** for every reader, run r's stop node at stop j is `run_nodes(line_runs(l), line_stops(l), r)[j]`, and the line's stand-ins are `picks_of(line_runs(l))` (runs.rs:601).
- **`run_nodes` gives one entry per stop.**
  - The two ends are `stops[0]` and `stops[last]`. A run turns back there and never stands in (runs.rs:430-432). A part of a line keeps the ends `line_stretch_with_back` cut it at, as `way_stops` did (perdir.rs:638).
  - Each stop between is the node of the next RunStop of `runs[r]` whose `serves` is that stop. The walk goes in run 0's order (run 1 backwards) and moves on only at a match. If there is no match, the stop itself (the run passes it).
- **Not moved, on purpose:** readers that need the listed station's own place on run 0's path (a heading, a cut point, the writer's `own_ways`) keep matching the listed stations. T-5674's writer gives run 0 a stand-in only where its path passes it between the neighbouring stops (runs.rs:464-466), so today every path passes the listed stations. T-5866 moves these readers when it lifts that limit (list below).

## What the player will see
Mostly nothing.
- Where the service, the validator or the track chip in the stop list worked out a different stand-in from the one stored on the runs, trains now stop where the runs say, which is where the route already stands. The NYC figure diff at landing shows how many lines move.
- The track chip, a click adding a one-way station, and a tap on a station beside a one-track stop now offer only stations of the stop's complex. A station within 300 m but outside the complex is no longer offered (her 12-05 call; T-5674's writer already follows it).
- A station a line's train stands in at no longer shows as passed by that line.
- No new text. One changelog item: "The track chip offers only stations joined to the stop's station."

## Changes
- **runs.rs:** add `run_nodes` beside `picks_of`. `routed_back_stops` (:775-782) uses `run_nodes(&self.runs, &self.stops, 1)` reversed, in place of `back_way_stops`. Its reader cycle.rs:172 is unchanged.
- **perdir.rs**
  - New `serving_members(s, th, skip, cx) -> Vec<u32>`: the member test now inside `serving_station` (:172-180), nearest first. `serving_station` becomes: its own station, else `prefer` if it is in that list, else the list's first. The chip's choices also use it, so the chip and the writer offer the same stations.
  - `way_group` (:127): the 300 m walk (:133-134, :138-140) moves into `way_station` (:146). Its one caller is `old_picks` (:816), the rule that saves from before stored picks are loaded by; T-5677 deletes both. Three readers lose the walk: `way_others` (:204, click), the `stop_ways` choices (:713) and `stand_in`'s T-4715 tap (:807).
  - `stop_ways` (:684): `fwd` and `back` come from `run_nodes(.., 0/1)` (:689). `picks` (:685, read at :686, :704, :710) becomes `picks_of(self.line_runs(l))`. Choices are `own.chain(serving_members(s, h, &taken, &cx))`. The path match for headings (:690-708) stays.
  - `stand_in` (:744): returns `Out` (:768-772) when a RunStop of either run serves `s` at node `m`. `picks` (:748, read at :801) becomes `picks_of(..)`.
  - `keep_backs` (:943): work out one `fwd` per line.
    - A line with no runs yet (a save from before level 72, the same test as migrate_runs.rs:178) takes run 0 from `way_stops(stops, path, rules, picks)` on the saved picks, as `fwd_stops_of` did. This is needed because `migrate_runs` runs after `keep_backs` (world/load.rs:46-50).
    - Any other line uses `run_nodes`.
    - The `fwd` goes to the three `check_route_with` calls (:983, :986, :994). T-5677's one table removes this branch.
- **net/validate.rs** `check_route_with` (:400): the last parameter becomes `fwd: &[u32]` (run 0's stop nodes) in place of `picks`, used at :421.
  - `check_run`'s match of the listed stops (:391) stays (T-5866).
  - Callers pass `&run_nodes(<its runs>, <its stops>, 0)`: validate.rs:322, world/load.rs:59, :62, :74, :105 (drop `picks` at :56), wasm/onetrack.rs:258, :300. `keep_backs` passes its own `fwd` (above).
  - Tests: wasm/plats_tests.rs:271, wasm/tests/route_tests.rs:315, world/impact_tests.rs:803.
- **net/paths.rs** `stop_platforms_built` :302: use `run_nodes(self.line_runs(l), stops, 0)` and drop `picks` (:299).
- **vias.rs** (track/, not wasm/) `vias_now` :253-256: run `stop_nodes_for` and `match_run` on `run_nodes(.., 0)`. `resolve` (:292) still names hops by the listed stops. This makes it agree with `via_slot`, which already placed vias by run 0's stop nodes.
- **wasm/vias.rs** `via_slot` :270 and `via_slot_relaxed` :345: `run_nodes(&d.runs, &d.stops, 0)` in place of `fwd_stops_of`.
- **service/build.rs**
  - `build_run` :75: `run_nodes(net.line_runs(l), on.stops, 0)`. Line :126 then matches that list, so it needs no edit.
  - `build_on` :355: `picks_of(net.line_runs(l))`.
  - The car fit at :360-362 runs over `stops`, `run_nodes(runs, stops, 0)`, `run_nodes(runs, stops, 1)` and `back_st`. It no longer calls `way_stops`, which gave nothing where it failed to match.
- **platgoal.rs**
  - `line_places` :480-486: run 0's list comes from `run_nodes(self.line_runs(l), stops, 0)`, and `pick_by_track` (:482) reads `picks_of(..)`. It stays a reading of the path (below).
  - Delete `stops_at` (:383-396), `StopsAt` and `moved_at` (:53-73). They have had no caller since T-5674.
- **world/impact.rs:** `Frozen::capture` :47 and `diff_impact` :345 read `picks_of(net.line_runs(l))`.
- **wasm/stopchip.rs** `set_stop_pick` :31-47:
  - Refuse where `!serves_heading(at, heading)`, which was `picks_with`'s only refusal.
  - Find `run_idx` as now (:42-47).
  - Return 1 where that run's stop for `stop` is already at `at`, or where the run has no stop there and `at == stop`.
  - Then the edit as now.
- **wasm/lines.rs**
  - `line_one_stops` :575 and `one_way_insert` :1328 read `ones_of(net, net.line_runs(id), net.line_one_way[id])`.
  - `passed_stations` :705-719: match `run_nodes(&d.runs, stops, 0)`. Skip a node that is the gap's listed stop or its run-0 node at either end.
  - `stopped_at` :1400-1410: match the same list. Insert `station` into it and into `d.stops` at `pos`, check the first list, return the second.
- **Tests:** wasm/oneleg_tests.rs:1083 asserts `back.stops == d.routed_back_stops(&a.w.net, l)`, the naming the edit pass uses. Plus the three `check_route_with` test calls above.
- **docs/track-and-service.md:**
  - :913 "same complex, or within 300 m" becomes "same complex".
  - :1558 "in `way_stops`" becomes "in the line's runs".
  - :1561-1562 "others of its group" becomes "others of its complex".
- **notes/T-5675.md**, Deletes block: `symbols: picks_with, picks_gone, back_way_stops, fwd_stops_of, stops_at, StopsAt, moved_at` and `net lines: <= 0`.

## Deleted, kept, handed on
- **Goes:**
  - `picks_with` (stopchip.rs:36) and `picks_gone` (no caller).
  - `back_way_stops` (runs.rs:779, oneleg_tests.rs:1083).
  - `fwd_stops_of` (paths.rs:302, validate.rs:421, build.rs:75, wasm/vias.rs:270, :345).
  - `stops_at`, `StopsAt` and `moved_at` (no callers).
  - The 300 m walk for the chip, clicks and taps.
  - About -45 lines net.
- **Kept for T-5680 (84-5b):** `way_stops` and `way_runs`. Callers left after this task:
  - `back_own` (perdir.rs:863), used by `partner_back` and `part_back` (paths.rs:474-479).
  - `old_picks` (:818), migrate_runs.rs:154 and keep_backs' branch for lines with no runs. All three are T-5677's.
- **`line_places` stays.** Neon listed it for deletion, which is wrong for now: after a planned-track edit, the run stop holds `{node 4, side 0, place None}` while the route stops at place 2 (notes/T-5679.md:37-41). So the runs can't give a platform there yet, and passing.rs:409, wasm/platforms.rs:228, `plats_now` (:466) and overtake/tests.rs:481-492 keep reading it.
  - New task to file: "Planned platform edits settle the lines stopping there" {L:track-rework}. Goal: platforms are read from the runs, and `line_places` goes.
- **For T-5866** (these readers need the listed station on run 0's path):
  - `check_run`'s match (validate.rs:391).
  - `autofill_in`'s match (runs.rs:391). `own_ways` at :454 reads the hint at the listed station's own place, and fresh hints (wasm/lines.rs:1317, :1390) are routed through the listed stations.
  - The headings in `stop_ways` and `stand_in` (perdir.rs:690-708, :753-764).
  - `line_stretch_with_back` (paths.rs:393). Its places become the cut ends of a part (:394-395, :422), which `run_nodes` and `part_back` keep at the listed stations.
  - `part_back`'s `back_own`, and the rest of the list in notes/T-5674.md:102.
- **Stored copies still read, for T-5680:** wasm/links.rs:1261, wasm/onetrack.rs:216, legacy.rs:289, the `!d.picks.is_empty()` guard at wasm/vias.rs:269 and :344, and `line_rules`.

## Neon's check, finding by finding
1. The Deletes list in notes/T-5675.md: holds. Fixed by the block above.
2. Assumption 5 (the validator fix): holds. It did not land: validate.rs:351-356 only adds `path_runs`, and master has no `by_station` fallback or `match_run_by_station`. No removal of either is claimed.
3. The six appended readers:
   - lines.rs:707, lines.rs:1402 and vias.rs:255 get edits.
   - build.rs:126 needs none: it matches the list from :75.
   - paths.rs:393 and runs.rs:391 should not move in this task; the reasons are in the T-5866 list.
4. oneleg_tests.rs:1083: holds; edited.
5. `keep_backs` runs before `migrate_runs`: holds (world/load.rs:46-50). Fixed by the branch for lines with no runs.
6. Stale line numbers: every number here is from ffe4f18b0.
7. Housekeeping: the old preamble and verdicts are gone, the builder is Gemini Neon, and the fixture is named below.

## What T-5674 landed that this relies on
- The writer stores the serving node (runs.rs:404-425).
- `picks_of` exists, and `serving_station(.., cx, prefer)` takes the complex (perdir.rs:165).
- `resplit_routed` (runs.rs:653) runs after edits and on reload (world/load.rs:88-110). A refused re-split keeps the old runs, which the router also runs.
- Run 0 stands in only on its own path (runs.rs:464-466).

## Edit time and derived state
- **Edit time ok.** `run_nodes` is one walk of a run.
  - It replaces `stop_nodes_for` plus up to two `match_run`s per call in: the service build (every line, every build), `check_line`, the chip, and `line_platform_users`' loop over all lines (wasm/platforms.rs:219).
  - The 300 m walk scanned every node in the world per call (perdir.rs:138). It is gone from chip reads, clicks and taps.
  - No new loop, cache or step after an edit.
- **Derived state: none new.** On the edge: `line_places` stays a reading of the path for platforms until planned-track edits settle their lines (the task to file above).

## Done command, fixture, budget
- **Gates** (`worker_allowlist.py` allows the first five, per Neon; `gates.mjs` is every worker's standard landing gate):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the car fit can change capacity)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
  - `node trainworld/checks/deletes.mjs trainworld/notes/T-5675.md`
  - `node trainworld/checks/line-limit.mjs`
  - `node trainworld/checks/gates.mjs --change refactor`
- **Fixtures:**
  - runs_tests.rs:435 `kerbside_complex(right_hand)`: one-way legs N and S in one complex, used by the test at :473.
  - The E/W one-track pair in `an_auto_stop_stands_at_the_complex_station_serving_its_way` (:530).
  - No scene in docs/test-scenes.md has a complex.
- **New assertion:** a helper `readers_agree(a, l)` in runs_tests.rs. At every stop, the chip's `at` (where it serves that way) and the service's stop node per run (`stop_node`) equal `run_nodes`. Call it at each step of the test at :473 for P-N-Q, and once in :530.
- **Stop rules:**
  - More than 10 tests fail on the first run: write the cause table and hand back.
  - A failure doesn't reproduce on the two fixtures within 2 runs: stop and report the shape needed.
- **Budget row:** "Trip figures, sim". The orchestrator runs the NYC figure diff at landing.

## Production files
- Code: runs.rs, perdir.rs, platgoal.rs, net/validate.rs, net/paths.rs, vias.rs, service/build.rs, world/impact.rs, world/load.rs, wasm/stopchip.rs, wasm/lines.rs, wasm/vias.rs, wasm/onetrack.rs.
- Tests: runs_tests.rs, wasm/oneleg_tests.rs, wasm/plats_tests.rs, wasm/tests/route_tests.rs, world/impact_tests.rs.
- Docs and notes: docs/track-and-service.md, notes/T-5675.md.
- Read but unchanged: passing.rs, wasm/platforms.rs, wasm/standin.rs, wasm/route_search.rs, net/cycle.rs, overtake/tests.rs.

## Estimate
- Similar finished tasks: T-5672 took 32 minutes, T-5673 40, T-5814 103, T-5800 103 (launches.jsonl, landings.jsonl).
- This task is about 20 one-line swaps, five function bodies and one test helper: **about 80 minutes, Gemini Neon**.
- If the run reaches 70 minutes with the validator part still to do (`check_route_with`'s parameter, keep_backs, 13 calls), that part can be its own landing straight after. Nothing else depends on it.
- For T-5676: `stops_at`, `StopsAt` and `moved_at` are deleted here, and `line_places` and `plats_now` wait on the settle task. T-5676's plan drops those three names.

VERDICT: simplest
edit time ok
derived state: none
visible: the track chip, one-way clicks and taps offer only stations of the stop's complex (no 300 m neighbours), trains stop at the stand-ins stored on their runs, and a stand-in station no longer shows as passed.
gaps: two, handed on with owners: run 0's listed-stop matches (T-5866), and planned-track edits leaving runs unsettled so `line_places` stays (new task "Planned platform edits settle the lines stopping there")
