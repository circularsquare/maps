# T-8527 and T-8278 plan: one answer for where a run first stands, and picks that count every line

12-31, by reading only. Work counts are from the kept master counts (`artifacts/trainworld/edit-work/cache/`), not a new run. Paths are under `sim/src/track/`.
**Only part A is built from this file (the orchestrator, 12-31).** Part B is T-8278's own plan now, notes/T-8278-plan.md, a simpler model that wins over everything about B here, and its three code files went with it.

**Two landings, in this order.** A (T-8527) moves no route. B (T-8278) can, and a landing that moves routes has its figure diff to itself. They share no code file.

**Rule A (R40, R24):** the station panel, transfers and Edit stops name the platform a line's trains stand at. Exceptions: none.
**Rule B (R21 and the picking lines at the top of track-rules.md, words unchanged):** an unpicked stop leans off platforms other lines use, whichever way they run. Exceptions, both kept: a line that ends there doesn't count as running through (T-8406); picked stops don't lean.

## A. T-8527
1. `net/paths.rs`: new `start_point(came_in, first entry, built_only)`, the side and stop point: where the train arrived if a platform serves it there, else `first_stop_point_as`. `start_stand` becomes this with the platform's key, same answers as now.
2. `service.rs`: `stop_platform`, `platform_span` and `platform_spans` move from `Run` to `LineSvc` with the run's number. At a run's first stop `stop_platform` calls `start_point` with the last hop of the run before it (`after`: the other run, or a loop's own lap). Its "track it leaves on" answer goes. Later stops are unchanged.
3. `wasm/platpic.rs` `station_rows` and `wasm/demand.rs` `demand_islands` drop their own side and track code and call `stop_platform(run, k, ls.running)`. The panel's passing loop case keeps its code: it needs the heading, not a platform.
4. `demand_islands` has one platform per stop. Where a normal line's trains stand again after turning past the station (`Run::end_back`), use that second stand, as today, so those lines' transfers stay put.

**Readers of `start_stand`:** `runs.rs` `settle_auto`, `platgoal.rs` `run_places`, `invariants.rs`, `save/migrate_runs.rs`: untouched. `arrive_stand`: also `wasm/polylines.rs` (stop markers), untouched.
**Readers of `first_stop_point`:** `start_point`; `migrate_runs.rs` line 302 (becomes `start_point(..).is_some()`, the same test); `run_passes_as` and `platform_misses`, which ask only whether the run has any platform to start from. Those two stay: passing the arrival in could lift a refusal, and no player case needs it.
**Readers of the moved three:** `service/build.rs` (boarding and disembarking use), `capacity.rs` `hold_at` (never at a first stop), `wasm/kept.rs` `line_plat_spans`, a test in `spacing.rs`.

**What can change.** Panel: an exact line whose trains run on past the end to turn loses the row across. Transfers: only at a line's end with an island platform, only for riders boarding there. A change across an island drops the 2 minute bother (M107), so a wrong island gives or takes up to 2 minutes (half that in a station building). Affected: those exact lines, and ends where several tracks lead to the way out and the old answer guessed the wrong one. The walk is not changed.
**How the landing sees it:** `agent_cargo.py figures` for typical and big with `--lines`. Expect no change, or a few lines sharing an end with an exact line. Any line over 0.1% must have such an end; otherwise it goes back to the orchestrator.

## B. T-8278
1. `passing.rs` `rail_lines_by_station` (the T-7193 read) asks `Network::back_over` first which lines return over any of these pieces, and walks only those. Same answer, less work. It becomes `pub(super)`.
2. `platgoal.rs` `plat_uses` calls it once, with only the stations that have a choice of platform; with none it reads nothing. `line_plats` and `through_places` already read both ways. `rail_lines_at` stays for `passing_batch` alone (old saves; there it only picks which stations to retry).

**How often.** `HopBounds::plats_of` keeps the answer per station, so a set of searches sharing one `HopBounds` reads once per new group of stations. The counted steps open 2 to 8 of them. On the big save the steps at a station with a choice make about 2 (stop hover), 3 (stop click), 3 (waypoint click) and 4 (waypoint hover) reads; on the typical save, none.
**What it costs.** The read as it is: 6.5 million instructions on the big save. `back_over`: 1.1 million (typical 0.26), plus the walk of the lines it finds. Even at the full 6.5 each: 13 of 2,052 million on the stop hover, 26 of 4,943 on the waypoint hover, 20 of 58,912 on the click, so 0.6% at most. The passing track sort uses the same read once in those steps and gets cheaper.
**Where it could show:** the cheapest hover (85 million) at a station with a choice, 6 sets of searches: about 7 million more (8%) with step 1, up to 39 (46%) without it. No counted step covers that, so step 1 is required. I judge this not noticeable, but not free. Keeping one answer across all sets would need a stored list refreshed after every edit: not worth it.
**First thing built, and the stop rule:** B alone, then `node trainworld/checks/edit-work.mjs <tree> --saves big`. If any step does over 1% more than master in that run, B is dropped, T-8278 stays open with the number, and A is not held up.
**What a player sees:** a new or rerouted line's unpicked stop may take the other platform where a line comes by only on its way back. Lines nobody touches stay.

## The running-side switch: a fault by reading, not in this plan
A picked platform keeps its side and its track. On double track that track then runs the other way, so no train arrives there from that side. `flip_right_hand` moves paths and waypoints to the partner track but not picks (`settle_auto` leaves a picked stop alone, `stand_on` refuses the partner). Player: after switching the side in Settings, an exact line with stops on double track stops running and is listed as broken, until each stop is picked again or the side is switched back. No test switches sides under an exact line.
`start_point` doesn't mend it: the fix is moving picks and lit lists in the loop that moves waypoints. t8405 changes that function, so it goes after it. **Task: "Switching the running side moves picked platforms too".** Context: this paragraph. Goal: an exact line runs after a switch, each stop on the platform its trains now pass. First step: a test in `wasm/flip_tests.rs`.

## Tests
- **A:** extend `runs_tests.rs` `t5467_run_on_end_stands_where_it_arrives` (named by R40): the panel lists the line at C on its end's platform only (now both), and at both once exact is off. `crossover_tests.rs` `picture_line_platforms` becomes `pub(crate)` for it. If master already lists one, stop and report. The test's own line `start_stand(None, ..)` stays.
- **B:** extend `wasm/oneleg_tests.rs` `t7193_passing_stations_on_separate_one_way_legs` (named by R117): on each leg `plat_uses` holds the express at its platform, both drawing directions. Now it is missing on the leg it uses on its return.
- **Calls only, same values:** `capacity/tests.rs` (4 `platform_span`), `service/edge_use_tests.rs` (4 `stop_platform`). No new test function, so no room is needed. No other expected value should change; if one does, stop and report it.
- Read as unchanged: `crossover_tests.rs` picture counts (the second platform comes from `terminal_alt_ends`), `exact_tests.rs` `aims` (that loop is on the way-out list already), `t8157_end_turn_stands_combine_both_platforms`.
- Each: `agent_cargo.py test` in the tree, `test --full` before landing.

## Production files
- `trainworld/sim/src/track/net/paths.rs`
- `trainworld/sim/src/track/service.rs`
- `trainworld/sim/src/track/service/build.rs`
- `trainworld/sim/src/track/capacity.rs`
- `trainworld/sim/src/track/spacing.rs`
- `trainworld/sim/src/track/wasm/kept.rs`
- `trainworld/sim/src/track/wasm/platpic.rs`
- `trainworld/sim/src/track/wasm/demand.rs`
- `trainworld/sim/src/track/save/migrate_runs.rs`
- `trainworld/sim/src/track/runs_tests.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`

In the docs: `Run::platform_span` by name and R40's code list. The changelog through its tool.

**Overlap:** t8399 changes two of these files (paths and demand), so this starts once it is on master.
**State:** nothing stored. **Controls and strings:** none new. **Refusals:** none added or loosened. **Goals:** none further away; Track 6 (picks stay as picked) is what the switch task is about.
**Changelog:** A "the station panel lists a line only at the platforms its trains stop at" (fix).

## After the check (this wins over the steps)
1. `start_stand` keeps its last answer, `Some((self.leave_side(p0)?, None))`, when `start_point` is `None`: `settle_auto` and `migrate_runs` read it (a station with no platform on that track).
2. Build the tree's WASM (`agent_cargo.py wasm`) before `edit-work.mjs`.
3. Changelog items with `--area track --fix`.

## Settled at the review (12-31 04:50), wins over step 2 of part A
A circle (`LoopKind::Circle`) never turns at its first stop: that stop is the same arrival as its last, so `stop_platform` reads the lap's last hop there as for any later stop and doesn't call `start_point`. A balloon still does. Reason: with
`start_point` a circle whose track has no platform at that station would get the platform across the tracks, which master never gave. `stop_platform` answering None when the run before lost its last track is accepted: only the guard's spans see
it, for the moment before the line is worked out again. `picture_rows` for the test is accepted.
