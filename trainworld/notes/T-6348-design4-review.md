**Review of T-6348 + T-6393 design 4.** Read-only, nothing run. Tree t6348 was not opened, so `TurnState`, `append_layers` and `turn_stop_indices` are taken on the design's word (master has none of them). Paths are under `trainworld/sim/src/track/`.

1. VERDICT: simplest. One pure walk over things stored once (run stops, waypoints, path). Stored entries would need repair after every path remap, and paths the router never made need the walk anyway. On the edge: `build_run`'s merge (finding 3).
2. edit time ok. One linear pass per run in `cycle_cost`, `lap_price` and `build_run`, beside today's `end_turns_on` pass. The router keeps its per-state `stops()` (net/cycle.rs:858) and its check is test only. Load cost only if finding 6 is taken.
3. derived state: none new. `Visits` is never stored. One stored field changes role (finding 7).
4. bug: confirmed by reading, not run.
   - **Chain:** service/build.rs:134-135 calls `match_run` with `must` empty (net/validate.rs:544-546, compile.rs:1091-1093). The greedy match (net.rs:1599-1613) puts D on the first pass and `sides_ok` rejects it (perdir.rs:324). The retry (perdir.rs:341-349) runs the same match on the same list, so D ends unstopped at the nearest node (:364).
   - **Effect:** build.rs:138-143 marks D away and passed, it gets no dwell (:306, :321), and wasm/demand.rs:186 skips it. Nothing reports it: `check_run` discards `stopped` (validate.rs:384) and `has_unserved` checks only run membership (runs.rs:1036).
   - **Unverified:** that `can_one_stop(D)` holds for the test's station (perdir.rs:215-220).
   - **The fix:** `serve_walk` fixes it. R49 is untouched (no RunStop moves). R24 holds only with finding 1.
5. gaps: two readers missed and several misfiled as "stays" (findings 2, 4, 5).
6. Split right (L0-L2 one landing; the editor is no worse between landings than today). The estimate is low: 2 h 45 min is the no-stop case. L0 alone waits on two full runs plus the save probe, L2 carries an unsized class c and plan step 6, and the stop rule has fired four times. Budget 3 h 15 to 3 h 45. No PLAN CHANGE findings: every fix below enforces track-rules.md as written (lines 16-22, R24, R49).

Findings, most serious first:

1. **Blueprint platforms.** `stand_at` counts every platform (runs.rs:71). The timetable passes platforms still in the blueprint on a running line (`run_passes_as(.., on.running)`, build.rs:140, net/stations.rs:843). If `pass` comes from `Visits.served` alone, running trains stop at unbuilt platforms. If `run_passes_as` stays, the design must say the turn walk ignores it on both sides (as build.rs:151 and :200 do), or the two-sided assertion fires on blueprint tests. The design names neither.
2. **`into_cands` missed.** net/propose.rs:200-214 keeps its own copy of the stand test (side :203, place :210) and destructures `Layer::Stop`. It is not in the file list. It is also where the router leaves a layer without `stops()` holding (cycle.rs:913-915), and L1's router assertion skips searches with candidates. A proposed crossover could turn into a one-way stop from the wrong side unchecked. Have it read the same `Stand`, and assert on the applied path in `price_slots`.
3. **The merge re-derives what was just dropped.** The padded stop list is built by `run_stops_opt_of` (runs.rs:827-841, through `run_nodes` at build.rs:341 and runs.rs:1103), which knows each entry's RunStop. The merge works it out again by node/serves equality under a different rule; a padded station that a later stand-in serves would take that stand-in's visit. Pass the association through (as `platform_set` does, runs.rs:165-170): no merge, no subsequence assert. Also say where run 1's stands come from on a loop with no stored run 1 (cycle.rs:115-116, :636).
4. **"Stays" readers that ask the same question on a real line.** These take the line's own run, path and rules, not bare station lists:
   - vias.rs:123 (callers wasm/crossovers.rs:2154, wasm/vias.rs:283: does a routed cycle pass a waypoint in its hop)
   - vias.rs:300 and :340 (`vias_now` rewrites a waypoint's stored hop)
   - perdir.rs:625
   - net/paths.rs:155 and :165 (`stop_platforms_built`, same shape as `check_one_track`, decides whether a line may run)
   - wasm/detour.rs:27, wasm/route_search.rs:174

   On the bug shape a waypoint between D's two passes is filed in the wrong hop. Move vias.rs and paths.rs into L3, and reword the invariant or file the rest as a task with a player goal.
5. **Readers not in the table.** Direct `match_stops` callers: net/edit.rs:326, wasm/lines.rs:1309, wasm/route_search.rs:237. Also `path_serves` (perdir.rs:242; used at runs.rs:538, :624, perdir.rs:604), a third "does this run stop at s" with its own side rule.
6. **An unserved set stop stays silent.** After the fix, a pinned or one-way stop with no matching entry on a stored path is still dropped from the timetable, listed, and not broken. That is the live bug's symptom in other shapes (platform removed, place mismatch). Rules lines 20-22 say the line shows broken. L3's `check_run` could refuse it, at the cost of one more search per such line on every load until T-6324. On the edge: L0's probe count should decide, and the design should say which.
7. **The reversal rule loses its home.** `match_run` also refuses a run whose reversal is neither free nor at a stop (build.rs:134-135, validate.rs:383-386). `serve_walk` has no such notion, so L2 and L3 must say where it goes. Stored paths the old table matched at the later pass where the train reverses (tests.rs:1903's shape) move to the first pass; the probe should count them separately.
8. **One-way side changes role.** `Stand.side` reads the stored `one` flag. Today's sim rule reads `ones_of` (runs.rs:780-791), which never reads `one` and requires `can_one_stop`. Both stay alive. An Auto one-way stop's side is still overwritten by `settle_auto` (runs.rs:750-753) and reset by `keep_role` (runs.rs:454-455), so the first route after a reset picks the direction by whichever pass comes first. State that.
9. **Last stop.** `settle_auto` pins the last stop to the path's last entry (runs.rs:742-744) and `check_run` requires it (validate.rs:380). "First entry after stop i-1" does not. Put it in `serve_walk`, since that loop is deleted.
10. **A sixth shape moves on load.** A clicked platform on a stop in both runs, first passed the other way: today the train stops at the first pass on the platform the player didn't click (no `legs`, so the side check is skipped, perdir.rs:324). The design's five shapes and its changelog line cover one-way stops only.

VERDICT: PASS (with fixes: fold findings 1-5 and 7-9 into the design before the build; 6 and 10 change what the ask tells Anita)

END OF REVIEW
