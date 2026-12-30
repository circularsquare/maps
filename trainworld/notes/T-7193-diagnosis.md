# T-7193: the three failing tests

All three scenes are wrong and the code is right. There are two causes: lines still in blueprint (1 and 2) and repeated station names (3). This comes from reading the code and the one existing test log; I ran nothing. Paths are under `.tw-trees/t7193/trainworld/sim/src/track/`.

**Shared background**
- A new line that needs turnbacks gets its crossovers laid with it, in blueprint.
- It counts as built only once those are constructed (`Network::line_constructed`, paths.rs:272-294).
- The new rule deliberately ranks and moves built lines only (passing.rs:192, :246-250), so a blueprint line can't move a running one.

## 1. Drawing order: `rh=true line 0: [3, 0]` (passloop_tests.rs:82)
1. The scene is constructed at :66-73, before any line exists. Its plain double track has no turnbacks.
2. The express is drawn (:84). Its crossovers are blueprint, so it is not built.
3. With no platform set, the router puts it on the running side, which here is the passing track: `[3, 0]`. So `outside(express)` at :86 passes without the sort doing anything.
4. The local is drawn (:87), and the router gives it the emptier inner tracks.
5. `reroute.rs:278-293` does pass the local on as newly built, but passing.rs:192 drops it as unbuilt. `outer_plat_ops` returns nothing.
6. The express stays at `[3, 0]`, and `inside(express)` at :88 fails.

**Fix (test only):**
- Construct after the first line of each scene: after :84 (before `before` is read at :85), :103, :125 and :137.
- The second line should reuse those crossovers, be built as drawn, and be sorted in that same edit.
- Don't construct after the local at :87: Construct clears undo, and :92 tests undo.
- Add `assert!(a.w.net.line_constructed(local))` after :87, so the scene can't go wrong silently again.

## 2. Separate one-way legs: `reverse=false at 8, left 1, right 0` (wasm/oneleg_tests.rs:229)
This has the same cause as 1.
1. `pair_wide` (:42-67) does have built turnbacks, but past the end stations.
2. The router prefers a new crossover before the platform when it saves over 20 s (`XO_TIE_S`, params.rs:1151). It lays one in blueprint.
3. Both lines are therefore unbuilt and nothing is sorted. The express keeps the running side, platform 1.

Step 2 is my least certain claim: I inferred it from how `her_cases_tests.rs:186-188` and `:310-311` behave.

**Fix (test only):** construct after the express at :221. The neighbouring t7186 test already constructs after drawing (:308-310).

## 3. Grouped review cases: unwrap on None (passloop_tests.rs:174)
This is a separate cause.
1. `passing_scene` names every station "S" (:162).
2. `Build::station` looks the node up by name and returns the first match (wasm/tests/scenes.rs:61-66, :112-115). Every entry of `s` is the same node.
3. The line `[s0, s2, s4]` collapses to one stop (`distinct_stops`, wasm/lines.rs:95).
4. A one-station line is accepted without a route (wasm/platforms.rs:1285-1290), so its stop exists with `place: None`.
5. `passing_slots` unwraps that in the first subcase (:183).

**Fix (test only):**
- Give the stations distinct names at :162, from a fixed list.
- The cases would then hit cause 1, so also construct after :181, :242, :260 (before `misplaced`), :273, the loop at :292, and :304.
- The one at :292 matters most. Without it, "nothing moves" at :294 passes only because unbuilt lines are skipped.

The other five subcases have never run. I found no wrong expectation in them, but expect the next run to be their first real test.

**Helper for all three:** `construct_all` returns nonzero when nothing is left to build, so use `if !a.w.net.line_constructed(l) { assert_eq!(a.construct_all(), 0) }`.

## Did the five fixes break them?
No. None of the three has ever passed.
- Test 1 was in the first version but never finished a run (it waited for cores, then was stopped while compiling). The built-only rule was already there, so it would have failed at the same line.
- Tests 2 and 3 were written for the review.

## Is the approach still sound?
Yes. These failures say nothing against it. One function owns the rule, and the result is stored in the stop's platform.
- **More assignment logic:** needed. The router can't do it alone, because the first line drawn can't know what comes later.
- **Two rounds:** justified. The slower line has to know whether the faster one really left the passing track. If a picked platform holds the faster one there, moving the slower one would put both on one track.
- **Save level:** keep. It is one number on an existing load step, and without it old saves stay wrong until edited.
- **Simpler rule with the same result for players:** I found none.
- **On the edge:** `passing_stations_touched` (passing.rs:144-207), about 60 lines comparing the edit op by op.
  - The edit already records much of this in `Touch::route_lines` and the `built_*` lists (net.rs:1212-1222).
  - `same_route` (net.rs:721) compares stops, path and train type, and an existing test shows that splitting a piece doesn't mark a line (world_tests.rs:226-249).
  - Reading those lists could replace most of the function. I haven't checked every case, so treat it as a follow-up and don't hold this task for it.

## One behaviour to know before landing
If a new line needs its own crossovers, the earlier line moves when the new one is **constructed**, not when it is drawn. The drawing preview won't show the move, and Ctrl+Z can't undo it because Construct clears undo. The plan's "in the same edit, and Ctrl+Z puts it back" holds only for a line that runs as soon as it is drawn. Correct that wording; the code can stay.

Tests: FAIL (scenes wrong in all three, two causes)
Production code for these failures: PASS
Approach: PASS (trigger function on the edge)

VERDICT: FAIL - fix the three test scenes with no production change, then rerun all three
