I read the code only and ran nothing, so both causes come from reading, not from a new run. The file and line numbers are in the t8021 tree.

**In short:** the first failure is a mistake in the test. The second has a wrong scene, and it also exposes a real fault from the last round. Players notice nothing today. A smaller part, 11 files instead of 19, keeps the gain.

## 1. t7443, the 148 m check (`turns_tests.rs:2182`): the test is wrong
1. `add_line` sets a schedule, so its train work is done at once. The line first turns 220 m past the joint at x = 1000.
2. `put_via` (line 2174) goes through `run_answered` (`edits.rs:182`). That stores the new path at once but leaves the train work for later (`commit_local`, `history.rs:719`).
3. The checks at 2177-2180 read the new path, so they pass.
4. Line 2181 reads `svc.lines[0].runs[0]`, still the run from before the waypoint. The new index `k - 1` then points at another piece of the old run.
5. The hand-made path on the same track gave exactly 148 m (line 2144), so `reversal` is right for this shape.

- **Fix:** add `a.settle_owed();` after line 2174. The older waypoint tests do this (lines 1862, 1961, 1979, 1990).
- **Also needed:** the same call after line 2202. Without it, the "station drawn" length check can compare the old run with itself.
- **Which change:** none of the code edits. The call has been missing since the test was written in round 2.

## 2. t7359, planned span one (`turns_tests.rs:2240`): scene wrong, and code wrong
**Scene**
1. X2 is a plain branch joining one track of a one-way double (lines 2223-2228).
2. A shunt needs a way out against the track's way. Only `stub_at` records one (`stubturn.rs:313-316`).
3. A plain branch has one link there, so `stub_links` clears it (`stubturn.rs:145`) and `stub_at` never runs.
4. `shunt_ok` (`compile.rs:1680`) then finds no way out, so no shunt can start at X2. Review 2 was wrong to assume one could.
5. The built view walks past the station to X1 and gives span 3. The planned view stops at the station with no start, so it returns `Other`.
6. The waiting checks at 2241-2242 would probably pass, but without testing the new "ordinary moves" condition, because no nearer switch fits.

**Code**
- The search still offers the shunt from X1 to a planned line, as a last choice (`steps.rs:99-105`). The stored route now reads no shunt there at all.
- Its price and timetable would run the whole last piece: 1,650 m instead of 40 m, each way.
- Master reads this case correctly. A player could meet it on a planned line with automatic crossovers off.

**Fix, if the view stays**
- `shunt.rs:401`: always walk with `View::AsBuilt`.
- `shunt.rs:418`, inside the loop: `if view.planned_stations && best.is_some() && self.at_cut(p) { break 'starts; }`. A planned line then crosses the station only when no nearer switch fits.
- **Scene:** make X2 a crossover, `draw_xo(&mut a, 4350.0, -2.0, 4270.0, 2.0)`, and move the station to 4225. That adds a cut, so line 2239 should expect span 4 and line 2240 stays at 1. I haven't checked that the game accepts this layout.

**Which change:** round 3's view in `shunt_starts`, plus the scene from review 2. The slot and loop comparison edits (`slot_price.rs:223`, `route_search.rs:151-178`) caused neither failure, since neither failing check reads them.

## 3. Is it worth its size?
**What a player notices without it: nothing.**
- Where it applies, the timetable is a few seconds too long. The one known case is Warsaw line 5: 4.5 s in 36 minutes, 0.2%.
- The stored price can also settle a near tie differently. No line breaks, and the price check that fails exists only in test builds.

**How often:** 0 changed spans on 1,757 lines in 41 saves, so probably well under 1 line in 500. Warsaw showed up only when its line was routed again.

**What it really buys:** Rust tests that route lines on real saves stop failing for this reason. Whether it also mends Sao Paulo's ten removals is unproven.

**Why it grew:** rounds 2 and 3 are nearly all about one rare case, an unbuilt station drawn between two switches less than a train length apart. Each mend broke a neighbouring case, and the last one made something worse than master.

## 4. The smaller part to land now
**Keep**
- `reversal` picks the first switch with room, and `shunt_spans` returns the remaining length (`shunt.rs`, `build.rs`).
- `shunt_move` is used in `wrong_cost` and `for_each_past_step`. Longer spans need it, or the stored price gets worse.
- The converted tests, the hand-made path, the return through both switches (with `settle_owed`) and the slow-move case.

**Take out**
- The `view` argument everywhere. Eight files leave the diff: `net/detour.rs`, `validate.rs`, `ring.rs`, `runs.rs`, `vias.rs`, `wasm/detour.rs`, `route_search.rs`, `slot_price.rs`.
- The nearer-switch exception at `cycle.rs:1774-1783`.
- The two unbuilt-station tests (2186-2209 and 2211-2243) and the matching sentences in `track-and-service.md`.

**Put in their place, one condition in `reversal`'s loop**
- Once a switch fits, don't go back across a station cut, unless the return leaves the track at that farther switch: `best.is_some() && self.at_cut(p) && self.shunt_back(path[k - span - 1]) == path.get(k + span).copied()`, then `break 'starts`.
- By my reading, unbuilt-station cases then behave as on master or better:
  - A return through both switches keeps the nearest one that fits.
  - A return leaving at X1 is still measured from X1 and still reads as waiting.

**Leave out:** the few seconds' difference on a planned line whose return leaves at X1 with an unbuilt station before X2. Master has it too. A line in the notes is enough, not a task.

**Before landing:** run t7443, t7359, t6124, t5348 and t5951, the Warsaw replay, and the 41-save count again. Run the Sao Paulo removals once, only to decide T-8384. If this part needs another round of design, I'd shelve the task, because no player is waiting for it.

- t7443: FAIL (test only, missing `settle_owed`)
- t7359: FAIL (scene, plus a planned-view fault new in round 3)

VERDICT: FAIL - redo simpler: first switch with room, one station condition inside `reversal`, no view passed through the callers
