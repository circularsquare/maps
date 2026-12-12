VERDICT: simplest
One `made(d)` helper beside `line_runs_once(d)` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L43-L45)) feeding `line_visits`, `line_platforms`, `platform_reach`, and `tiers_in` is the simplest model that preserves the documented rule that `one_way` carries over open/close while fixing both reopened one-way loops and two-way exact rings.

edit time ok
`made(d)` is an O(1) borrow plus `line_runs_once(d)`; replacing raw `d.one_way` checks in the listed readers ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L251), [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L894-L1048), [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L733-L1061)) adds no scans, skips no caches, and touches no edit/preview hot loops.

derived state: none
No new derived state is added; `line_ones`, `stops`, and `line_back` remain owned by their existing writers (`write_line_views`, `sync_stops`, `keep_backs`).

visible: as asked
Reopened one-way loops get rows, numbers, and two-way click/timetable behaviour, and two-way exact rings list both laps so lap 1's platforms get numbers (her 12-11 rule), provided the `exactRows.ts` gap below is fixed so rings don't show duplicate closing rows.

limits: ok
No fixed speed/memory numbers and no removed penalties, rules, or test limits; the Path E real-save check stops and reports if any two-way closed loop has an empty stored run 1.

gaps: `app/src/game/exactRows.ts` is missing from Changes and Production files, and will fail the plan's own two-way ring test.
- On a double-track two-way ring (e.g. `t6013_circle_on_ring`, [exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L2785)), lap 0 closes on side 0 (`[A0, B0, C0, A0]`) and lap 1 closes on side 1 (`[A1, C1, B1, A1]`). In [exactRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/exactRows.ts#L36-L51), `sameStop(A0, A1)` is `false` across the run boundary, `loopClosed` checks `out[out.length - 1].run === 0` (false when run 1 is present), and `sameStop(out[last], out[0])` is `false` (side 1 vs side 0). `exactRows` therefore returns 8 rows (`A0 B0 C0 A0 A1 C1 B1 A1`) with duplicate closing rows for both laps instead of the 6-row `A B C A C B` the plan's `exactRows.test.ts` case expects. Fix: include [exactRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/exactRows.ts#L36-L51) in Changes and Production files to drop each closed run's closing duplicate independently (while keeping `runStops[run]` intact so `afterTo` on the last kept row still points to the closing stop).
- Minor: in [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L894), dropping `!d.one_way` completely would still mark `one = true` if a one-way loop had a stray non-empty `runs[1]` (Path F); gate on `!exact_closed(&runs_off[0])` (or `!line_runs_once(&d)`) instead.
- Verified all other readers (`git grep "\.one_way"`, `line_one_way`, `ones_of`, `simple_asymmetric`, `ones_from_old_pins`, `asymmetric`, `resplit`), done command, fixtures, and edit pricing: no other missed readers (note `world/ops.rs:641` is safe with `line_runs_once(d)` because `daily_saveable` at [save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L547-L552) is rail-only, and `daily.normalize(false)` at [daily.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L28-L45) only skips clearing run 1).

CHECK: PASS WITH FIXES
