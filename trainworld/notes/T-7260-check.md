VERDICT: simplest
The model (widening keep edges that lie within `CUT_MARGIN_M` of a piece end so Step 3 never drops a keep's cut) adds no new state or repair pass and stays in the single unified removal planner ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1066-L1167)).

2. edit time ok
Only interval normalization over the targeted pieces' keeps (typically 1–3 intervals per piece); no world scans or extra sketches.

3. derived state: none

4. visible: as asked
Deleting track past a station removes the unneeded stretch and leaves a 4–7 m stub instead of refusing, matching her request in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L964-L966).

4b. limits: ok
No fixed speed/memory stop rules, no removed limits/penalties, and no added/rewritten track rule rows (R88 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L159) only gains the new test name).

5. gaps: three small fixes needed before/during build:
- **Put widening inside `normalize_intervals`, not a second pass after `normalize_against`.** [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1488-L1509) (`normalize_intervals`) already snaps removed end-stretches `< CUT_MARGIN_M` to `0.0`/`len` and merges gaps `<= CUT_MARGIN_M`, and [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1511-L1535) (`normalize_against`) loops it with `no_cut` expansion. Widening `*b < CUT_MARGIN_M` to `CUT_MARGIN_M.min(len)` and `*a > len - CUT_MARGIN_M` to `(len - CUT_MARGIN_M).max(0.0)` inside `normalize_intervals` (before its end-snaps and merge) avoids duplicating the merge/end-snap logic and ensures a widened edge that lands in `no_cut` is still expanded.
- **Multi-slot close cuts in Step 3 still break the stated invariant.** The plan claims Step 3's drop-and-midpoint path can't take kept track, but [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1125-L1135) merges cut points across all slots and drops any `c` with `c - prev < CUT_MARGIN_M`. If two slots on one piece have keep edges 4–7 m apart (e.g., staggered single-track platforms), dropping the later cut lets the midpoint check ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1151)) delete up to 7 m of the second slot's kept track (up to 3 m into its platform, hitting R42). Guard against dropping a cut that would remove a slot's kept track (or snap close cross-slot keep edges outward before Step 3).
- **Delete hover skips `removal_spans` on her exact overhanging-platform case.** The plan says hover and edit agree because both use `plan_removal`, but [toolDelete.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolDelete.ts#L445) only queries `removalSpans` when `ask.slots || ask.parts.length || nearStation(cw, ask.edges)`. `nearStation` ([remove.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/remove.ts#L36-L43)) only checks whether `e.a`/`e.b` is a station node or `anchorsOn(w).has(e.id)`. For an anchor on piece 2305 overhanging plain joint 2433 onto piece 2304, `nearStation(cw, [2304])` is `false`, so the hover still draws the whole 0.16 km piece (and [remove.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/remove.ts#L198-L199) skips `plannedGoneM`). Also check `nearStation` for anchors on adjacent pieces (and add `npm run check --prefix trainworld/app` to the done command if `remove.ts` changes).
- Readers/callers verified: `plan_removal` is only called via [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L100) (`removal_spans`) and [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L808-L811) (`plan_with_pre` -> `apply_removal`, plus `oneway.rs` `station_track_removal_spans`); no symbols moved/deleted, no new option/mode, no post-edit pricing step added. Name the test file ([pick_removal_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/pick_removal_tests.rs)) for the new R88 tests.

6. goals: none further away
No goal tag is on T-7260's head line in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L964); the change removes an erroneous delete refusal and moves no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) further away.

CHECK: PASS WITH FIXES
