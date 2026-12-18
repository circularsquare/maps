## T-6970: Snap beside lays the drawn route, never 'no clean line'

VERDICT: simplest
- Deleting `Issue::BesideNoRoom` ([net.rs:896](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L896)) and turning `beside_ends`'s existing fold crossing check ([beside.rs:76](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L76)) into `GeomIssue::RadiusTooSmall` reuses the existing T4 refusal path with no new geometry or repair step.

edit time ok
- Removes one `beside_run(eb, eb)` walk and one crossing test from the fallback in [route.rs:234-241](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L234-L241); adds at most one `route_crosses` call on `near` when no coming-in turn-in candidate qualified ([beside.rs:84-103](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L84-L103)).

derived state: none
- Purely stateless change in `beside_ends` and `route_op_plain`.

visible: as asked
- Matches Anita's 12-18 words and follow-up ([TASKS.md:952](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L952)): no `BesideNoRoom` refusal, folds inside a curve tighter than the spacing show the existing `Geom:RadiusTooSmall` message, and everything else lays the plain route as drawn.

limits: ok
- Stop rule checks geometry (whether the fold shape folds in two tries), no fixed speed/memory numbers; `BesideNoRoom` is removed as requested and T-1916's Canal St fold case stays held up by `RadiusTooSmall`.

gaps: two minor details in `beside_ends`
- All readers of `Issue::BesideNoRoom` ([net.rs:896](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L896), [route.rs:240](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L240), [issues.ts:33](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L33)), `issues.besideNoRoom` (i18n JSONs), `beside_ends` ([route.rs:218](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L218)), and docs ([track-and-service.md:608-611](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L608-L611)) match `git grep`. Done command (`agent_cargo.py test`, `npm run check --prefix trainworld/app`, `gates.mjs --change fix`), fixture (`beside_ends_inside_a_curve` in [beside_tests.rs:60-78](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside_tests.rs#L60-L78), where at 4 m spacing `R = 26 m -> 20 m` is not widened by T-1678's 0.5 m tolerance on a 90° turn), and pricing/preview parity are all sound; no new off-by-default setting.
- **Fix 1:** [T-6970-plan.md:47-48](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6970-plan.md#L47-L48) says `"folds" (with the corner index)`, but `route_crosses` ([beside.rs:385](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L385)) returns `bool`, not an index. Make `Folds` a unit variant and pass `0` to `GeomIssue::RadiusTooSmall(0)` (`issue_kind` at [wasm.rs:598](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L598) ignores the index).
- **Fix 2:** In the coming-in fallback test of `line(near)` alone ([T-6970-plan.md:51-52](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6970-plan.md#L51-L52)), use `route_crosses(&c.0, &f.pieces, scaled, 0.0)` instead of the `crosses` closure ([beside.rs:73](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L73)): when the start is a node on the track (`da <= gap / 2.0`), `crosses` skips the first `gap` m, which is wrong for `c.0` starting on the offset line at `line_at(near)`.

goal T4 still untrue: other non-T4 track-draw refusals (e.g. `NoRoomForCrossover`, `WaterTooLong`, platform/tram-span cases) remain; held by T-6492, T-6497, and unfiled refusal cleanup tasks.
goals: none further away
- Removing `BesideNoRoom` moves T4 closer; `RadiusTooSmall` is on T4's list ([GOALS.md:13](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L13)) and explicitly allowed by Anita's follow-up.

---

## T-6971: Express pair follows the Track spacing setting

VERDICT: simplest
- Deleting `QUAD_SPACING` ([stroke.rs:303](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke.rs#L303)) and passing the ground-metre offset directly into `express_verts` and `express_end` ([stroke.rs:328](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke.rs#L328), [stroke.rs:510](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke.rs#L510)) via one `pair_gap` helper shared by `beside_gap` ([beside.rs:192](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L192)), `route_op_as` ([route.rs:1418-1426](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1418-L1426)), and test-only `double_side` ([crossings.rs:774-802](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L774-L802)) removes the constant and the `scale` division in [beside.rs:52](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L52).

edit time ok
- One addition (`pair_gap`) per quad route; no scans or skipped caches.

derived state: none
- Offset is computed from `self.route_pitch` and `outer_m` ([route.rs:1212](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1212)) on demand.

visible: as asked
- Express pair carried on from two side-by-side doubles follows `route_pitch` (10 m centre-to-centre at 5 m spacing, unchanged 8 m at default 4 m), matching her 12-18 "it should follow the setting!" ([TASKS.md:955](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L955)).

limits: ok
- Stop rule checks twin discovery (two pairs vs one 4-track piece), no fixed speed/memory numbers; no penalty or test limit removed.

gaps: none
- Verified every reader via `git grep`: `QUAD_SPACING` ([stroke.rs:303,338,339,515](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke.rs#L303), [beside.rs:52](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L52), [wasm.rs:536](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L536), [across_tests.rs:20](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/across_tests.rs#L20), [stand_in_tests.rs:17](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stand_in_tests.rs#L17)), `express_verts` ([beside.rs:69](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L69), [route.rs:1426](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1426), [crossings.rs:802](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L802)), `express_end` ([route.rs:1418](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1418), [crossings.rs:774](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L774)), `beside_gap`, and [track-and-service.md:436-437](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L436-L437) all match the plan's table. `TRACK_PITCH_M` is in scope in `wasm` tests ([wasm.rs:402](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L402)). Done command, fixture (`an_old_quad_carries_on_as_two_pairs` in [quad_piece_tests.rs:39-60](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/quad_piece_tests.rs#L39-L60)), and preview/charge parity are clean; no off-by-default setting; lands cleanly after T-6970.

goals: none further away
- No head goal tag on T-6971; only newly laid pieces move (T1/T2 hold), and any tighter inside curve at wider spacing hits `RadiusTooSmall` (on T4's list).

CHECK: PASS WITH FIXES
