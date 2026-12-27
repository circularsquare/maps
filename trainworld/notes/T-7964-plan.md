# T-7964: drawn bridges stop adding corners

**Agreed while building (orchestrator and track lead, 12-27).** `beside_ends_inside_a_curve` gets a new setup (both curves split by the player's split edit), its asserts unchanged. `a_long_route_bridges_slivers_beside_a_river` now expects the same corners and 2 ramps. Tests only change how a reshape is written (no level per corner). The ramps in pictures 06 and 11 move by up to about 200 m, beside the water they are for: that is the design (track lead). One changelog item, since a drag of a built bridge no longer bends at the ramps. The unused `preview` in world/ops.rs goes; the wiki's water page names the new function.


Track lead, 12-26; rewritten after its check (`T-7964-check.md`, PASS WITH FIXES). After T-7959: a piece stores its ramps, so nothing needs a corner to hold one.

## 1. The model

**`wasm/bridges.rs` `shaped` is where a drawing's levels become ramps.** It takes the stroke (corners with the level each was clicked at) and always gives back a `Drawn`: the same corners, and its ramps as T-7959 stores them (start, end, level after). Its three answers, no bridge, a bridge over water, a ramp over or under track, differ only in the ramps. Everything after it (cutting into pieces, previews, prices, labels, laying) reads `Drawn` and never a corner's level. `Drawn` sits in `heights.rs`. (The preview type of that name in `wasm/draw.rs` keeps its own; pick another word for one of them.)

So `None` for "no bridge", the added corners and the index arithmetic for them (`cut` in `route_op_as`) all go.

## 2. The change (Opus, about 4 h; was 2)

1. **`bridge.rs` works out ramps by arithmetic.** `lay` keeps its rules: each ramp as close to its stretch as it fits, a bridge carries on where there is no room to come down, an end that is a new node may stay up. A ramp only fails where there is no length for it, so it no longer steps along by 25 m (`shifts`).
   - Go: `shifts`, `one_ramp`, `build`, `slice`, `settle`, `ramp_in_place`, `Ramp`'s span, `Req`, `V`, `level_after`'s callers in `build`.
   - **Also go: `bridge_long`, `bridge_long_in`, `raised`, `held`, `LONG_REACH`.** They cut a long route into windows because the search tried every corner for every ramp, and because one river without room moved every ramp on the route. Neither is left: `lay` is one pass over the stretches, and a stretch without room joins the bridge before it. `water_held` stays as the last check.
   - `fine_spans` stays, for strokes over `LONG_ROUTE_VERTS` corners as now: those are cut into many pieces, each checked at its own phase. `bridge`, `bridge_in` and `ramp_over` become one function with the way up and the base level.
   About 320 of the file's 642 lines.
2. **`wasm/route.rs` `route_op_as`** calls `shaped` three times (the stroke, an end raised, the express pair of quad): all three carry `Drawn`. `lift_end` and the express ends read the level at the ramps' ends.
3. **`wasm/stroke.rs`**: `stroke_pieces`, `street_pieces` and `street_over_water` cut `Drawn` with T-7959's `slice`. A joint goes in the middle of a leg as now, and is left out only where that spot itself is on a ramp; today a leg with a ramp anywhere on it is not cut, since the ramp would have moved.
4. **`wasm/draw.rs`**: `route_bridged`, `route_express` and `route_legs` (fields in `wasm.rs`) hold `Drawn`; `push_pieces` lays each piece with its own ramps and decides nothing.
5. **`wasm/flyover.rs`**: `ramp_leg` and `ramp_levels` give ramps, without looking for corners, and `FlyoverPlan` carries them. **`wasm/rebuild.rs` `ramp_in_at`** the same. Both keep their rules: clear of platforms, and 2 m clear of the end's own station. `raise_end` hands `lay`'s ramps on.
6. **Last, the app's level column** (30 min; if the context is long, leave it and say so). `edge_pis`, `set_edge_pis` and `preview_edge` lose it: 9 numbers out, 3 in. Reshaping gets a type of its own without a level; `PiInput` stays for drawing.

## 3. What the player sees

New bridges look as today, except that some on curves start nearer the water. A long route over many rivers (Real network) may come down between two of them where it stayed up before. A bridge drawn over a long straight is fewer pieces. Old bridges don't change. No text, no rule changes.

## 4. Tests and done

- `agent_cargo.py test --full`. Will change, and only so: counts of corners or pieces on a new bridge, and the slices given to `set_edge_pis` and `preview_edge` (4 numbers to 3) with `edge_pis`' indexes, in `bridge_tests`, `connect_tests`, `kept_tests`, `lane_preview_tests`, `move_plan_tests`, `ramp_speed_tests`, `tram_tests`. List each, old and new. **A bridge refused that was built before, or built where it was refused: stop and report.**
- The one test of `bridge_long` (`bridge_tests.rs` 285) runs on the one function, same route. A Japanese main line drawn by Real network past Lake Hamana (Hamamatsu, the case windows were made for) is one of the ten pictures; no refusal.
- The preview's ramps are the laid ones (R36): one assert in a bridge test that exists.
- **Pictures of ten new bridges, before and after** (straight and curved, rail and high speed, a river, a coast, two flyovers, quad over water, one long Real network route), to the track lead before it lands.
- `edit-work.mjs` on both saves: no step over 5% more; `flyover` and `flyover-hover` should be less.
- Typecheck, and one game run: draw over water, move a corner on ramped track, the ramp stays.
- The premade real networks are not built again here; the next build of them picks this up.

Changelog: none, unless the pictures show a difference a player would notice.

## Production files

- `trainworld/sim/src/track/heights.rs`
- `trainworld/sim/src/track/bridge.rs#*`
- `trainworld/sim/src/track/wasm/bridges.rs#bridged#shaped#short_end#raise_end#lift_end`
- `trainworld/sim/src/track/wasm/route.rs#route_op_as`
- `trainworld/sim/src/track/wasm/stroke.rs#stroke_pieces#ramped_leg#mid_cuts#street_pieces#street_over_water#express_verts`
- `trainworld/sim/src/track/wasm/draw.rs#push_pieces`, and the preview that reads `route_bridged`, `route_express` and `route_legs`
- `trainworld/sim/src/track/wasm.rs` (the three `route_` fields, the reshape parser)
- `trainworld/sim/src/track/wasm/crossings.rs` (clears the same fields, line 720)
- `trainworld/sim/src/track/wasm/flyover.rs#ramp_leg#ramp_levels#build_flyover#FlyoverPlan`
- `trainworld/sim/src/track/wasm/rebuild.rs#ramp_in_at`
- `trainworld/sim/src/track/wasm/edits.rs#edge_pis#set_edge_pis#preview_edge`
- `trainworld/sim/src/track/wasm/move_plan.rs#set_edge_pis_plan#preview_edge_plan#add_point_move_plan`
- `trainworld/app/src/map/edgeEdit.ts`, `trainworld/app/src/workers/clockEdits.ts#pisArr`, `trainworld/app/src/workers/clock.worker.ts`, `trainworld/app/src/workers/clockClient.ts#previewEdge`, `trainworld/app/src/workers/protocolEdits.ts#PiInput`
- `trainworld/sim/src/track/wasm/bridge_tests.rs`
- `trainworld/sim/src/track/wasm/connect_tests.rs`
- `trainworld/sim/src/track/wasm/kept_tests.rs`
- `trainworld/sim/src/track/wasm/lane_preview_tests.rs`
- `trainworld/sim/src/track/wasm/move_plan_tests.rs`
- `trainworld/sim/src/track/wasm/ramp_speed_tests.rs`
- `trainworld/sim/src/track/wasm/tram_tests.rs`
- `trainworld/docs/track-and-service.md` (bridges on drawn routes, lines 780 to 802: the 25 m steps and `bridge_long`)

## Fixes from the check against master of 12-27 (T-7964-check.md; they win over the text above)

1. No new `Drawn` type: use `heights::Line` (corners, start level, `LaidRamp`s; `corners()`, `to()`, `flipped`, `net.fit_line`).
2. `flyover.rs` `ramp_levels` is deleted, not rewritten: `ramp_leg` with the padding covers it once `ramp_over` works by arithmetic.
3. `rebuild.rs` `ramp_in_at` is on `LaidRamp` already. Leave it, unless its candidate list becomes shorter for free.
4. A two-corner piece whose both ends would be raised stays refused, as today: keep that condition (`route_op_as`, "which" both true and no corner on the ground). Nothing is built that was refused, apart from curves refused only for lack of corner room.
5. bridge.rs also loses HALF_SPANS, MIN_CUT, SHIFT_STEP, MAX_SHIFT and `stations`; route.rs reads or clears the three `route_` fields in five more places; `preview_out`'s `drawn` parameter in edits.rs goes; `express_verts` needs no change; `cut_at` takes each cut's distance along the fitted line.
6. docs/track-and-service.md: lines 783 to 820, with the refusal "a curve that leaves no vertex room" gone.
7. T-7977 (tree t7977) changes wasm/edits.rs#dry and other lines of clock.worker.ts; whoever lands second keeps both.
