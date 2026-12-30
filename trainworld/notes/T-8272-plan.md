# T-8272 plan: flat track crosses small water

**Call made mid-build, 12-29 16:35 (orchestrator, to t8272):** Neon passes it; Opus found four points, all to be mended: trainworld/notes/T-8272-review.md in the main checkout (read it whole, its scenes are the tests). (1) A leg drawn on from an end that is already up keeps its water at that end however short: a span touching an end that is new OR already up stays, in bridge::water and in water_on, drawing from either side. (2) Water at a junction is counted only along paths a train can take: walk with ports_at and port_s, go on only to pieces on the other side of the node, and measure a planned junction's host track from the junction outward, so the draw, the preview and Construct answer alike. One walk for both limits (100 m and 30 km), as now. (3) Tests first, failing on today's code: a row for the raised end with under 100 m left (140 m leg, 60 m leg, 3 km leg, and from the far bank), a branch and a crossover on wet track followed by Construct, and the 178 m branch refused already at the draw. (4) track-and-service.md:2637 still says level 0 can't be over water. If (2) needs more than this walk, stop and say why. Then the full Rust run, WASM, typecheck, gates and the Berlin looks of the plan. The computer is full: claim with --min 2, close the game page when you aren't using it. Fate line as before.

**Call made mid-build, 12-29 17:58 (orchestrator, to t8272):** The computer is full and will stay so for hours. If all your code is written and you are only waiting for cores: leave the queue and report now, with 'Left:' naming each check that hasn't run and its exact command. The landing agent runs the full Rust run, WASM and edit-work once for the round, our look agent does the game looks. If a small check has already begun, let it finish first.

**Call made mid-build, 12-29 18:08 (orchestrator, to t8272):** Second review by Opus: trainworld/notes/T-8272-review-2.md in the main checkout, read it whole. Four fixes, all named there by function. (1) raise_end in wasm/bridges.rs passes [false, true]: the first failing test was right, its expected value stays. (2) t8186's rows (T-8192): the banks move by 25 m, two whole water cells, instead of 20; I approve the values in the review's table, and no others: if a row comes out differently, stop and say so. (3) bridge::water: any end off the ground counts as off it (!is_ground()), with one test row for the -1 end. (4) water_beyond in net/validate.rs: remember the greatest distance at which each part was entered and skip it when reached at no greater one; read each piece's spans once per check. A test that a planned viaduct with about 15 crossovers doesn't walk 2^15 ways (count the steps, not the time). Accepted as they are: the two rare mismatches under point 2 of part B. Run the five T-8272 tests, the two failing ones and agent_cargo.py check; the full Rust run, WASM and the Berlin look are the landing's and our look agent's. Report with Fate.

**Call made mid-build, 12-29 19:36 (orchestrator, to t8272):** Diagnosis: trainworld/notes/T-8272-diagnosis.md in the main checkout. The test is right, the code is wrong, and the plan has the gap: check_edge's 25 m of slack is for pieces cut from a crossing already accepted, but the flat fallback after a failed bridge now passes it, so 100 to 125 m of water is laid flat. A drawing whose bridge was refused is refused, whatever check_edge says: preview_drawn and drawn_op both return bridge_short when bridge_refused is set. One place for that rule if you can, used by both, so preview and Construct never differ; new ids released, nothing committed. A test row at about 110 m of measured water for each. Expected values stay. Then T-8186's tests, all T-8272 tests, gates, and report; the full Rust run is the landing's.

Checked 12-29 (`T-8272-check.md`): pass with fixes, all three worked in; checked again after (`T-8272-check2.md`): pass with fixes, both worked in.

One landing. Builder: Astra. Estimate 60 to 80 minutes. From reading master (12-29); nothing was run.

Anita, 12-29: "how hard would it be to make flat track abl eto go over small puddles of water? i feel like ideally bridging over *thin* bodies of water like small rivers would ideally still cost a bridge, but osmetimes theres just like tiny lakes that people do feel liek they should be able to go over without ramping. if those are hard to differentiate between we could maybe just allow both."
Her yes to the design, the 100 m, off-street tram track and the rule, 12-29: "ok soudns good. lets do it. yes its ok for water this small. track ruel fine". (Her 11-29 no for off-street tram track over water was about all water; this replaces it up to 100 m.)

## Simplest model and invariant

**A stretch of unbroken water up to 100 m long, measured along the track, is no obstacle to ground track. It is still water for the price.**

- One number, `SMALL_WATER_M` = 100, in `params.rs`. Two owners read it: `bridge::water` (what a drawing has to clear) and the piece check in `net/validate.rs` (what is refused).
- Lakes and thin rivers alike: the water map holds only wet or dry, and a river near the map's least width is broken into short pieces that look like lakes. Telling them apart needs a new layer in every pack. Not done.
- Price unchanged: ground 0.5 plus water 2.5, so 100 m of double costs US$22.5M, against 26M at +1 before its ramps. So a thin river still costs about a bridge, as she wanted.
- **Why nothing simpler:** dropping small water from the mask would also drop its price and let stations stand in it.
- **Rule rows: 1 added, 0 removed (111 to 112 in the page after the T-8179 stack, which adds R118 and R119; the goal's own count, where "except" counts too, goes from 122 to 123).** No row says anything about water today. R120, rule: "Track at ground level, other than street tram track, is refused over more than 100 m of unbroken water." (Hers, 12-29. Passes the row check.)

## Changes

1. **`params.rs`:** `SMALL_WATER_M`, with its unit and why.
2. **`bridge.rs#water`:** the spans a drawing has to clear. It leaves out every span up to `SMALL_WATER_M`. All its callers want this meaning (table below), so none filters for itself. Callers that need all water (price, `ground_metres`) use `cost::water_spans` directly and don't change.
   - **A new end in water is lifted as today, however little water the drawing shows:** the water may go on past it. So `water` is told which ends are new (`lift` in `bridged` and `ramped`, `free` in `short_end`), and keeps a span touching one. `street_over_water` passes both ends as new (a corner wholly over water stays street track). The others pass none. At an end on track already there, a small span is left out: that track may lie flat in the same small water, and lifting would refuse a legal drawing.
   - **Land up to one sample wide (`WATER_STEP`, that width included, with a hair of tolerance) between two spans counts as water when measuring,** since a cut piece can sample past it and read one long stretch.
   - **The fine reading goes** (`fine`, `fine_spans`, T-1187). It was there so that a drawing never missed a strip of water its pieces then found. A strip is no longer refused, and water over 100 m is never missed at 12.5 m. `LONG_ROUTE_VERTS` goes too if nothing else reads it.
3. **`net/validate.rs`, the piece check:** a low span (`geom::low_wet`) is refused only when its unbroken water is longer than the limit, counted on through joints that stand in the water. The walk exists: `bridged_water_through` and `bridged_water_beyond` do it for the 30 km limit over the part that is not bored tunnel. They take which spans to follow as an argument: those (the 30 km limit), or `edge_water` whole (this one). No second walk. The whole water counts, not its low part: a ramp may not come down in the middle of a wide lake.
   - **Reading error:** each reading of a span can be half a sample off at each bank, so the drawing and its cut pieces can differ by up to two samples. The check refuses above `SMALL_WATER_M + 2 * WATER_STEP` (125 m); the drawing goes by 100. Say so in one comment. Otherwise a drawing laid flat could be refused by its own check.
4. **Stations stay off water** (`net/stations.rs#check_station`, `#check_anchor`). Today no platform can stand over water at ground level, because its track can't. That has to be said now, right beside the two places that say a platform stands on a slope (`PlatformNotLevel`): a stretch the platform covers that lies low over water of any length gives `StationGroundOverWater`, once per station also when its middle is in the water. Street tram pieces are left out, as today. No new walk: both places already hold the stretches. `check_ground_water` (the station's middle) stays.
5. **`world/ops.rs#preview_fit`:** its third answer (does it lie low over water) is read by no caller. It goes, and with it that use of `low_wet`.
6. **Texts, docs and wiki** (below).

Nothing changes for street tram track, for other levels, for wide water, or for bridges already built. Lowering a built bridge over small water to the ground becomes possible, through the same check.

## Every reader (grep, master)

| What | Where | After |
|---|---|---|
| `bridge::water` (its last argument becomes the new ends) | `wasm/bridges.rs:17` `bridged`, `:32` `short_end`, `:94` `raise_end`, `:192` `ramped`, `:319` `water_on`; `wasm/flyover.rs:154`; `wasm/stroke.rs:259` `street_over_water`; `wasm/bridge_tests.rs:286` | small water left out |
| `geom::low_wet` | `net/validate.rs:296`; `heights.rs:241` (spans from `water_on`); `wasm/bridges.rs:227` (spans from `bridge::water`); `world/ops.rs:1083` (goes) | as today, on the spans they are given |
| `bridged_water_through` | `net/validate.rs:300` | same answer for the 30 km limit |
| `Issue::GroundOverWater` | `net.rs:970,1175`, `net/move_plan.rs:351`, `wasm/stroke.rs:609`, `world/reroute.rs:818`, `wasm/edits.rs:1427` | unchanged |
| `cost::water_spans`, `edge_water` for prices | `net/derive.rs:51`, `net/edit.rs:905`, `world/ops.rs:1080,1114`, `net/costs.rs:154`, `compile.rs:583`, `addtrack.rs:534`, `net/spread.rs:1878`, `wasm/rebuild.rs:1128` | unchanged: all water is priced |

## What the player will see

Draw flat track across a small lake or a thin river, up to about 100 m of water, and it stays flat. There is no bridge and there are no ramps, and the price shows the extra for water. Over wider water the game raises a bridge as today. A station still can't stand on water at ground level. A bridge already built stays. Where water is right at the end of what you draw, the game still lifts that end, as it does today.

## Texts, for review

| Where | Old | New |
|---|---|---|
| Track refused at ground level over water (`issues.groundOverWater`) | "Track at ground level cannot cross water." | "Track at ground level cannot cross more than {distance} of water." |

`{distance}` is `SMALL_WATER_M` in the game's own distance format. Changelog, one raw item: flat track can cross water up to 100 m wide.

## Not asked for

None.

## Edit time and derived state

No new scan. `bridge::water` drops spans it has already read. The walk through joints runs only for a piece with a low span and stops once past the limit. No derived state, no saved field, no step on load.

## Tests

All in `wasm/bridge_tests.rs`, one table test, `t8272_small_water_is_crossed_flat`, on its own `merc`, `water` and `ends` helpers. Each row is drawn with `add_route` and compared with `preview_route`. If the builder can't reproduce a row in 2 runs, it stops and reports the shape it needs.
- 60 m of water: flat, no ramps, no issues, and the price of water is in it. 200 m: raised, as today.
- the same 60 m with off-street tram track.
- 60 m touching the free end of the drawing: lifted, as today. Drawn on from a joint that stands in the middle of the 60 m, on track laid flat: flat, accepted.
- two waters of 60 m with 6 m of land between: raised, one bridge, and never refused, at five phases.
- 60 m beside 200 m: raised over the wide one only, or over both where the ramps don't fit between them.
- 200 m of water with a joint in the middle, each half under 100 m, laid at ground level by hand: refused. This is the walk through joints.
- a station whose platform reaches over the 60 m: refused with `StationGroundOverWater`; clear of the water: accepted.
- a built bridge over the 60 m lowered to the ground: accepted.

**Existing tests.** No meaning of an expected result may change. These lay water of 100 m or less and mean "water that needs a bridge". Approved, setup only:
- `bridge_tests.rs`: `each_crossing_gets_its_own_bridge_and_close_ones_share`, every 100 m band in both parts becomes 120 m by moving the far bank. `a_new_end_near_water_stays_up`, last part: water 300 to 420, the end at 720. `a_design_speed_curve_bridges_a_river`, `bridges_on_curves_hold_the_shape_wherever_the_water_is` and `a_high_speed_bridge_keeps_its_design_speed`: widths under 200 become 200 on the ground (in `merc()` a plane metre is about 0.76 ground metres, so scale by `k`). `an_end_on_track_over_water`: the 80 m gap becomes 160 m (built track from 1160), its water 1020 to 1140. `a_street_corner_over_water_stays_street_track`: water 460 to 510, so it covers the whole corner.
- `edit_table_tests.rs`: the `GroundOverWater` row's wet cell (`set_water(100.0, -50.0, -50.0, ...)`) becomes 200 m wide, from -100. 425 to 450 becomes 425 to 575. Each 100 m river becomes 120 m by moving its far bank; what lies past it (other track, a second river) and the expected places past it move by the same 20 m, 40 past a second river. Nothing else in a row changes.
- `flyover_tests.rs`: 1450..1550 becomes 1450..1570.
- `a_long_route_bridges_slivers_beside_a_river` goes: it holds the fine reading. In its place one row: the same drawing is accepted, bridged over the river, at its five phases.
Anything else that changes: stop and report old and new.

Done: `agent_cargo.py test --full` (bridges, heights and refusals), the typecheck for the text, `checks/track-rules.mjs` for the new row, and one game run in Berlin: flat track across a small lake at a place under 100 m wide, before and after, one picture each, and the same across the Havel, which still gets its bridge. No timed run.

## Production files

- `trainworld/sim/src/track/params.rs#SMALL_WATER_M` (new)
- `trainworld/sim/src/track/bridge.rs#water#fine_spans`
- `trainworld/sim/src/track/wasm/bridges.rs#bridged#short_end#raise_end#ramped#water_on`
- `trainworld/sim/src/track/wasm/flyover.rs#*` (its one call of `bridge::water`)
- `trainworld/sim/src/track/wasm/stroke.rs#street_over_water`
- `trainworld/sim/src/track/net/stations.rs#check_station#check_anchor`
- `trainworld/sim/src/track/net/validate.rs#check_edge#bridged_water#bridged_water_through#bridged_water_beyond`
- `trainworld/sim/src/track/world/ops.rs#preview_fit`
- `trainworld/sim/src/track/wasm/draw.rs#preview_fit` (its two calls)
- `trainworld/sim/src/track/wasm/edits.rs#preview_fit` (its one call)
- `trainworld/sim/src/track/wasm/bridge_tests.rs#t8272_small_water_is_crossed_flat` (new) and the setups named above
- `trainworld/sim/src/track/wasm/edit_table_tests.rs`, `trainworld/sim/src/track/wasm/flyover_tests.rs`: the setups named above
- `trainworld/app/src/game/issues.ts#GroundOverWater`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/track-rules.md` (R120)
- `trainworld/docs/track-and-service.md` ("Water, bridges and ramps": the first bullet and "A bridge by itself")
- `trainworld/wiki/water.md` (first paragraph, and the line on small creeks)

## Deletes

`preview_fit`'s third answer; `bridge::fine_spans` and the `fine` argument, with the sentence about every 3.1 m in `docs/track-and-service.md`. No old model is left.

## Order

`net/validate.rs` and `world/ops.rs` are also in T-8235 and T-8183, and `net/validate.rs` in T-8252. The functions differ, so it can start whenever the overlap check lets it; after T-8235 is simplest.

VERDICT: simplest
