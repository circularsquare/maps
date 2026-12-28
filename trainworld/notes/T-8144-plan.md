# T-8144 plan (12-28, from reading the code)

**Call made mid-build, 12-28 14:58 (orchestrator, answering t8144's question 1):** B, good catch. The rounding is on the tangent length t = R * tan(step/2), so one grid step in t is what each round has to gain, and that is QUANT / tan(step/2) in radius. On a shallow corner that is up to some 20 cm of radius, but the curve itself moves by well under a millimetre, which is what the plan promises; say that in one comment (the why, one line). Keep the cap rad <= r, the 4 rounds and the stop rule. In the shallow test check two things: accepted, and the laid radius is never under the cap. If rad reaches r and it is still short, that is a click that itself needs a tighter circle: refused, as today. Question: "In stroke.rs tangent_arc retry loop, the plan says widen rad by shortfall plus 1 mm for up to 4 rounds. On a shallow click (say turn 0.01-0.02 rad, tan(step/2) ~ 0.005-0.01), if t rounds down by 0.05 mm, adding (short + 1 mm) only grows t by ~0.06 mm per round, so 4 rounds stay on the same 1 mm grid point and fail the stop rule (still short after 4 rounds). Options: (A) keep rad += (short + QUANT) * k strictly as written, or (B) use rad += (short + QUANT / (step.abs() / 2.0).tan().min(1.0)) * k (still capped by rad <= r), which grows t by at least 1 mm on shallow corners so it crosses the roun"

**Call made mid-build, 12-28 15:13 (orchestrator, answering t8144's question 2):** A. It doesn't loosen the check (the 1e-6 stays), it lets both checks judge the same number: geom.rs already says a stored radius uses the scale at the arc's middle, and f.radius[j] is that. Three conditions: (1) net/validate.rs has a second reader of p.ground_radius() just above tight_track (the closure near line 317, next to at_least): give it the same source, or say why it must differ; (2) ground_radius() stays as it is for speeds; (3) f.radius[j] must be the arc's own radius for every piece that reaches the check, cut pieces included: t8103_a_cut_keeps_an_old_tight_curve and the t7261 tests must pass unchanged. If any of their expected results would change, stop and report it. Write one line in the note: the two differ by up to about 0.01 mm on a curve that runs north or south at high latitudes. Question: "The scaled 60N 4-track test failed with RadiusTooSmall(1) even though tangent_arc and design_radii set verts[1].radius = 31.0 and f.radius[1] == 31.0 exactly. Cause: fit_shape sizes rp[j] = 31.0 * merc_k(y_mid) (at arc middle), so f.radius[j] == 31.0 and geom::at_least accepts it; but Piece::ground_radius() divides rp[j] by Simpson p.g over (y_start, y_mid, y_end). On a northward-curving arc at 60N, y_simpson is ~2.7 m north of y_mid, so p.g > merc_k(y_mid) and p.ground_radius() = 30.9999886 m (11 um short, > 1e-6). validate.rs tight_track checks p.ground_radius() instead of f.radius[j], so AN"

**Checked 12-28:** The check (notes/T-8144-check.md) passes the plan with fixes, all accepted: only after T-6187 is on master; no test is added to R108's row, only existing tests are extended; the repeated radius in route_op_ramped goes.

**Worth doing, on top of T-6187.** That task made the ghost ask for the same smallest radius as the laid track, so both now hit this together. It shows where the design speed's curve is tighter than the kind allows: four tracks at 20 km/h (31 m), and maglev at low speeds (100 m and up).

**Rule:** where the game picks the smallest radius itself, the curve it lays has at least that radius, on the piece's own tracks.

**Three causes, by reading**
1. **The floor.** `design_radii` floors the radius to the millimetre with no allowance. In the game's scaled frame the radius is `cap * k / k`, which can land a hair under 31 and floor to 30.999. `params.rs#floor_mm` exists for exactly this.
2. **The rounded corners.** `tangent_arc` places corners for exactly the cap, then rounds them to 1 mm. The legs come out up to 0.7 mm short per curve, so the fit narrows it: 1-2 mm on a 45-90 degree corner, more on a shallow one. On big curves the map scale also differs between the start and the arc.
3. **The wrong minimum.** `design_corners` uses the kind's radius, not the inner track's: 25 m for four tracks where 31 is needed. That is the task's second case.

**Changes**
- `geom.rs#design_radii`: use `floor_mm`.
- `stroke.rs#tangent_arc`: after rounding, fit the corners at the cap. If a made corner is short, lay them again for a circle wider by the shortfall plus 1 mm, at most 4 rounds (as `design_radii`'s own loop). Only where the cap's circle is used (`r > rc`). The circle it reports stays the cap's, so T-6187's test keeps its 31.0.
- One function for "smallest centre-line radius for this kind and outer offset", in `params.rs`. `draw.rs#route_min_radius` calls it. `route.rs#route_op_ramped` calls it in place of its second copy of the formula, and `design_corners` calls it with the piece's own outermost track. `draw.rs#trace_start` has the same formula on its own base radius and can share it.

**Don't loosen the check.** `at_least` and `tight_track` keep their 1e-6. A looser check would let a player's own too-tight curve through (rule R108: "No track is drawn or built tighter than its kind's smallest radius").

## Deletes
The second copy of the outer-offset formula in `route_op_ramped`, and the bare `min_radius` in `design_corners`.

**Readers**
- `tangent_arc`: `ghost_tangent` and `fit_stroke`, so ghost and laid track stay the same curve.
- `design_radii`: those two, `design_corners` and `trace.rs`.
- `design_corners`: two calls in `edits.rs`, reshaping a piece and moving its end.

**Player sees:** at low design speeds, a tight curve off a track end that was refused at random is now laid. Reshaping four tracks gives a corner that can be built. Curves move by millimetres at most. A click that itself needs a tighter circle is still refused, as is one within a few mm of the limit. No strings. One changelog item. No rule row added; add the test to R108's row. Goals: one false refusal fewer. Not asked for: none.

**Edit time:** at most 4 fits of a few corners per ghost. No derived state.

**Tests**
- In T-6187's `t6187_ghost_tangent_uses_route_min_radius`, put back the assertion that the preview is accepted (it was taken out because of this bug), for all 8 cases. Add one shallow click with a long tail, and one in the scaled frame at a high latitude. Failing first: 4 tracks at 20 km/h, 80 m.
- One reshape of a four-track piece at 20 km/h: the new corner is at least 31 m and is accepted. Extend an existing reshape test.
- Full Rust tests. One game look: the four-track U-turn, placed.

**Stop rules:** a case still short after 4 rounds; or an existing test whose expected radius changes by more than 1 mm.

**Not checked:** curves in Corners mode start from `lead_in_capped`, which rounds the same way. If the four-track case fails there too, give it the same treatment only if one shared helper covers both. Otherwise report it.

**Estimate:** 50 min, Neon. Several trees differ from master in `stroke.rs` and `edits.rs`; for most it looks like an older base, not their own work.

VERDICT: simplest (`floor_mm` alone is one line, but cures only cause 1)

## Production files
- `trainworld/sim/src/track/geom.rs#design_radii`
- `trainworld/sim/src/track/params.rs#floor_mm`
- `trainworld/sim/src/track/params.rs#min_centre_radius`
- `trainworld/sim/src/track/wasm/stroke.rs#tangent_arc`
- `trainworld/sim/src/track/wasm/stroke.rs#design_corners`
- `trainworld/sim/src/track/wasm/draw.rs#route_min_radius`
- `trainworld/sim/src/track/wasm/draw.rs#trace_start`
- `trainworld/sim/src/track/wasm/route.rs#route_op_ramped`
