# T-8144 plan (12-28, from reading the code)

**After the code review, 12-28 (track lead). This counts over everything below.** The review (`artifacts/trainworld/review/t8144-T-8144-code-written-20261228152403306313-opus.md`) is right on all three. From reading; nothing run. A new run on tree t8144, Opus.

**Shape:** a corner is laid once, with room for the rounding, and its radius is stored. Nothing is laid, measured and laid again. The retry loop in `tangent_arc` goes.
1. **Room, in `tangent_arc`.** For the cap's circle, each leg `t = rc * tan(step/2)` gets `m` longer, `m = (sqrt(t*t + 2*rc*QUANT) - t) / 2`: what a corner put 1 mm off to the side can cost a leg of that length. That is about 1 mm on a right angle and 0.1 to 0.3 m on a turn of a degree, where the leg itself is that short. So lay for the radius `rc + m / tan(step/2)`, never above `r`. The circle it reports stays the cap's. The turn is taken from the wider circle, as `lay` does now.
2. **Stored radius, in `design_radii`.** A made automatic corner whose legs lack at most `FIT_TOL / 2` for the cap's own curve gets the cap as its set radius (the fit lets a set radius overrun a leg by `FIT_TOL`; half, as two corners can share a leg). Otherwise as now, with `floor_mm`. This covers the shift in `RailEnd::line` (finding 3), and ghost and laid track get it from the one place.
   Both are needed. I tried it outside the game on 26,400 rounded corners (turns of 0.2 to 170 degrees, radii 25 to 1500 m): refused 58.5% as today without the loop, 2.9% with 1 alone, 17.4% with 2 alone (all on turns under 10 degrees), 0% with both, where the most any leg lacked was 0.5 mm.
3. **Stays from the first run:** `floor_mm`, `min_centre_radius` and its callers, `design_corners`' minimum, and `f.radius[j]` in `validate.rs`, with the reason its first filter keeps `ground_radius()` in one line.

**Not in this task: lead-ins (findings 1 and 2).** `lead_in_capped` sizes a lead-in for the angle seen from the node, not the real turn, so its curve comes out some 6% tighter than asked at a right angle. That is so at every design speed, and crossovers use it too, so putting it right moves corners by meters. It gets its own task with its own plan. Finding 1 (moving a piece's end) goes with it: alone it changes nothing a player sees. Until then a four-track curve at 20 km/h in Corners mode, or by moving an end, is still refused. Write that in the note.

**Test: a sweep in place of single cases.** Extend the preview test of T-6187: every curve the ghost proposes at the cap is accepted and is no tighter than the kind's smallest radius. Over turns of 0.2 to 170 degrees (some 40, uneven values); 1, 2 and 4 tracks at 20 km/h, maglev and high-speed at their smallest radius, and one wide design speed; unscaled, and scaled at 60 degrees north; from the node and from rails 4 m to either side of it; the node on some 5 uneven positions and headings. Clicks well past the circle (3 times its reach), so none is itself too tight. Under a few seconds in all. It must fail on master, and with the retry loop taken out before 1 and 2 are in.

**Stop and report** if the sweep still finds a refusal with both in (send the case: turn, radius, side); if an existing test's expected radius changes other than up to its own cap; if any track already laid moves.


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
