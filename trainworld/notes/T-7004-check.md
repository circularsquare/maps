VERDICT: simplest
Reusing the existing `LINE_GAP` stroke, `v_wire.rgb` for the middle colour, `v_wire_hw` for `cw / 6`, `v_stripe.w` (unused on `LINE_GAP` strokes) for `t`, and one new `MIDDLE` bit in `TOUCHED_GLSL` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L149), [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L597-L606)) adds no new pass, varying, uniform, or buffer.

2. edit time ok
Pure shader change in `STROKE_VS` / `STROKE_FS` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L597-L623), [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L686-L712)); no per-edit work, cache, or world scan.

3. derived state: none
All inputs (`t` from `u_lanes.y`, `cw`, `innerGap`, `v_color`, `u_casing_rgb`, `u_wire`) are already computed per vertex/uniform ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L356), [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L473-L477)).

4. visible: as asked
Line-view high-speed doubles outside station boxes keep a middle of `max(cw / 6, innerGap)`, smoothly turning from white (`t = 0`) to pale with a thin centre line (`t = 1`); single track (T-7003), station boxes (`u_cap > 0`), regular lines, and Traffic view are unchanged. `bandStrength` reaches 0 at `LANE_PART_PX` ([rendererParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererParts.ts#L87-L95)), so shared ribbons never overlap `t > 0`.

4b. limits: ok
No fixed speed or memory stop rules, no penalty or rule removed, and 0 track rule rows added or rewritten.

5. gaps: two `STROKE_FS` cap/corner defects to fix before building, plus one test-harness note:
- **`LINE_GAP` cap rounding cuts a notch in the middle (`rendererShaders.ts:690-696`):** The plan says `MIDDLE` skips the see-through cut and "Round ends: the middle runs into the cap as the colour does", without specifying how `if (past > 0.0 && v_aa <= 0.0)` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L690-L693)) behaves. Keeping `d = length(vec2(past, x - gap - radius))` sets `a = 0` for `x < gap` whenever `gap > 0`, cutting a see-through V-notch in the pale middle at every curve joint and terminus. Skipping lines 690-693 entirely restores the whole-stroke cap (`hw = w/2`, [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L665)), which extends far past a wide island's end and sticks out past the casing pass's two-track cap (`u_casing > 0` does not set `MIDDLE`). **Fix:** for `MIDDLE` at `past > 0.0 && v_aa <= 0.0`, use a stadium cap `d = length(vec2(past, max(0.0, x - gap - radius)))` (bounded to `radius` even beside islands, filling the middle through bends), and verify terminus casing in the sweep (applying the same cap to the HSR casing pass if termini show uncased middle ends).
- **T-4246 corner-spur discard skipped (`rendererShaders.ts:711`):** Skipping the wire block for `MIDDLE` bypasses `if (wire > 0.0 && past > 0.5 * v_wire.w + v_wire_hw) discard;` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L707-L711)). At `t = 0` (`radius > v_wire_hw`), the cap's white middle will stick out as a white spur across the outer colour of the next segment at corners (breaking "at `t = 0` it is pixel for pixel master's white third"). **Fix:** keep the equivalent `if (mid > 0.0 && past > mh) discard;` check on `MIDDLE` (and confirm clean joints/termini in the sweep).
- **`strokeWidth.test.ts` JS eval harness (`strokeWidth.test.ts:38-45, 59`):** `drawnOf` does not declare `v_stripe` (only `v_stripe_hs`), strips `v_stripe.xy = ...;`, and `quiet` lacks `MIDDLE`. Writing `v_stripe.w = t;` and `v_stroke_flags |= MIDDLE;` in `STROKE_VS`'s mark block will throw `ReferenceError` until `drawnOf`/`quiet` handle `v_stripe.w` and `MIDDLE`.
- **Verified ok:** Readers table matches `git grep` (`LINE_GAP`, `v_stripe`, `v_wire`, `u_wire`, `TOUCHED_GLSL`, `0.6`, `HSR_WHITE_SHARE`); no new varyings (`shader-varyings.mjs` stays <= 8); done commands and Leeds fixtures (`artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save`, `artifacts/trainworld/scratch/t6967/sweep_leeds.js`) exist; no off-by-default setting or edit-pricing path.

6. goals: none further away
T-7004 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L740). L1 (line widths) and L4 (trains on rails) are untouched; L2 (no gaps at joins) is preserved once the `LINE_GAP` stadium cap fix above is applied.

CHECK: PASS WITH FIXES
