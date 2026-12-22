VERDICT: simplest

1. **Model:** simplest. It uses one stored table, the existing append-only arena and the existing `BendRange`. The old drawing stays only behind the switch, and T-7302 landing 6 deletes it.
   - **Matches landing 2a:** yes. It is right that `strokeGather.ts` (:146 copies `band` whole) and `rendererDraw.ts` (:201-205, :265) need no edit.
   - **T-7390:** it shares no production files with this plan, so either can land first.

2. **edit time ok.** It removes the forced whole post at `strokePost.ts:150`. A run break depends only on segments `b-1` and `b`, so `patchSignificance` still works.

3. **derived state: none** new. Joins, zoomed-out copies and patches all read `Strokes.places`. Kept rows keep their index because the arena only appends, and compaction changes `bendGeneration`, which makes `renderer.ts:742` upload the lines whole.

4. **visible: as asked.** With the switch off, every new branch depends on `s.places` or `placesOn`. The one shared change is `strokeBends`: it passes `[]` for the empty table, which binds the texture and uploads nothing.

5. **limits: ok.** No track rule rows are added or reworded, and there is no fixed speed or memory stop rule.

6. **gaps:**
   - **The join check skips the zoom where gaps are widest.**
     - The plan says checking the key zooms catches a mismatch "at any zoom". That holds for the stored moves, but not for the double-track spread, which stays near 0 until `lineGrowth` starts (`strokeWidth.ts:156-161`).
     - By my arithmetic for New York, a single 2 m off a double's middle is about 2.4 px off at 16.1 (limit about 2.5), about 3.1 px at 16.5, and back under the limit at 17.2.
     - Master samples close to this point on purpose (`close(1)`, `drawnJoins.ts:29-41`).
     - **Fix:** check the `bandViews` zooms as well as both rows' keys. Also name the helper that builds a `BandView` at any zoom, since today that code is inside `bandViews`.
   - **"Zero `drawn gap`" with the switch on probably can't pass in this landing.**
     - With places on, `networkLines.ts:1185` drops `mid`, the easing where a single meets a double. The build plan moves that easing into the place, which is 1b's work.
     - Today's table is one constant row (`wasm/places.rs:7-17`), so it has no easing. A single meeting a 7 m double is about 4 px off at 16.1.
     - **Fix:** require zero gaps caused by differing places. List the single-to-double gaps as held by T-7370, and do not loosen the threshold to hide them.
   - **The width formula does not match the shader.** The plan has `loneW * (1 - share * (1 - BAND_SHARE))`. The shader's `bandWidth` also eases the line's kind to 1 (`bandConstants.ts:26`, `rendererShaders.ts:312`). At full share the plan gives 0.99 line widths and the shader 0.8, so the gap limit is up to 24% too loose. **Fix:** call `bandWidth(lineK, share * (1 - BAND_SHARE))`.
   - **Zoomed-out copies can stray past their tolerance below zoom 13.**
     - Key 13's place is held there, but the line narrows more slowly than the map shrinks. The scales for 13, 14 and 15 therefore understate the error.
     - The place part alone can reach about 0.8 device px at zoom 10, against `LOD_TOL_PX` 0.25, and about 1.6 px with line size at 2x. The build plan allows 1 px from zoom 10 to 15.
     - **Fix:** scale key 13 for the lower zooms too, and add a test that copies stay within 1 px at zooms 10 to 14, at line sizes 1 and 2.
   - **`lay` would allocate unused bends.** With `bendCount` now counting place rows, `new Float32Array(room * BEND_FLOATS)` (`strokePost.ts:84`) reserves 16 unused bytes per row, about 3.8 MB on New York. **Fix:** give bends no room when `placesOn`.
   - **No check reads the patched place texture.** `checkTextures` only walks `rnd.keptTex` (`rendererStrokes.ts:454`), and `placeTex` is not in it. A wrong row range would pass `patch=check`. **Fix:** after the edit, compare one picture with the same network posted whole.
   - **The full suite with the switch on isn't mentioned.** Say that T-7376 (landing 5b) holds it.
   - **Checked and fine:** both saves, all seven named test files, `patch=check` and `invariants=1` exist. The changed `mode === "whole"` assertion (`strokePost.test.ts:44`) is named in the plan.
   - **Not checked:** I am read-only, so I did not run `worker_allowlist.py` on the commands. The orchestrator should.

**Goals**
- goal L3 still untrue: the switch stays off and the places are constant; held by T-7370, T-7372, T-7373, T-7374, T-7375, T-7376, T-7362 and T-7302.
- goals: none further away

CHECK: PASS WITH FIXES
