1.
VERDICT: simplest
- Moving high-speed lines' white centre to one post-colour pass (`u_white_pass`) owned by `HSR_WHITE_SHARE = 1/3` in [strokeWidth.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.ts) (using a `WHITE_ONLY` bit in `v_stroke_flags` at [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L149-L150), no new varying) removes the separate `trafficStripe` / wire branches, `lineStripeFade`, `u_hsr.w`, and overdraw from Traffic's tracks and neighbouring rows.
- T-6968 removes the single `&& u_band_traffic == 0` guard at [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L594), verified to be the only place bare track (`u_kind == 0`) reads the view.

2. edit time ok
- Render-only change; no edit-time or sim work. Adds one instanced draw per line colour pass only when `StrokeCache` redraws ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L103), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L231)), with non-high-speed strokes vertex-culled off screen.

3. derived state: none
- The white centre width (`HSR_WHITE_SHARE / 2 * cw`) is computed directly per vertex from the stroke's drawn colour width `cw` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L479)).

4. visible: where two different lines overlap on neighbouring tracks of a wide piece (before T-6592), one high-speed line's white centre now shows over the neighbouring line's colour instead of being hidden; [draw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/draw.ts#L24) also shifts `FAST_CORE` from `0.34` to `1/3` (unnoticeable).
- T-6968 makes bare track identical in Line and Traffic view, as asked (Level/Speed/Profit overlays unchanged).

4b. limits: ok
- No fixed speed or memory stop rules; no penalties, track rules, or test limits removed beyond replacing the 3–5 px line fade and 11% wire expectations with Anita's 12-18 1/3-width rule and updating `partedStripe({ traffic: 1 })` from `0.8` to `0.4` ([strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L215-L216)).

5. gaps: three small shader/pass details need fixing before launch:
- **Traffic view through station boxes (`cap > 0`, `apart === true`):** [T-6967-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6967-plan.md#L70-L71) says the white pass draws mode 1 in `"band"` look once lanes are apart, "also through boxes." In [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L278), the colour pass skips mode 1 when `cap > 0` (`if (cap > 0 && mode === 1) continue;`), drawing only modes 2 and 3. Drawing white in mode 1 when `cap > 0` would: (a) on double track (`lfm > 0`), draw white at offset 0 over the empty station box/crowd between the two parted tracks (no mode-1 band was drawn there); (b) on single track (`lfm == 0`), size white from mode 1's `min(max(core * wmul, wl), u_cap)` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L460), [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L469)) instead of mode 2's drawn `min(wl, u_cap)`. Match the white pass to the colour pass when `cap > 0` (e.g., mode 2 on single track; on parted double track in boxes the gap between modes 2 and 3 is already open, or draw mode 1's band in boxes too).
- **Reset `u_white_pass` after `stroke`:** [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L287-L288) resets `u_full_pass` and `u_lane_mode` to 0 after the pass loop; it must also reset `gl.uniform1i(u.u_white_pass, 0)` so subsequent `kind !== 1` or direct `ghostPass` draws ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L437-L449)) cannot inherit `u_white_pass == 1`.
- **Guard `late` / `v_dash` in the white pass:** [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L408-L409) sets `late` and `v_dash = u_full_dash` whenever `u_casing <= 0.0 && u_only_sel == 0 && u_full_pass == 0`. Add `&& u_white_pass == 0` to `late` (and/or return early for `WHITE_ONLY` before `v_dash`/`edge` in [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L665-L678)) so crowded Traffic bands don't dash their white centre.
- Readers tables, deletes, done commands (typecheck, `strokeWidth.test.ts`, `bandConstants.test.ts`, `shader-varyings.mjs`, `gates --change fix`, Leeds/Berlin sheets) and wiki check are otherwise complete; no new setting or edit-pricing path.

6.
goal L1 still untrue: four-track line-width jumps remain untouched (T-6967 only fixes the high-speed white centre share); held by T-6592 and T-6955 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L712-L730)).
goals: none further away

CHECK: PASS WITH FIXES
