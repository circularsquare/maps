VERDICT: simplest

1. Storing the layout-13 slot-only pair at scale 0 (words 0–1, `STRIDE` 14) and reading places by `placeScale` gives model A's exact formula below zoom 13 with no post-edit repair, no second geometry, and no old fallback kept alongside it (`placeZoom`'s 16-step search, `LINE_RAMP_GLSL`, and the zoom-13 floor in [linePlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/linePlace.ts#L39-L54) are deleted; `?places=1` itself is deleted in `T-7302`).
   - rule: Zoomed out, a line is drawn at its bundle's middle plus its slot, keeping its side at every zoom; exceptions: between zooms 13 and 15 where bundles differ (`T-7509`) — keep (separate task; without it, zooming across 13–15 can still swap sides); below zoom 7 the half-pixel LOD copy limit isn't promised — keep (far out, players won't miss sub-pixel accuracy and capping at 7 avoids extra copy segments); separate bundles on nearby streets can still cover each other far out — keep (flagged in `Ask Anita` with pictures, [T-7513b-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7513b-plan.md#L106)).

2. edit time ok
   - [table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/table.rs#L487-L560) adds 2 `i16` words per row (`STRIDE` 12 → 14) and widens `Move` from 3 to 5 `f64`s inside the existing `view_places` pass; no whole-world scan in a loop, no skipped cache, and no per-preview work. [strokeLod.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L20) (`L171`) checks 4 keys instead of 3 inside incremental `patchSignificance`, with Check 5 guarding against >10% segment growth.

3. derived state: none
   - The slot pair is stored in the existing `places` table ([table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/table.rs#L19)), and `placeReach` reuses its existing `WeakMap` ([linePlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/linePlace.ts#L81-L93)). Deleting `LINE_RAMP_GLSL` removes a duplicated copy of `LINE_PX`.

4. visible: as asked
   - Fixes Anita's 12-22 report on Warsaw with `?places=1` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L526-L529)) with no unasked controls or rules; the far-out bundle-overlap question waits for `Ask Anita` with pictures after building ([T-7513b-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7513b-plan.md#L106)).

5. limits: ok
   - No fixed speed or memory stop rules (Check 5 compares table points and copy segments against master). No penalty, rule, track refusal, or test limit is removed or loosened (`bandConstants.test.ts` tightens from 1 px to 0.5 px over zooms 7–14). No `docs/track-rules.md` rows change.

6. gaps: three small omissions in symbols, internal tests, and worker command forms
   - **Missing uniform registrations in `renderer.ts`:** The plan lists `renderer.ts#placeZoom`, `#place`, `#placeReach`, but `this.strokeU` ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L444)) and `this.trainU` ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L460)) also register `"u_place_zoom"` and must rename it to `"u_place_scale"`.
   - **Internal unit tests in `table.rs`:** `places_table_later_chain_takes_the_place_set_where_ends_meet` and `places_table_eases_a_jump_that_lies_on_a_sample` ([table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/table.rs#L895-L933)) construct 3-element `Move` arrays (`[f64; 3]`) and need setup updates to `[f64; 5]`.
   - **Worker command spellings in Checks 2–3:** Name `venv/Scripts/python.exe trainworld/tools/worker_copy.py` for copying `warsaw.save` (shell `cp` is refused, [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L9), [L595](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L595)), and note that `test:ts` runs per file (`npm run test:ts --prefix trainworld/app src/<path>.test.ts`, [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L208)).
   - **Verified ok:** Every other caller of `placeZoom`, `u_place_zoom`, `PLACE_COPY_ZOOM`, `placeAt`, `placeReach`, `PlaceLook`, `placeOf`, `placeAlong`, and `PLACE_STRIDE` matches the plan; `artifacts/trainworld/scratch/t7478/warsaw.save`, `trainworld/T-007-real-nyc.save`, `places_real_save_settled_lines_dont_overlap` ([places_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/places_tests.rs#L1938)), and `slot_w_px_for` ([places_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/places_tests.rs#L271-L274)) exist as claimed; `wasm/places_tests.rs` is exempt under `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)); all commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L277) (`L290-302, L492, L585-586`); budget matches App logic + Sim (1 game run, Rust tests, counts against master, no benchmarks); 2-run stop instruction is present ([T-7513b-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7513b-plan.md#L96)); no existing standing game check is run; `?places=1` is an existing flag already exercised by the places test suite.

## Goals

- `T-7513` carries no `{goal:...}` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L526).
- goals: none further away

CHECK: PASS WITH FIXES
