VERDICT: simplest
Keeping the stored zoom-15 tangent as today's lines layout and adding the units-vs-lines handover as negative-`at` difference bends with an explicit per-bend count resolves all three check-2 faults (corrupted `band.n`/`pairExtra`, frozen `Piece.v`, and `BAND_M_RANGE` clamping) without post-hoc repair or duplicated state. Splitting the bend-count format change into Landing 1 keeps the format refactor isolated from the layout change in Landing 2.

2. edit time ok
- Landing 1 adds no per-edit scans (one extra float/padding per bend in existing uploads).
- Landing 2 adds one O(n²) merge pass over units (~2× lines where lines use two tracks), cached per `tr.walk` like the lines pass ([ribbonSlots.ts:360-365](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L360-L365)); `redo` is untouched and no whole-save pass is added.

3. derived state: none
- Both layouts and the difference bends are recomputed per `ribbonSlots` call from strokes and rails.

4. visible: as asked
- Landing 1 has zero visible change (pixel-identical stop rule).
- Landing 2's zoomed-in/zoomed-out handover, gap-based fold, and slide crossing are described in "For her first" and asked of Anita ([T-7174-plan.md:11-29](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7174-plan.md#L11-L29)); published builds do not pack and do not change.

4b. limits: ok
- No fixed speed or memory stop rules; no penalty, rule, or test limit is removed (the two Guro pitch-3 asserts are updated for the new behaviour and listed for approval).
- Proposed R39 ([T-7174-plan.md:65-66](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7174-plan.md#L65-L66)) is 27 words (≤ `MAX_WORDS = 30` in [track-rules.mjs:8](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8)).

5. gaps: Landing 1 misses several stride-2 readers of `Strokes.bends`, misidentifies two track-curve `n.bends` readers, has a 3-vs-4 float `rgba32f` alignment mismatch, and omits `strokePost.test.ts` (Landing 2's readers, fixtures, and done command match the code).
- **Missed stride-2 readers of `Strokes.bends` (must update in L1):**
  - [strokePost.ts:79-93](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokePost.ts#L79-L93) and [strokePost.ts:231-239](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokePost.ts#L231-L239) (`bendCount` `/ 2`, `room * 2`, `end / 2`, `tail.length % 2`, `range.start * 2 !== old.length`).
  - [lineAhead.ts:233](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L233) and [lineAhead.ts:239](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L239) (`size / 2`, `start * 2`).
  - [bandConstants.ts:364](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L364) (`sameEnd` hardcodes `k < n * 2` and `p * 2 + k`).
  - [bandConstants.ts:341-344](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L341-L344) (`trainBandGLSL`'s `curveBend` packs two 2-float bends per `rgba32f` texel via `u_curve_tail + i / 2` and `.xy`/`.zw`).
- **Misidentified readers in L1:** [rendererTrains.ts:191](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L191) (`case "bends":`) and [networkEval.ts:258](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L258) (`bendAt`) read track-geometry curve offsets (`n.bends`), not band bends (`n.lines.bends`). The real band-bend reader in `rendererTrains.ts` is `curveTable` at [rendererTrains.ts:171-181](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L171-L181) (`bends.length / 4`, `byteLength / 16`, `src.append = { key: -1, start: range.start * 2 }`).
- **3-float vs 4-float `rgba32f` mismatch in L1:** `keepTexture` ([rendererStrokes.ts:126](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L126)) and `curveTable` ([rendererTrains.ts:174-181](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L174-L181)) upload `Strokes.bends` directly as `"rgba32f"` (4 floats/texel) with no 3→4 repacking. Writing 3 floats/bend in `bendWriter` ([T-7174-plan.md:69-70](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7174-plan.md#L69-L70)) would misalign every bend after index 0 on the GPU; store 4 floats/bend `(at, delta, count, 0)` in `Strokes.bends` behind one exported `BEND_FLOATS = 4` constant in `bandConstants.ts` so all readers (`visitBends`, `bendWriter`, `sameEnd`, `strokePost.ts`, `lineAhead.ts`, `rendererStrokes.ts`, `rendererTrains.ts#curveTable`, `BAND_GLSL`, `trainBandGLSL`) agree with zero repacking.
- **Missed `Bend` field sites in `ribbonSlots.ts` for L1:** [ribbonSlots.ts:817](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L817) (`turned` reconstructs `{ at, delta: -delta }`, dropping `count`) and [ribbonSlots.ts:926](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L926) (`differs` compares only `at` and `delta`).
- **L1 test gaps:** [strokePost.test.ts:14](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokePost.test.ts#L14) and [:36-68](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokePost.test.ts#L36-L68) hardcode `{ at, delta }` and 2 floats/bend (add to L1 Production files and Done command). Also resolve the internal contradiction on `bandConstants.test.ts` ([T-7174-plan.md:75](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7174-plan.md#L75) says "pass unchanged" while [:146](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7174-plan.md#L146) lists it as edited; its `texelFetch` mock at [bandConstants.test.ts:59](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.test.ts#L59) and length assert at [:82](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.test.ts#L82) must update for the new stride).
- No new off-by-default setting or edit pricing step is added.

6. goals: none further away
- T-7174's head tag in [TASKS.md:738](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L738) carries no `{goal:...}` tag. After L1 + L2, L3 ("Lines get as close to covering their own track as they can, spreading out only where they would overlap") becomes truer, and L1 ("A line's width depends only on how many lines run beside it") is preserved by L1's explicit bend counts. No refusal, rollback, or undo is added.

**L1 on its own:** Yes — L1 is a pure zero-visible-change refactor that does not depend on Anita's answer on L2's look, so it can start and land before she replies **once the five L1 reader/format/test fixes in item 5 are folded into the plan**.

CHECK: PASS WITH FIXES
