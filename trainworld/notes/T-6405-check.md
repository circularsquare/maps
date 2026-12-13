VERDICT: simplest
Storing the per-point `across` direction once where the sim already holds both rail points ([polylines.rs:104-117](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L104-L117)) and carrying it alongside `lane` into `Strokes.band` avoids join-time neighbour lookups, mitre approximations (which still break R37/R38), and thinning hacks.

2. edit time ok
No whole-world scan or skipped cache: `sample_mid` already computes `p - q`, single-rail `sample_into` adds two rail-point reads per point only for redrawn lines, and the app interpolates one extra value beside `lane` in [networkLines.ts:379-450](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L379-L450). (Note: the `bandDiffers` gap in item 5 must be fixed so curved lines keep LOD merging.)

3. derived state: none
`across` is emitted from the rails alongside `lane` at polyline build time and travels in the existing buffers/caches (`DrawnLineRow`, `Strokes.band`), invalidated by `sameBytes`/`sameBands`.

4. visible: as asked
Zoomed in (~z19+) at sharp corners, double-line halves, bare double tracks, and side-by-side ribbons meet cleanly instead of stepping apart; no controls, rules, figures, or trains change.

4b. limits: ok
No fixed speed or memory stop rules (the game check compares tree beside master in the same session on `T-007-real-nyc.save`). `I5_JOIN_M` (0.5 m) is unchanged; deleting `checks/drawn-joins.mjs` is justified because it skipped save opening and is replaced by `clockInvariants.ts` via `reads.invariants()`.

5. gaps:
- **Missed `strokeLoc` list:** [renderer.ts:412](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L412) hardcodes `["a_seg", ..., "a_band", "a_band_m"]`. Without adding `"a_across"`, `bindAt` ([rendererStrokes.ts:634-638](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L634-L638)) gets `loc = undefined` (`undefined < 0` is `false`) and calls `gl.vertexAttribPointer(undefined, ...)`, corrupting attribute 0.
- **Missed `StrokeGather` VAO:** [strokeGather.ts:70-76](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeGather.ts#L70-L76) sets up its own VAO binding only `a_band` and `a_band_m`. The plan's Readers table (line 116) wrongly marks it "unchanged code"; it must also bind `a_across` at byte offset 12 or gathered draws read `(0, 0)`.
- **`bandDiffers` disables LOD on all curved lines:** [bandConstants.ts:101-106](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L101-L106) (called by [strokeLod.ts:123](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L123) and [:158](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L158)) compares every slot up to `BAND_STRIDE` and checks `b[o + k] !== b[o + k + 1]`. Because `across` varies along curves, `bandDiffers` must ignore the `across` slots (6–7) so `strokeLod` still merges curved runs (which `joinBand` already preserves at the merged ends).
- **Traffic-view picking:** [trafficBands.ts:159-160](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trafficBands.ts#L159-L160) writes `pick` into a zero-filled `newBand(n)` via `writeBandEnd` without copying `across` from `LB`, leaving Traffic-view `topSeg` on segment normals while `STROKE_VS` uses `across`.
- **Lone lines / plain doubles / 0-angle / `partSel` edge cases:**
  - [trackStrokes.ts:92](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L92): `if (band && !this.banded)` must also allocate `this.band` when `across` is passed without `band`.
  - [networkEdges.ts:223](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L223): `railPoints`' early return `if (near(mid, given, tol) && lane === 255)` drops `across` on plain doubles unless it includes it.
  - `writeAcross` ([bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts)): since `0` means "none", a real angle quantizing to `0` (exact N-S track) must map to a non-zero value (e.g. `1..32767`) so it does not fall back to the segment normal.
  - [rendererShaders.ts:461-464](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L461-L464) (`partSel`): `u0` and `u1` sample both segment ends, so `partSel` needs per-end `shift0` and `shift1` using each end's `across`.
- **Verified OK:** no overlap with T-6017; no edit-pricing path touched; `LINE_PT_STRIDE` readers in [mend_tests.rs:816](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L816) and [polylines_tests.rs:981](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L981) already use the constant; fixture `t6004_two_way_plain_double_is_one_stroke_on_the_middle` exists at [polylines_tests.rs:1006](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L1006); done command and tests match.

**Landing order (T-6404 vs T-6405): land T-6404 first.** T-6404 ([T-6238-plan.md:90-202](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6238-plan.md#L90-L202)) restructures `Strokes.band` from 6 interleaved Int16s to 16 per-end-block Int16s and replaces `a_band`/`a_band_m` with four `ivec4` attributes across ~20 files. Landing T-6405 first would force T-6404 to immediately rebase and rewrite `a_across`'s byte offset, `bandConstants` helpers, and VAO/shader bindings; landing T-6404 first lets P3 T-6405 add `a_across` once at the end of the final record layout (14 of 16 WebGL2 vertex attributes).

CHECK: PASS WITH FIXES
