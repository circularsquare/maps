# T-6238 plan: a bundle keeps its width at every zoom where its tracks part (with T-6166)

**Mid-build call (orchestrator 13, 12-13 15:00, PLAN CHANGE from artifacts/trainworld/claude-reviews/t6238-review.md finding 1, settled yes):** the line width setting (0.5-2) scales the live pitch, so bends are kept over 0.5x `closePitch` to 2x `FAR_PITCH`, `SOLO_CONTACT` sits past 2x `FAR_PITCH`, and the knot-thinning list gets the same pitches; otherwise wide-line players get the narrowing back zoomed out and narrow-line players stay packed near z18.

**Order: L3 (T-6404) lands before T-6405 (notes/T-6405-plan.md), which appends its across after T-6404's two end blocks; T-6404 does not wait for it.**

**Mid-build call (orchestrator 9, 12-13 12:30, notes/T-6403-design2.md "Build check 12-13"):** shape 19 line 3's 3.09 m is in the samples (a four-track pool's middle drifting before the 70 m SPAN_M cap splits it), the same at every pitch, so L2 is right. The ribbonSlots test keeps its no-swing check at zoom 15 only; at other pitches each knot is compared with a small independent pool merge in the test within 0.1 of a line width, plus the existing jump checks. L4 adds: the 70 m cap becomes part of the walk (the ribbon ends where its tracks would span more than 70 m and the split eases like a line leaving; placeAt drops its own cap), next to the walk-step middle.

**Mid-build call (orchestrator 9, 12-13):** no bend reduction anywhere. L2 and L3 below are rewritten to match notes/T-6403-design2.md (the like-signed merge rule in T-6403-diag.md is withdrawn).

Written 12-13 against master 850d6f85d, with all five fixes from the Neon check (notes/T-6238-check.md) folded in.
Read only, nothing run. Paths are under `trainworld/app/src/map/` unless they start
with `trainworld/`. Her report: 8800, 12-11 21:39, `artifacts/trainworld/review/her-8800-2026-12-11/constrict-{1,2,3}.png`
(near Secaucus Road, NJ). Her save is the re-download just before the shots, `C:\Users\anita\Downloads\trainsworld-new-york-boblovespi-day-511.save`
(12-11 21:38), not yet in the scene library: the orchestrator copies it to `artifacts/trainworld/scratch/t6238/fetched/` and
lists it under "Her saves" in trainworld/docs/test-scenes.md. The design this finishes: notes/T-6163-design.md (landings 1
and 2 are T-6163 and T-6181, landed; this is its landings 3 and 4), review notes/T-6163-design-check.md.

## Cause: the pack is judged at zoom 15, the bands are drawn at the zoom in view
- On 8800 `PACK_LINES` is on (lineBands.ts, `location.port === "8800"`). `ribbonSlots.ts#placeAt` merges a walk's lines
  into packs where their bands would overlap at `read.pitch`, which is `FIT_UNITS`: a band's width at zoom 15 (12.4 m
  at New York). The knots store the result: slot in line widths plus metres to the pack's middle (`Strokes.band`).
- The shader draws the slot at the line width in view, so in ground metres a band is about 3x wider at z13 (36 m) than at
  z15. Two packs that just fit apart at z15 (two doubles 25-70 m apart) overlap each other at z12-14: the bundle reads
  narrower. Where the tracks come back within the z15 merge distance, the lines are one pack, spread a full width
  each: the bundle widens again, with a jog over the 25 m between samples. That is her "narrows where two tracks part
  past a set gap". Zoomed in (z15 and up) the packs don't overlap, so it looks smooth.
- A regression from T-6147 (12-11, `fitGroups` at z15): before it, tracks beside each other were one ribbon at every
  zoom. The published build has the same fault through `fitGroups`; it goes there when she turns the pack on.
- **Same cause as T-6166.** T-6166's "the joining line sits too far zoomed in and overlaps zoomed out" is the fit at
  one zoom on a band whose width follows the zoom, and its "swap-backs from fitGroups judging fit at zoom 15" are the
  same call. In the pack path, the ease windows T-6166 names are now pack moves too. **One plan covers both:** fold
  T-6166 into T-6238 (or the reverse). Only one part of T-6166 is left over: where a walk's link ends while its pack is
  still merged at the zoom in view (big groups zoomed out, splays past 25 degrees), lines still step as today.

## Simplest model and invariant
- **Invariant:** at every zoom, the lines of a walk at a place sit in the walk's network order, each as close to its own
  track as it can be with neighbours at least one pitch apart (pitch: a band's width at the zoom in view, in ground
  metres). A line's place is one stored function of the pitch, and every reader evaluates that function at the pitch in
  view.
- The function is exact and small. The merge is a pool-adjacent merge, and pools only merge as the pitch grows. So a line's
  offset is a base plus a slope times the pitch, with a bend at each merge it takes part in. Two pools that just touch
  give the same places packed or apart, so the offset has no jump at any zoom. A line takes part in up to n-1 merges in
  a walk of n tracks (3 at Times Sq, about 12 on the LIRR main line), so each knot keeps all its bends, stored once per
  knot in a table, never cut to a fixed count (T-6403-design2.md: cutting to two moved lines up to 30 m). Record per
  segment end: base, slope, a reference into the bend table, and the two pitches its width ramps between (alone to
  band, so nothing pops on zoom). 8 Int16 an end, 16 a segment, plus the table.
- **Why nothing simpler works:** a fixed fit at a lower zoom pulls lines off their tracks at z15 where there is room
  (her T-6147 rule), and the thinning moves below that zoom. A longer ease at the pack step hides the jog, but the
  bundle still overlaps itself. Knots recomputed per zoom mean a whole-network ribbon pass on zoom, and values at fixed
  zoom steps miss a bend by up to 15 m (the design's figure for a 13-line join).

## Landings (four tasks, each about 90 min; Builder: Astra)
The record changes in about 20 places. Splitting at these seams keeps each landing checkable, with no visible change until
the last one.

**L1, new task: one reader for `Strokes.band` (refactor, 40-60 min).** Every reader that indexes the record by stride
goes through exported functions in bandConstants.ts: read one segment end (slot, width share, metres), write one, join
two (start of one segment, end of another), and compare. Copiers that move whole strides (lineAhead, strokePost,
strokeGather, rendererStrokes) stay as they are. Done when `BAND_STRIDE` is indexed only in bandConstants.ts and those
copiers. Every test and check passes unchanged. drawnJoins.ts's join test (`Math.abs(a.slot - b.slot) > 1`, raw Int16
units) keeps its tolerance: scaled to line widths (`BAND_RANGE / 32767`) when it reads floats.
- bandConstants.ts#sampleOnStroke and new readers; pick.ts#topSeg (and `widestShift`); drawnJoins.ts#drawnEnd;
  oneWayMarks.ts#trainChevrons; trafficBands.ts#trafficBands; strokeLod.ts#bandDiffers#fillMerged;
  networkLines.ts#sameStroke; trackStrokes.ts#add (writer; T-6137's track tangents stay in the first four numbers on
  track strokes, named by their own writer and reader, so no attribute is added); checks t2222-band-sweep.mjs,
  t1799-bands.mjs, t3157-look.mjs; bandConstants.test.ts, lineAhead.test.ts.

**L2, T-6403: each knot holds a line's exact place as a function of the pitch, read at the z15 pitch (25-40 min left).**
No visible change: `Strokes.band` keeps today's 6 numbers, written from the function at the z15 pitch. The tree
(`.tw-trees/t6403`) already has the merge events, the fit-anchored tangent and the zoom-15 reference; what is left is
the two rules below and the tests.
- **Rule 1, a knot never holds a blend made on the CPU inside a walk.** At stretch-only steps (same lines and slot both
  sides) and pack moves (same walk), the knot takes its whole function (tangent and bends) from the samples, as the
  metres already do; the step's S window stays only for the Traffic recipe. Between two samples nothing is mixed: each
  knot is its place's own merge result, and readers interpolate evaluated values. Only real walk steps (a line joins or
  leaves, the order changes) still mix both sides with the step's weight, keeping the union of their bends; the middle
  keeps T-6147's own window there until L4 (orchestrator 9's call), so the zoom-15 drawing stays master's.
- **Rule 2, no reduction.** `reduceBends` goes. A knot keeps every bend, stored once: fixed numbers per knot (place,
  tangent slot, width loss, recipe, metres, bend start, bend count) and the bends (contact pitch, slope change) in the
  profile's own tail. Bends whose contact lies outside the z12-z18 pitches fold exactly into the tangent, or drop.
- Knot thinning: drop a knot only where its evaluated place at the z12, z14, z15 and z18 pitches is within 0.1 m of the
  line between its neighbours (readers interpolate evaluated values, so this tests the drawing exactly).
- With the pack off, `placeAt` still makes one pack of all drawn lines: no bends, the old drawing at every pitch.
- networkLines.ts#bandPoints: evaluates the knots at the fixed pitch into today's three numbers a point.
- Tests, ribbonSlots.test.ts: every shape's knots at the fixed pitch equal master's within 1e-4 (ribbonSlots.z15.json;
  stop at the first that doesn't). Shape 19's no-swing check reads the function at each pitch it draws at (8.8 m, 21.6 m
  for width 27, and z18's pitch, 2.05 m at the test's equator anchor), allowing 0.1 of a line width there
  (0.1 x pitch / BAND_SHARE) in place of 1 m; line 3's 3.09 m at 21.6 must pass. Shapes 14 and 20 at 8.8, 12.4, 21.4 and
  36 m: no jump over 0.05 m between pitches 0.1 m apart, each line on its own track or one pitch from its neighbours
  less 1e-3.
- Gate: segments on her day-506 save within +10% of master's count in the same run (unchanged).

**L3, T-6404: the record carries the function, bends in a table (70-100 min).** Still no visible change: the shader
evaluates it at the fixed pitch. Revised 12-13 for the four L3 gaps in Neon's check (notes/T-6238-check2.md), against
master with T-6403 landed (150a3cf93), then for the four gaps and the packing note of the T-6404 check
(notes/T-6404-check.md section 5). Its L2 note is done: lineBands.ts imports `FIT_UNITS` from bandConstants.ts.
- **The function as T-6403 stores it.** A knot's zoom-15 tangent (slot and metres, bandConstants.ts `KNOT`) is its value
  at the fixed pitch p0, and every bend is a hinge that is zero at p0 (`bendRun`: a positive contact acts above it, a
  negative one below its magnitude). So the value at p0 needs no bends; only a reader at another pitch reads the table.
  "Base and slope" below are that tangent.
- **The record: 8 Int16 a segment end, 16 a segment, each end's 8 together** (end 0, then end 1, so reading, writing,
  joining and comparing an end is one block of 8):
  - 0 slot at p0 (`BAND_UNIT`), 1 metres at p0 (`BAND_M_UNIT`): the end's mix of its knots A and B, exact because the
    tangent is linear;
  - 2 the weight t from A to B (1/32767);
  - 3 both bend counts in one number, countA x 128 + countB (each at most 127, so at most 16383: a knot of a 32-track
    walk has at most 31 bends of its own, and a walk step's ease mixes up to four samples' bends, two from each side's
    run in `sampleAt`, ribbonSlots.ts:714-715 and :857, so its flattened union is at most 124);
  - 4 and 5 A's bend start as a 32-bit index, low 16 bits then high (one Int16 overflows: NYC has about 145k segments,
    Japan 746k); B's bends follow A's in the table (start + countA), because the table is written knot by knot along
    each line, a walk step's union flattened with its weights into the deltas;
  - 6 the end's width loss (1/32767, as `bandAt` reads it today), from the knot's scalar width loss (`KNOT` slot 1);
    7 is 0 and unread. In L3 `BandProfile` holds only that scalar (it eases in 0-0.2, and `p0 = FIT_UNITS / kAtY(y)`
    varies with latitude, so two ramp pitches can't be derived from it without ribbonSlots). L4 makes 6 and 7 the
    width ramp's two pitches (0.01 m units), written from ribbonSlots' knots, and adds ribbonSlots.ts to its files.
  - On track strokes, 0 and 1 of each end's block are T-6137's tangent x and y (`writeTrackTangent`, raw /32767, no
    scale), 3 is 0 (no bends), and the rest 0.
  A point between A and B evaluates (1 - t) x A's bends + t x B's: a convex mix at every pitch, so no swing, and nothing
  is merged.
- **Integer attributes.** STROKE_VS reads the 16 as four `ivec4` (`vertexAttribIPointer`, `gl.SHORT`): end 0's two
  blocks, then end 1's. One decode, generated from the same constants as the TS evaluator (as `BAND_WIDTH_GLSL` is),
  scales 0-3 and 6 and rebuilds the start as `(hi << 16) | (lo & 0xFFFF)`. Today's normalised binds change:
  rendererStrokes.ts:240-245 (`vaoOf`), :647-648 (`bindAt`), strokeGather.ts:70-76 (constructor), and `BYTES`' band
  entry becomes 32.
- **Track tangents follow the attributes.** bandConstants.ts `TRACK_TANGENT_GLSL` (injected into STROKE_VS at
  rendererShaders.ts:197) reads `a_band.xz` / `a_band.yw` as normalised floats today; with `a_band` gone it reads the
  `.xy` of end 0's first `ivec4` and of end 1's first `ivec4`, as floats over 32767.0, or the shader doesn't compile and
  the Direction view loses its track tangents. `writeTrackTangent` writes those two numbers of each end's block, through
  the same offset constants. strokeWidth.test.ts's `a_band` stub (:49) becomes the four blocks.
- **The bend table: one arena per stroke set, which only grows between whole posts.** RG32F (contact pitch, slope
  change), 2048 texels a row; start s is texel (s mod 2048, s / 2048). Track strokes have no bends and no arena.
  - A line's strokes as built (networkLines.ts `bandPoints`, `windowPoints` -> trackStrokes.ts `add`, kept per line in
    network.ts) carry their own `bends` with starts counted from 0 within that line.
  - **Laying strokes end to end rebases.** strokePost.ts `put` (so `strokesOfPieces` and `StrokeSender.post`) appends a
    piece's bends at the set's arena end and adds that offset to both ends' starts of the segments it copies.
    lineAhead.ts `joinStrokes` does the same for its parts. These two are the only concatenations.
  - **A patch never moves a kept bend.** `StrokeSender` keeps the arena's end and room beside each set's segment room: a
    patch appends only the fresh pieces' bends after the end, posted as one more range, so kept segments keep their
    starts on the page and on the GPU. Bends of replaced segments stay unused until the next whole post. A patch whose
    bends don't fit the room is posted whole, as a patch whose segments don't fit is. A whole post lays the arena afresh
    (only bends a segment references, room an eighth more, at least 4096 bends) and bumps the set's bend generation.
    `planStrokes` takes the appended range only where it starts at the page's arena end, else returns null (the page
    asks for the whole state, as for any patch it can't place).
  - **The range and generation travel with the patch.** workers/clockPost.ts `netForPost` takes them from
    `sender.post`'s result beside `strokes`, `mode`, `ranges` and `moves` (:250-257) and puts them in the patch (:297);
    networkTypes.ts `NetPatch` (:341-366) gains them per kind (beside `modes`, `ranges`, `moves`); networkEval.ts
    `mergeNet` (:60) passes them to `planStrokes`.
  - **`?patch=check` compares what is drawn.** networkEval.ts `checkMergedStrokes` (:109-126) compares every `Strokes`
    field byte for byte against the worker's fresh `strokesOfPieces` build (clockPost.ts:261). After a patch the arena
    keeps unused bends and the band's starts differ from a fresh build's, so for `band` and `bends` it compares, per
    segment end, the block without its start and the bends the start references, by value (as `sameStroke` does);
    every other field stays byte for byte. Without this t4153-net (`?patch=check`) fails on every patch.
  - **The GPU follows the generation.** rendererStrokes.ts holds the table with `keepTexture`, writing only the appended
    rows on a patch. On a new generation, `slotted` lays the set out afresh (no `from` runs), since every kept
    segment's start moved. `slotted` can still hand back the same `StrokeVao` object then (its `reuse` path, :278-293,
    when the old buffers have room), so renderer.ts `setNetwork` sets `linesSame` false (:714) and `carryLod` (called at
    :739) returns null, dropping the set's simplified copies, when the bend generation changed: strokeLod.ts
    `patchSimplified` (:279) would otherwise copy old copies' bands with the old generation's starts.
  - **Subsets share, never copy.** strokeLod.ts's merged sets (`mergedArrays`, :211-213, takes `bends: s.bends`),
    lineAhead.ts `aheadStrokes` and its pick, and strokeGather.ts take segments of one set and keep its starts: they
    hold the source's `bends` by reference and draw with the source's table.
  - **The table lives on the set's `StrokeVao`** (`bendTex`, a `KeptTex` from `keepTexture`), not in `rnd.keptTex`, so no
    `TexName` is added (`"bends"` is already the trains' sample bends, rendererParts.ts:202). rendererDraw.ts
    `strokeDraws`' `stroke` binds `s0.bendTex`, the set it was asked to draw, not the picked VAO: `pickStrokes`
    (rendererStrokes.ts:466-508) may hand back a simplified copy's `band.vao` or a `StrokeGather`, which hold no table
    of their own and whose segments keep `s0`'s starts. `rnd.lines` and `rnd.aheadVao` each pass their own `s0`.
  - Bound to STROKE_VS on one texture unit (it uses 5 samplers today); the loop runs to the end's two counts.
- **Files and callers the table reaches:** networkTypes.ts `Strokes.bends` (Float32Array, line strokes only);
  bandConstants.ts `StrokeRead.bends`; trackStrokes.ts `build`, `repacked`, `pack` (in `pack`'s one buffer the Float32
  bends go before the Int16 band, so both stay aligned); rendererParts.ts `StrokeVao.bendTex`; rendererDraw.ts
  `strokeDraws` binds `s0.bendTex` each draw (above), and `strokeUniforms` sets the fixed pitch; renderer.ts `pickBand` passes the bends with the band into pick.ts `topSeg`
  (:133, :142, :160-172), which trackHover.ts reaches through `topSeg`; networkLines.ts `sameStroke` compares the bends
  each segment references by value, not by start (one line laid at two arena offsets is the same stroke).
- **Readers at the fixed pitch need no table.** `bandAt(b, segment, t, bends?)`: without bends it returns slot, width
  loss (slot 6) and metres at p0, exact since bends vanish there, so drawnJoins.ts, oneWayMarks.ts and the checks
  t1799-bands.mjs, t2222-band-sweep.mjs and t3157-look.mjs call it as today. With bends and a pitch it evaluates there
  (L4's readers). `BAND_UNIT`, `BAND_M_RANGE` and `BAND_M_UNIT` stay exported (t2222 imports the last two).
- bandConstants.ts: `BAND_STRIDE` 16, the record's scales, one evaluator (TS) and its GLSL twin generated from the same
  constants; `bandShiftAt` takes the evaluated metres; L1's readers evaluate at the fixed pitch. `joinBand`,
  `sameBands`, `bandDiffers` work on the per-end blocks.
- rendererShaders.ts STROKE_VS: the four `ivec4` replace `a_band` and `a_band_m`, plus the table sampler. It evaluates
  each segment end at `u_band_pitch` and mixes along.
- For L4: trains read the same functions. TRAIN_VS has one free texture unit, so the per-sample function and its bends
  share one texture there.
- trafficBands.ts#trafficBands: writes its `pick` through L1's writer at the fixed pitch.
- The Traffic view's metres to the middle: with `a_band_m` gone, record slot 1 is the metres at p0. One TS function
  feeds `sampleOnStroke` and trafficBands, and STROKE_VS's `tBand` branch uses its GLSL twin at the fixed pitch
  constant, never `u_band_pitch`.
- renderer.ts: `strokeLoc` (the hardcoded `a_band`/`a_band_m` list) and `strokeU` (adds `u_band_pitch`).
- pick.ts `widestShift`: one bound per array, worked out once when the array arrives (largest base; largest slope plus
  all of a knot's slope changes, read from `bends`) and independent of zoom. Never rescanned on zoom.
- Memory: track strokes carry the record too (`banded` is set for track strokes for T-6137's tangents), so the +20 B
  hits track segments as well; they add nothing to the table. The table is 8 B a bend, packed knots only, plus its room
  and the unused bends a patch leaves until the next whole post. perf_bench NYC measures the total. If the record is
  large, track strokes keep a 4-number tangent field of their own.
- Tests: bandConstants.test.ts, the TS evaluator against the GLSL twin's formula on a knot with 0, 1 and 3 bends, a
  point between two knots, a start over 65535, and `bandAt` without bends equal to the evaluator at p0;
  strokeWidth.test.ts's STROKE_VS slice covers the table loop; new strokePost.test.ts: a whole post rebases two lines'
  starts; a patch keeps the kept lines' starts, appends the fresh line's bends at the arena end, and `planStrokes`
  merges it; a patch past the room comes back whole with the generation bumped; `joinStrokes` rebases its parts.
  This test earns its place: a stale start draws a line at a wrong place only at other zooms, which nothing else
  catches until L4. bandConstants.test.ts also packs a count of 124 and reads it back, and writes and reads a track
  tangent through the new offsets. Stop rule: the record read at p0 (slot, metres, width loss) equals master's on every
  ribbonSlots.test.ts shape within one Int16 step; t4153-net's `?patch=check` stays clean on the day-506 save.

**L4, T-6238 (with T-6166): lines packed at the zoom in view (90-120 min).** This is the one she sees.
- bandConstants.ts: `pitchAt(zoom)` (BAND_SHARE x line px in view / px a ground metre), the one source for the shader
  uniform and the CPU readers.
- rendererDraw.ts#strokeUniforms: `u_band_pitch` = the pitch in view. STROKE_VS: the width ramps between the record's
  two pitches.
- pick.ts#topSeg, renderer.ts `bandReach`, trackHover (through topSeg), lineAhead: at the pitch in view.
- Trains: networkLines.ts#makeSamples writes the function per sample as a new sample field, two texels a sample, in a
  texture on TRAIN_VS's one free vertex unit (it binds 15 of WebGL2's minimum 16; unit 12 per the check, to confirm
  against `bindTrainTextures`). The 2-float `sampleBand` stays in `u_lane_tex` for the Traffic view.
  The new field goes into clockPost.ts `SAME_FIELDS`/`BY_REFERENCE`/`SAMPLE_TABLES`, network.ts (cache tables and
  buffers) and rendererTrains.ts (`trainSrc`, the slot `from` list). TRAIN_VS `shiftAt`, networkEval.ts#pointAt
  (train picks), renderer.ts `trainU` (`u_band_pitch`), rendererDraw.ts#trainsPass margin.
  checks/t3264-overlaps.mjs reads `sampleBand` at stride 2: unchanged if `sampleBand` keeps its shape, else updated.
- Chevrons: oneWayMarks.ts#trainChevrons, its VS and uniforms (`u_band_pitch`); `CHEVRON_STRIDE` (13, shared with
  track chevrons) grows, so networkMarks.ts (indexes `+5`) and oneWayMarks.test.ts (`+4`, `+5`, `+11`) read through
  named offsets.
- Traffic view: stays at the fixed pitch (riders' widths don't follow a line's pitch), as the design says:
  `u_band_pitch` is the pitch in view only in the Line view.
- strokeWidth.test.ts: its STROKE_VS slice covers the width ramp.
- Real walk steps (a line joins or leaves, the order changes): the middle moves on the slot's S weight with the rest of
  the function, retiring T-6147's own middle window there, so the mix is one weight at every pitch (T-6403-design2.md;
  moved here from L2 so L2 keeps "nothing changes at zoom 15").
- If this runs over: trains and chevrons as L4b, landed right after L4a, before 8800 restarts. Between the two, trains
  would sit off their bands at mid zoom.
- trainworld/docs/ui-map.md side-by-side paragraph: packs follow the zoom in view (the "a pitch each at zoom 15" text).
  trainworld/DECISIONS.md, map look: T-6147's zoom-15 fit retired for the pack path, and why the function is stored.

## Readers, from a search (one owner after: the record, written by trackStrokes.ts#add from ribbonSlots' knots, read through bandConstants)
- Writers: trackStrokes.ts:128-136, :204; networkLines.ts:379-497; ribbonSlots.ts:623-635.
- By stride: bandConstants.ts:189-192; pick.ts:135, :155-200; drawnJoins.ts:16, :25; oneWayMarks.ts:69, :83-84;
  trafficBands.ts:97, :143, :160, :206; strokeLod.ts:12-13, :244; networkLines.ts:603-604, :651-653.
- Copiers: lineAhead.ts:73-237; strokeLod.ts:220, :295; strokePost.ts:24; strokeGather.ts:70-131; rendererStrokes.ts:201-255, :382-393, :647-648.
  From L3 the two concatenations (strokePost.ts `put`, lineAhead.ts `joinStrokes`) append bends and rebase starts; the
  rest share the source's bends by reference.
- From L3, the bends: networkTypes.ts `Strokes` (:71-109); bandConstants.ts `StrokeRead` (:251), `bandAt` (:58);
  trackStrokes.ts `build`, `repacked` (:210), `pack`; rendererParts.ts `StrokeVao` (:181); rendererDraw.ts `strokeDraws`;
  renderer.ts `pickBand` (:235-237); pick.ts :133, :142, :160-172; trackHover.ts :240-242; networkLines.ts `sameStroke`
  (:598-604); integer binds rendererStrokes.ts:240-245, :647-648, strokeGather.ts:70-76; track tangents
  bandConstants.ts:75-84 (`writeTrackTangent`, `TRACK_TANGENT_GLSL`), trackStrokes.ts:143-151, rendererShaders.ts:197;
  the patch's bend range and generation clockPost.ts:250-257, :297, networkTypes.ts:341-366 `NetPatch`, networkEval.ts:60
  `mergeNet`, :109-126 `checkMergedStrokes` (fresh build at clockPost.ts:261); simplified copies renderer.ts:714
  (`linesSame`), :739 (`carryLod`), rendererStrokes.ts:683 `carryLod`, :278-293 `slotted`'s reuse, strokeLod.ts:211-213
  `mergedArrays`, :279 `patchSimplified`; the drawn VAO rendererStrokes.ts:466-508 `pickStrokes`, rendererDraw.ts:229-236
  (`stroke` in `strokeDraws`); `TexName` rendererParts.ts:202 (unchanged: the table is not a named texture).
- Shaders: rendererShaders.ts:195-196, :446-448 (STROKE_VS), :1373-1553 (TRAIN_VS `shiftAt`); oneWayMarks.ts:424, :468.
- The pitch: lineBands.ts:30-31, :1127, :1221; ribbonSlots.ts:37-39, :298, :315; rendererDraw.ts:167, :970; renderer.ts:246; pick.ts:474.
- Trains: networkLines.ts:962, :1276, :1308; rendererTrains.ts:147; networkEval.ts:369-371; pick.ts:484.
- Checks, tests: t2222-band-sweep.mjs:31-61, t1799-bands.mjs:36, t3157-look.mjs:66; bandConstants.test.ts:52, :130-162;
  lineAhead.test.ts:16; strokeWidth.test.ts:49-50, :250-252; ribbonSlots.test.ts:58-59, :499, :644.

## Deletes
- L2: the stack merge in `placeAt`, `RibbonRead.pitch`, and lineBands.ts's `FIT_UNITS` (it moves); in the tree,
  `reduceBends` and the two fixed bend slots of `KNOT` (knotBand's two-slot loop reads the knot's count instead).
- L3: the `a_band_m` attribute, `a_band` and its normalised `gl.SHORT` binds (the four `ivec4` replace them), and the
  record's two-ends-interleaved layout. The width loss stays, one number an end (slot 6), until L4's ramps.
- L4: the lineBands.ts comment "until the pitch in view reaches the shaders (T-6166)", and docs text giving the pack's
  pitch at zoom 15.
- Not here (after her word on the published build): `PACK_LINES`, `fitGroups`, `FIT_ZOOM`, `DepPool.grp`, the old path.

## What the player will see
On 8800 and dev builds, from L4: where tracks beside each other part, a group of lines keeps its full width at every
zoom. Each line moves back onto its own track only once there is room for it at the zoom you are looking at. Zooming in,
a group opens up smoothly; zooming out, it closes up, with no thin stretch and no jog where the tracks cross the old
zoom-15 gap. A line joining a group lands right beside it at every zoom (T-6166), as long as its track comes within the
70 m hold. A line moving from alone to a band narrows gradually as its neighbour closes in. L1-L3 change nothing on
screen. The published game is unchanged until she turns the packing on. Changelog: none while it is behind the switch.

## Edit time and derived state
- **Edit time:** merge events are O(n^2) per place (n up to 32) against today's O(n) stack, cached per place per call
  (`places`) as now: no whole-world scan, no new per-edit pass. Zoom costs no CPU work (shaders loop over two knots'
  bends a vertex, n-1 at most each; strokeCache already redraws on zoom). Knots can rise on splays: L2 gate, segments
  on her day-506 save within +10% of master's count in the same run.
- **Memory:** +20 B a segment (16 Int16 against 6), about +2.9 MB CPU and GPU each on NYC, plus the bend table (8 B a
  bend, packed knots only; not yet measured) and a train texture.
  perf_bench NYC in L3 and L4 (orchestrator's builder).
- **Derived state:** none new. The function comes from the tracks' places where the knots do now; `?patch=check` and
  t4153-net cover it. Ground metres throughout (`kAtY`), so `shiftKept` stays valid. t4153-net builds in production
  mode (pack off); the pack-on kept-versus-whole check is ribbonSlots.test.ts's `check`.

## Production files
- L1: `trainworld/app/src/map/bandConstants.ts#sampleOnStroke`, `pick.ts#topSeg`, `drawnJoins.ts#drawnEnd`,
  `oneWayMarks.ts#trainChevrons`, `trafficBands.ts#trafficBands`, `strokeLod.ts#bandDiffers#fillMerged`,
  `networkLines.ts#sameStroke`, `trackStrokes.ts#add`, `drawnJoins.ts#*`, `bandConstants.test.ts#*`, `lineAhead.test.ts#*`,
  `trainworld/checks/t2222-band-sweep.mjs`, `trainworld/checks/t1799-bands.mjs`, `trainworld/checks/t3157-look.mjs`
- L2: `ribbonSlots.ts#placeAt#valAt#easeChain#sweepKnots#sampleAt#reduceBends#offset#lineSlots#pieceOf#turned`,
  `bandConstants.ts#KNOT#knotBand#bendRun#bandKnots`, `networkLines.ts#bandPoints`, `lineBands.ts#lineBands#bands`,
  `ribbonSlots.test.ts#*`
- L3: `bandConstants.ts#*`, `networkTypes.ts#Strokes`, `networkLines.ts#bandPoints#windowPoints#sameStroke`,
  `trackStrokes.ts#add#pack#build#repacked`, `rendererShaders.ts#STROKE_VS`, `rendererDraw.ts#strokeUniforms#strokeDraws`,
  `rendererStrokes.ts#vaoOf#bindAt#slotted#BYTES` (and its table upload), `rendererParts.ts#StrokeVao`,
  `strokeGather.ts#constructor`, `strokeLod.ts#fillMerged#mergedArrays`, `strokePost.ts#*`,
  `lineAhead.ts#joinStrokes#aheadStrokes`, `trafficBands.ts#trafficBands`,
  `renderer.ts#strokeLoc#strokeU#pickBand#setNetwork`, `rendererStrokes.ts#carryLod`, `pick.ts#topSeg#widestShift`,
  `trackHover.ts` (the `topSeg` call), `networkTypes.ts#NetPatch`, `networkEval.ts#mergeNet#checkMergedStrokes`,
  `trainworld/app/src/workers/clockPost.ts#netForPost`, `bandConstants.test.ts#*`, `strokeWidth.test.ts#*`,
  `strokePost.test.ts#*` (new)
- L4: `bandConstants.ts#*`, `rendererDraw.ts#strokeUniforms#trainsPass`, `rendererShaders.ts#STROKE_VS#TRAIN_VS`,
  `pick.ts#topSeg`, `renderer.ts#bandReach#trainU`, `networkLines.ts#makeSamples`, `rendererTrains.ts#trainSrc`,
  `networkEval.ts#pointAt`, `network.ts#*` (sample tables), `trainworld/app/src/workers/clockPost.ts#SAME_FIELDS`,
  `oneWayMarks.ts#trainChevrons#CHEVRON_STRIDE`, `networkMarks.ts` (chevron offsets), `oneWayMarks.test.ts#*`,
  `strokeWidth.test.ts#*`, `trainworld/checks/t3264-overlaps.mjs` (if `sampleBand` changes shape), `lineBands.ts`
  (comment), `trainworld/docs/ui-map.md`, `trainworld/DECISIONS.md`

## Done commands and tests (each landing)
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`, then `src/map/bandConstants.test.ts`,
  `src/map/strokeWidth.test.ts`, `src/map/lineAhead.test.ts`, `src/map/corridors.test.ts`; `npm run check --prefix trainworld/app`.
- `node trainworld/checks/t4153-net.mjs 2 12 artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save --traffic`.
- `node trainworld/checks/t2222-band-sweep.mjs http://localhost:<port>/ --line`: joined-segment jumps not above master's
  in the same run (master's last figures: 108 real save, 71 Tokyo).
- `node trainworld/checks/gates.mjs --change refactor` (L1-L3), `--change fix` (L4). Budget: App logic. L3 and L4 also
  ask the orchestrator for one perf_bench NYC.
- Fixtures: ribbonSlots.test.ts shapes 14 (one line a track, 18 m apart), 19 (Times Sq north, from her day-506 save)
  and 20 (a splay inside one walk). L4 adds shape 21, "Secaucus parting": two doubles with two lines each, 15 m apart,
  splaying to 45 m over 300 m and back, shaped on her day-511 save (piece ids from a dump at the spot in constrict-2).
  Assert: at pitches 8.8, 21.4 and 36 m (z15.5, z14, z13), the outer bands' span never falls below the lesser of
  "4 pitches" and "the tracks' span plus 2 pitches", less 0.1 m. On master's z15 pack this must fail at 21.4 and
  36 m; if it doesn't, stop and report.
- L4 sheet: her day-511 save on the tree's dev server (pack on), the stretch in constrict-2 at z12, 13, 14 and 15.5,
  before and after, as `artifacts/trainworld/review/t6238-secaucus.png`. Plus Times Sq at z14/15.5/17 and LIRR N at
  z14/15/16 (T-6166).

## Estimate
- Similar: T-6169 47 min (+344/-169); T-6077 34 + 52 + 23 min (+861/-509); T-6163 19 + 6 + 26 min (+98/-39); T-6181 19 min.
  Actuals so far (agent-tokens.jsonl, landings.jsonl): L1, T-6402, 11.8 min on Astra (+108/-84) against 40-60 estimated;
  L2's first build, T-6403, 17.1 min (its builder) plus a 3.5 min rerun.
- L2 25-40 min left (two rules, no reduction, the tests). L3 70-100 (the record as planned, plus the bend table, its
  copiers and one sampler, the patch's bend range through the worker, the value compare in `?patch=check`, and the
  generation drop of simplified copies). L4 90-120 (or L4a 60-80 plus L4b 40-60), now with the walk-step middle on one weight.
  About 3-4 h left. Builder: Astra. L2 is where a wrong call stays quiet (what a knot mixes, knot thinning), so its
  review compares against master's knots at the fixed pitch and reads shape 19 at three pitches.

Ask Anita: none now. When L4 is on 8800 and she has looked: does the packing go on in the published game? Until then the
published build keeps T-6147's zoom-15 fit, and with it the same thinning.

VERDICT: simplest. The line's place as one stored function of the pitch, evaluated where it is drawn. It is the design
already reviewed (notes/T-6163-design.md, -check.md); this plan only cuts its landings 3 and 4 smaller and merges
T-6166 into it.
