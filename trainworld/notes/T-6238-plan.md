# T-6238 plan: a bundle keeps its width at every zoom where its tracks part (with T-6166)

**Mid-build call (orchestrator 9, 12-13 09:45, notes/T-6403-diag.md):** where L2 (and L3, L4) reduce bends, "the two nearest merge into one" becomes: merge the two nearest by contact pitch whose slope changes have the same sign, on either side of the fit; never merge opposite signs. A pair across the fit keeps the merged bend on the side of the larger change, so the fit tangent stays within 1e-4 of master. With no like-signed pair left, fold in the bend that moves the offset least over the z12-z18 pitches. The ribbonSlots test's width-27 m read uses the function at pitch 21.6 (27 x 0.8), not the 8.8 m tangent. The no-swing expectation at shape 19 stays as it is.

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
  give the same places packed or apart, so the offset has no jump at any zoom. Record per segment end, as the design
  fixes it: base, slope, two bends (pitch, slope change), and the two pitches its width ramps between (alone to band, so
  nothing pops on zoom). 8 Int16 an end, 16 a segment.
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

**L2, new task: each knot holds a line's place as a function of the pitch, read at the z15 pitch (70-90 min).** No visible
change: `Strokes.band` keeps today's 6 numbers, written from the function at the z15 pitch.
- ribbonSlots.ts#placeAt: merge events in pitch, replacing the stack. For two adjacent pools the merge pitch is
  2 x (mean difference) / (lines in both). Take the smallest, merge, and redo its neighbours, until none is left (at most
  32 tracks). A merge whose tracks would span more than SPAN_M doesn't happen. Each member gets its function.
- ribbonSlots.ts#valAt, `Val`, `Piece`, `pieceOf`, `turned`, `easeChain` (`same`, `put`, the pack-move step), `sweepKnots`
  (a step mixes the two sides' functions with its one S weight; where the mix has more than two bends, the two nearest
  merge into one), the knot rows and `KNOT`, and the knot thinning (`M_STEP`): drop a knot only where its place at three
  pitches (z12, z14, z15) is within 0.1 m of the line between its neighbours.
- lineBands.ts: `FIT_UNITS` moves to bandConstants.ts as the one fixed pitch, read by L2's writer and the Traffic view;
  `ribbon.pitch` goes. With the pack off, `placeAt` still makes one pack of all drawn lines: its function has no bends,
  so the old drawing comes back at every pitch.
- networkLines.ts#bandPoints: evaluates the knots at the fixed pitch into today's three numbers a point.
- Tests, ribbonSlots.test.ts: every shape's knots at the fixed pitch equal master's within 1e-4 (stop at the first
  that doesn't, and report). Shapes 14 and 20 at pitches 8.8, 12.4, 21.4 and 36 m: no line moves more than 0.05 m
  between two pitches 0.1 m apart (no jumps). Each line is on its own track, or at least one pitch from its neighbours
  less 1e-3.

**L3, new task: the record carries the function (70-90 min).** Still no visible change: the shader evaluates it at the
fixed pitch.
- bandConstants.ts: `BAND_STRIDE` 16, the record's scales, one evaluator (TS) and its GLSL twin generated from the same
  constants (as `BAND_WIDTH_GLSL` is); `bandShiftAt` takes the evaluated metres; L1's readers evaluate at the fixed pitch.
- networkLines.ts#bandPoints#windowPoints carry the function per point. trackStrokes.ts#add#pack quantize it.
- rendererShaders.ts STROKE_VS: four vec4 attributes replace `a_band` and `a_band_m` (14 of 16). It evaluates at each
  segment end at `u_band_pitch` and mixes along. rendererDraw.ts#strokeUniforms sets the fixed pitch.
  rendererStrokes.ts#vaoOf#bindAt and the strokeGather.ts constructor bind them.
- trafficBands.ts#trafficBands: writes its `pick` through L1's writer at the fixed pitch.
- The Traffic view's metres to the middle: with `a_band_m` gone, the evaluator gives them at the fixed pitch p0 as the
  value there less its slope times p0. One TS function feeds `sampleOnStroke` and trafficBands, and STROKE_VS's `tBand`
  branch uses its GLSL twin at the fixed pitch constant, never `u_band_pitch`.
- renderer.ts: `strokeLoc` (the hardcoded `a_band`/`a_band_m` list) and `strokeU` (adds `u_band_pitch`).
- pick.ts `widestShift`: stays one bound per array, worked out once and independent of zoom (largest base; largest
  slope plus both bends' slope changes). Never rescanned on zoom.
- Memory: track strokes carry the record too (`banded` is set for track strokes for T-6137's tangents), so the +20 B
  hits track segments as well. perf_bench NYC measures the total. If it is large, track strokes keep a 4-number
  tangent field of their own.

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
- If this runs over: trains and chevrons as L4b, landed right after L4a, before 8800 restarts. Between the two, trains
  would sit off their bands at mid zoom.
- trainworld/docs/ui-map.md side-by-side paragraph: packs follow the zoom in view (the "a pitch each at zoom 15" text).
  trainworld/DECISIONS.md, map look: T-6147's zoom-15 fit retired for the pack path, and why the function is stored.

## Readers, from a search (one owner after: the record, written by trackStrokes.ts#add from ribbonSlots' knots, read through bandConstants)
- Writers: trackStrokes.ts:128-136, :204; networkLines.ts:379-497; ribbonSlots.ts:623-635.
- By stride: bandConstants.ts:189-192; pick.ts:135, :155-200; drawnJoins.ts:16, :25; oneWayMarks.ts:69, :83-84;
  trafficBands.ts:97, :143, :160, :206; strokeLod.ts:12-13, :244; networkLines.ts:603-604, :651-653.
- Copiers: lineAhead.ts:73-237; strokeLod.ts:220, :295; strokePost.ts:24; strokeGather.ts:70-131; rendererStrokes.ts:201-255, :382-393, :647-648.
- Shaders: rendererShaders.ts:195-196, :446-448 (STROKE_VS), :1373-1553 (TRAIN_VS `shiftAt`); oneWayMarks.ts:424, :468.
- The pitch: lineBands.ts:30-31, :1127, :1221; ribbonSlots.ts:37-39, :298, :315; rendererDraw.ts:167, :970; renderer.ts:246; pick.ts:474.
- Trains: networkLines.ts:962, :1276, :1308; rendererTrains.ts:147; networkEval.ts:369-371; pick.ts:484.
- Checks, tests: t2222-band-sweep.mjs:31-61, t1799-bands.mjs:36, t3157-look.mjs:66; bandConstants.test.ts:52, :130-162;
  lineAhead.test.ts:16; strokeWidth.test.ts:49-50, :250-252; ribbonSlots.test.ts:58-59, :499, :644.

## Deletes
- L2: the stack merge in `placeAt`, `RibbonRead.pitch`, and lineBands.ts's `FIT_UNITS` (it moves).
- L3: the `a_band_m` attribute and the separate slot and metres fields of the record.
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
  (`places`) as now: no whole-world scan, no new per-edit pass. Zoom costs no CPU work (shaders evaluate two bends a
  vertex; strokeCache already redraws on zoom). Knots can rise on splays: L2 gate, segments on her day-506 save within
  +10% of master's count in the same run.
- **Memory:** +20 B a segment (16 Int16 against 6), about +2.9 MB CPU and GPU each on NYC, plus a train texture.
  perf_bench NYC in L3 and L4 (orchestrator's builder).
- **Derived state:** none new. The function comes from the tracks' places where the knots do now; `?patch=check` and
  t4153-net cover it. Ground metres throughout (`kAtY`), so `shiftKept` stays valid. t4153-net builds in production
  mode (pack off); the pack-on kept-versus-whole check is ribbonSlots.test.ts's `check`.

## Production files
- L1: `trainworld/app/src/map/bandConstants.ts#sampleOnStroke`, `pick.ts#topSeg`, `drawnJoins.ts#drawnEnd`,
  `oneWayMarks.ts#trainChevrons`, `trafficBands.ts#trafficBands`, `strokeLod.ts#bandDiffers#fillMerged`,
  `networkLines.ts#sameStroke`, `trackStrokes.ts#add`, `drawnJoins.ts#*`, `bandConstants.test.ts#*`, `lineAhead.test.ts#*`,
  `trainworld/checks/t2222-band-sweep.mjs`, `trainworld/checks/t1799-bands.mjs`, `trainworld/checks/t3157-look.mjs`
- L2: `ribbonSlots.ts#placeAt#valAt#easeChain#sweepKnots#lineSlots#pieceOf#turned`, `ribbonSlots.test.ts#*`,
  `lineBands.ts#lineBands#bands`, `bandConstants.ts#*`, `networkLines.ts#bandPoints`
- L3: `bandConstants.ts#*`, `networkLines.ts#bandPoints#windowPoints`, `trackStrokes.ts#add#pack`,
  `rendererShaders.ts#STROKE_VS`, `rendererDraw.ts#strokeUniforms`, `rendererStrokes.ts#vaoOf#bindAt`,
  `strokeGather.ts#constructor`, `trafficBands.ts#trafficBands`, `renderer.ts#strokeLoc#strokeU`, `pick.ts#topSeg`,
  `bandConstants.test.ts#*`, `strokeWidth.test.ts#*`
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
- L1 40-60 min, L2 70-90, L3 70-90, L4 90-120 (or L4a 60-80 plus L4b 40-60): about 4.5-6 h in all (the design said 4-5 h
  for its landings 3 and 4). Builder: Astra. L2 is where a wrong call stays quiet (mixing functions at a step, knot
  thinning), so its review compares against master's knots at the fixed pitch.

Ask Anita: none now. When L4 is on 8800 and she has looked: does the packing go on in the published game? Until then the
published build keeps T-6147's zoom-15 fit, and with it the same thinning.

VERDICT: simplest. The line's place as one stored function of the pitch, evaluated where it is drawn. It is the design
already reviewed (notes/T-6163-design.md, -check.md); this plan only cuts its landings 3 and 4 smaller and merges
T-6166 into it.
