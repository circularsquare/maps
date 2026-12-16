# T-6176 plan: two lines side by side look wider than one line

**Call made mid-build, 12-16 06:30 (orchestrator, answering t6176b's question 1):** Yes: the I5 drawn-gap banner at opening on day 506 is on master already (243 places, worst line 46 at 4.32 px), not yours. Treat it as known for both sheet runs and report its numbers before and after; any change in them, or any other failure, stays fatal. Question: "T-6176 before any renderer edits the day-506 baseline screenshot probe closes with RED INVARIANT BANNER I5 drawn gap since opening, 243 places worst line 46 4.32 px pieces 1887 -> 678. May I treat that existing opening banner as known for both sheet runs and continue with plan tests, reporting any change? I would keep all other failures fatal."

**Call made mid-build, 12-16 06:35 (orchestrator, to t6176b):** The failing assertion is in your own new fixture (it set the first segment's end instead of the second's), so fix it and keep going: rerun the named tests, finish the screenshot sheet (a lone line, a pair, three, on NYC and a high-speed pair, at map size, with the known day-506 I5 numbers before and after), and add the changelog item. Stop and ask only before changing an existing test's expected result, loosening or skipping a check, or changing a rule.

Written 12-16 against master f407adb31, read only. Nothing here was run. Paths are under `trainworld/app/src/map/`
unless they say otherwise. Her words: a pair "should be at least 100%. maybe 110%.ish", "for every bundle of 2", "3+
43% like current"; then "i wanted three lines to look unchanged and two to look thicker!"

## Simplest model and invariant
- **Invariant: a bundle's span depends only on how many lines are in it at the zoom in view (n), decided in one place,
  bandConstants.ts: n = 1 a lone line, n >= 3 n slots as today, n = 2 at least 1.1 lone lines of each band's own kind.
  A pair's extra goes on its outer edges only, so no slot, pitch, train or one-way arrow moves.**
- Today a pair is 2 x `BAND_SHARE` (0.8) line widths less one gap, whatever the kind; a lone line is 1.24 x its kind's
  multiple x W plus the double's 4 m. So high-speed pairs far out (multiple 1.25-1.4) and every pair at z15 (where 4 m
  is 2.2 px) come out at 86-99% of a lone line (notes/T-6164-weight-diagnosis.md). Plain pairs far out are 110-121%.
- Per band in a pair: extra = max(0, 0.55 x its lone width - its outer half-span today), where its lone width is what
  the same stroke draws alone (W x wmul x lineK + lfm x G) and its outer half-span is `BAND_SHARE` x W - gap/2. A pair
  of one kind then spans exactly 1.1 lone lines where it was under, and stays as it is where it was over. A mixed pair
  (high speed beside plain) widens each band by what its own kind lacks.
- **n at the zoom in view.** On 8800 (`PACK_LINES`) ribbons regroup with zoom, so the count at one zoom is not enough.
  Each line already stores, per merge of its pool, a hinge (`Bend`: contact pitch `at`, `|delta|` = half the other
  pool's size; ribbonSlots.ts `placeAt`). So n(pitch) = n at the fit pitch (z15) + for each hinge above the fit,
  2|delta| x merged share, - for each hinge below it, 2|delta| x (1 - merged share), where the merged share is the ramp
  `widthRamp` already uses (rampStart(contact) to contact). n then eases 1 -> 2 exactly as the band narrows, and 2 -> 3
  as a third line narrows in, so the extra fades in and out with no step and no overlap. Merges below the closest
  zoom's pitch have no hinge and are in the fit count; unpacked builds have no hinges, n is the fixed ribbon's count.
- Pairness = clamp(1 - |n - 2|, 0, 1). Outward = clamp(slot / (`BAND_SHARE` / 2), -1, 1): a band crossing its
  ribbon's middle in an ease moves its extra across smoothly instead of jumping.

**Why nothing simpler works**
- Raising `BAND_SHARE`: widens three and more (her "unchanged") and moves every slot reader and the fit.
- A wider pitch for pairs only: the packing (contacts, hinges), trains, chevrons, picking, I5 joins and `fitGroups` all
  read one pitch, and slots jump when a third line joins. That is the old tree (below): 19 files, train curve texels
  doubled, and it changed three-line widths on her first sheet.
- Telling a pair from its slot (|slot| = 0.4): the inner two of four sit there too. So the count is stored.
- The count at z15 only: a pair at z15 that is three at z11 would widen a triple far out.
- One constant extra for every kind: enough for high speed far out (lone 1.55-1.74 W) pushes plain pairs to about
  150%. The max(0, ...) per band is the same one formula for all kinds.

## Places that change
- **bandConstants.ts**
  - `KNOT` 8 -> 9: the new last field is n at the fit pitch. Doc comment on `KNOT` and `BandProfile` updated.
  - `BAND_STRIDE` = AXES + 4: n at the start and at the end, fixed point, after the two across codes. `BAND_ATTRS`
    `a_across` becomes four shorts (across x, y; count z, w): an attr entry gets a size. No new vertex attribute.
  - `bendWriter`: writes each end's n, between two knots mixed by place as contact is. Strokes with no knots keep 0
    (alone).
  - `copyAcross`, `sameBands`, `bandDiffers`: copy and compare the two counts with the across codes.
  - New `pairExtra(lonePx, linePx, gapPx, n)` and its GLSL twin beside `BAND_WIDTH_GLSL`: the rule above, the one place
    a bundle's span is decided. `bandWidth`'s and `BAND_SHARE`'s comments say what they are now (a slot, not "a band's
    width as a share of a line's": a lone line is 1.24 since T-5733).
  - `bandGLSL` `bandEnd` and CPU `bandAt`: also return the count's change at this pitch from the hinges (the loop is
    already there; one ramp and one add per hinge). `bandConstants.test.ts` checks CPU and GLSL agree, as it does now.
- **ribbonSlots.ts**
  - `context` `placeAt` `snapshot`: each value gets `n`, its pool's size there (`b - a`); `valAt`'s lone default n 1.
  - `Tangent` gets `n`; `pieceOf` carries it; `sweepKnots` mixes it into `curve.n` beside `curve.v`, counts it in the
    `moves` test (unpacked) and in the knot-drop line test beside contact; `lineSlots` writes it to the new knot field.
- **strokeGather.ts** `bindBands`: the across pointer takes the entry's size.
- **rendererShaders.ts** `STROKE_VS`, Line view band colour (lm 0, not Traffic, not blueprint line): n = the end's
  stored count plus `bandEnd`'s change, mixed along; extra = `pairExtra` x pairness x bandOn; `w` grows by extra x
  |outward| in both the casing and colour passes; the offset adds axis x outward x extra / 2, inside the station-box
  scale the slot shift already takes. Nothing else in the shader changes.
- Tests: `bandConstants.test.ts` (stride, knot, CPU/GLSL count), `strokeWidth.test.ts` (new: for z10-15 in 0.1 steps,
  plain, high speed, tram: a same-kind pair spans >= 1.1 lone lines and never less than today; three spans exactly
  today's), `ribbonSlots.test.ts` (n of a pair, a triple, and a pair that becomes three as the pitch grows).
- Docs: docs/ui-map.md "Lines sharing track side by side" (the pair rule, its numbers); DECISIONS.md map section: the
  extra is drawn outward, so a train and a one-way arrow sit up to 0.7 px inside the middle of a widened band.

## Readers, from a search (owner in brackets)
- **Band record layout** [bandConstants.ts]: bandConstants.ts:65-70, 85-91, 111, 129-141, 154, 176, 226, 235, 241,
  250, 307-311, 328-341; strokeGather.ts:9-18, 105-106, 130, 139, 141; rendererStrokes.ts:215, 252, 259-260, 387, 398,
  652; lineAhead.ts:73, 83, 209, 219, 227, 249; strokePost.ts:24, 65; strokeLod.ts:123, 158, 235, 279;
  trackStrokes.ts:79, 131-138, 178, 196, 209, 217; trafficBands.ts:159-161, 202; networkLines.ts:584, 632;
  networkEval.ts:116; renderer.ts:413; rendererShaders.ts:484; strokeWidth.test.ts:48. All but the named functions
  read `BAND_STRIDE` and follow it; trafficBands' pick record has no knots, so its counts stay 0 (Traffic draws none).
- **Knot layout** [bandConstants.ts; written by ribbonSlots.ts `lineSlots`]: bandConstants.ts:199, 210-211, 347, 368,
  401-403, 469-477; networkLines.ts:393-409, 446-447, 476-477; ribbonSlots.ts:683-695; bandConstants.test.ts:46,
  70-71; ribbonSlots.test.ts:90, 529; strokePost.test.ts:11. All index by `KNOT`.
- **Hinges, now also read for the count** [ribbonSlots.ts `placeAt`]: bandConstants.ts:143-150 (`visitBends`), 153-169
  (`bandAt`, `addHinge`), 172-188 (`bandBounds`), 269-285 (`bandEnd`), 394-404 (`knotBand`); ribbonSlots.ts:740-744.
- **Slot centres, unchanged** [bandConstants.ts `slotShift`]: trains rendererShaders.ts:1395 and bandConstants.ts:537;
  networkEval.ts:374-375, 392; drawnJoins.ts:36-37; pick.ts:159-161, 190-193 (picks by slot and slop, no band width);
  oneWayMarks.ts:82, 450-451, 467; renderer.ts:247; ribbonSlots.ts:331 (`FIT_UNITS`), 347.
- **Band colour width** [bandConstants.ts `bandWidth`, `pairExtra`]: rendererShaders.ts:378-387, 416, 420-422, 463-466
  (`v_aa`, which also keeps the stripe off bands, :578), 491-495; oneWayMarks.ts:451 (arrow size, left as is).

## Deletes
- The old tree `.tw-trees/t6176` (base eeb05f0e6, 553 commits behind, WIP commit f3a46aae6 plus 16 uncommitted
  files): removed with `checks/agent-tree.mjs` once this lands. None of it is kept. It widens the slot pitch per kind
  (`slotScale`, `drawnBand`, a third-contact pitch hold, four curve texels per train sample), which this plan avoids, and
  it carries T-6592's island-width work (`F_FOLDED`) and the pale-fill removal (DECISIONS 12-14), which are not this
  task. Kept from it only its five NYC test points (artifacts/trainworld/scratch/t6176/points.json) and its "today"
  measurements. If T-6592 wants its island approach, save `git -C .tw-trees/t6176 diff eeb05f0e6` to notes first.
- notes/T-6176.md (the 12-11 stripe landing): rewritten as this task's result.
- artifacts/trainworld/scratch/t6176/ shots and probe output, once the new sheet is made.

## What the player will see
In the Line view, two lines side by side are now at least 10% wider than one line of their kind at every zoom. A lone
line, three or more lines, tram pairs, the Traffic view and planned (blueprint) lines are unchanged from today. Plain
pairs far out, already wider than that, are unchanged from today. Widths below are the colour edges as the code places
them, CSS px at NYC, Line view (the smoothed band edges read about 0.25 px narrower):

| zoom | lone high speed | high-speed pair, today -> after | lone plain | plain pair, today -> after |
|---|---|---|---|---|
| 10.5 | 5.0 | 4.6 (91%) -> 5.5 (110%) | 3.9 | unchanged from today (116%) |
| 11 | 6.0 | 5.6 (93%) -> 6.5 (110%) | 4.8 | unchanged from today (116%) |
| 13 | 8.3 | unchanged from today (111%) | 8.3 | unchanged from today (111%) |
| 15 | 12.8 | 12.7 (99%) -> 14.1 (110%) | 12.8 | 12.7 (99%) -> 14.1 (110%) |

On 8800, where ribbons regroup with zoom, a pair's extra fades in as the two lines close up and out as a third line
closes in. A train or one-way arrow on a widened band sits up to 0.7 px inside its middle.

**Not asked for** (out of the build, one question each)
- Plain pairs far out are 116% and tram pairs about 160% of a lone line today; should they come down to 110% too?
- Two planned (blueprint) lines side by side keep today's width; should they widen like built ones?

## Edit time
- Per edit: ribbonSlots carries one more number per value, piece and knot (no new loop); band records grow from 18 to 20
  shorts per line stroke (about 11% more band bytes to upload). Nothing new is walked.
- Per frame: the stroke shader's hinge loop, already run, adds one ramp and one add per hinge; one wider attribute
  fetch. No new pass or draw.

## Derived state
- The count is worked out with the slots from the same pools on every rebuild and stored beside them in the knots and
  band records, like contact. What must stay in sync: wherever the band record is copied, joined or compared, the two
  counts go with the across codes (`copyAcross`, `sameBands`, `bandDiffers`; everything else copies whole records).

## Production files
- app/src/map/bandConstants.ts#KNOT#BAND_STRIDE#BAND_ATTRS#copyAcross#sameBands#bandDiffers#bandAt#bendWriter#bandGLSL#pairExtra
- app/src/map/ribbonSlots.ts#context#pieceOf#lineSlots#sweepKnots
- app/src/map/strokeGather.ts#bindBands
- app/src/map/rendererShaders.ts#STROKE_VS
- Tests and docs: app/src/map/bandConstants.test.ts, strokeWidth.test.ts, ribbonSlots.test.ts; docs/ui-map.md;
  DECISIONS.md; notes/T-6176.md. Changelog: one raw item, area map ("two lines side by side are drawn a little wider
  than one line, so high-speed pairs no longer look thinner far out"). No in-game text.
- Overlap: T-6592 and T-6568 change the same shader and bandConstants after this; check `agent-tree.mjs list` at launch.

## Done command
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app -- src/map/bandConstants.test.ts`, then `src/map/strokeWidth.test.ts`, then
  `src/map/ribbonSlots.test.ts`
- `node trainworld/checks/gates.mjs --change fix`
- One sheet, `artifacts/trainworld/review/t6176-pairs.png`: her day-506 NYC save
  (artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save), Line view, trains,
  stations, names and capacity marks hidden, a scratch script on `checks/lib/play.mjs` at the five points in
  points.json: edge 2351 Market St Subway (lone), 999 the 5 and 2 (pair), 1280 T, TX and 12 (three), 3405 Shining Line
  (lone high speed), 518 Acela and Northeast Regional (high-speed pair), each at z11, 12, 14 and 15, before (8800) and
  after (the tree's Vite), crops at 3x, with each crop's measured outer width and its share of the lone line beside it.
  An Opus visual review judges it before landing: lone and three unchanged, both pairs at or over 110%, no seam where
  a pair meets a lone stretch or a third line.
- Budget: "UI, text, CSS" (typecheck and one sheet); no benchmarks.

## Estimate
- Similar: T-6163 (ribbonSlots and bandConstants, +98/-39) took one Opus run of 26 min; T-6176's per-kind attempt
  took Astra 49 min for its first round; T-6201 (shader and band readers) took Astra 37 min.
- This: about 140 lines in four files plus three tests and the sheet: **about 75 min, builder Astra** (app code).

VERDICT: simplest
