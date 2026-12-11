# T-6163 design round (12-11, revised after Carbon's review): lines pack side by side only where they'd overlap, at the zoom in view

## Call (orchestrator, 12-11, her ok on ack a-51)
Her words: "lets do 6163 in a reversibly way especially considering that we're possibly hoping to deploy 0.5 beta at
some point soonish, and it does sound a little potentially risky. but it sounds good to me." So every landing of this
design (T-6163, T-6181, the band format, T-6166) keeps today's drawing beside the new one behind one switch, read in one
place: new packing on in dev builds and 8800, off in a published build (beta included) until she says it goes on. Turning
it off draws exactly as master does before T-6163. The last landing deletes the old path only after her word.

For Anita: T-6163 (lines in a group curve apart together) and T-6166 (a line joins a group right beside it at every zoom)
get one fix. Where tracks run beside each other, lines are packed side by side only where they would overlap at the zoom
you are looking at; otherwise each stays on its own track. As tracks part, the group opens up smoothly at any zoom, with
no line swinging off on its own and no swap-backs. A second review found three things the first plan missed, now in it:
a line narrows as a neighbour comes close (or zooming would make lines jump to twice the width), the curves where lines
part at a junction stay as they are, and tracks count as beside each other only within 30 m today, too short for a big
group. With that raised to 70 m, Times Square's group of eight parts smoothly from about zoom 14.4 in, and a line joining
the LIRR's 13-line group from about zoom 15.3 in. Zoomed out further, a big group still covers a track that joins it, as
today. The work is four landings of about 1.5-2.5 h each (about 6-7.5 h in all, up from 3.5-4.5 h); the stopped builder's
code is dropped.

## After the Carbon review (notes/T-6163-design-check.md)
Taken, checked against the code:
- **Pack in `ribbonSlots.ts#placeAt`, not a stored table in lineBands.** `placeAt` already keeps only the lines whose
  strokes are drawn at the place (`covers`, station windows w0..w1) and already takes their tracks' mean; `fitGroups` counts
  every line on an edge (`linesOf(e)`), drawn there or not. lineBands keeps one ordered walk per place and loses `fitGroups`,
  `FIT_ZOOM`, `FIT_UNITS` and `DepPool.grp`. No levels pool, no new memo.
- **One fixed stride for the band record, one evaluator.** Every reader calls one function (TS, and GLSL generated from the
  same constants, as `BAND_WIDTH_GLSL` is), so the readers can't drift apart.
- **Width pops (case 1), walk reach (case 2), steps that must stay (case 3), and the longer readers list** (it also missed
  `checks/t3157-look.mjs`, which reads `band[i*6+2]`).
- **Traffic view and edit-time risks 1 and 3**, answered below.

Not taken:
- **Samples at fixed pitch steps.** A line's place is exactly piecewise linear in the pitch, with a bend at each merge.
  Linear between fixed steps misses a bend by its slope change times a quarter of the step: a line joining a 13-line
  bundle bends by 6.5, so between z14 and z15 (pitch 21.4 and 12.4 m) it lands up to 15 m out (more than a pitch), and a
  6+2 split about 7 m. Storing the bends themselves is exact at the same size (below).
- **"Network order makes inverted pairs sit off their tracks" as a reason for ground order (case 4):** ground order is the
  one that jumps. Answered below.

## The model
- **Invariant:** at each place, the lines drawn there in a walk (every track beside, linked track to track) are in the
  walk's one network order, each as near its own track as it can be with neighbours at least one pitch apart (a pitch: a
  band's width at the zoom in view, in ground metres). That is a pool-adjacent merge in network order: neighbours that
  would overlap pool, and a pool is drawn round the mean of its lines' tracks.
- **Worked out as merge events in pitch, not at one pitch.** For adjacent pools l and r the merge pitch is
  2 x (mean r - mean l) / (lines l + lines r); take the smallest, merge, recompute its two neighbours, until none is left
  (n <= MAX_TRACKS 32). Pools only merge as the pitch grows, so this gives every line's offset at every pitch at once: a
  base value and slope, plus a bend at each merge its pool takes part in. Continuous in pitch by construction: two pools
  that just touch give the same places packed or apart.
- **Network order, never ground order** (decided by the invariant). Pools in ground order must swap two inverted lines
  when they merge, a one-pitch jump at a place that moves with zoom (the swap-backs, six within 200 m on her day-506 save).
  An inverted pair (W 4th St's B/D and F) instead sits between its tracks until the link between them ends, and crosses in
  that step, where T-6148's order already puts the crossing.
- **Caps:** a merge whose pool would span more than SPAN_M (70 m) doesn't happen (throats and yards stay on their tracks,
  as today); that also bounds the metres a line sits off its track.
- **Steps stay where the walk itself changes** (Carbon case 3; the first draft deleted them by mistake): a line's start
  or end among others, a link ending (tracks more than the hold reach apart, more than 25 degrees off, or beside for under
  200 m), a junction node where lines on one edge go different ways, an order change. Those are today's T-6147 steps,
  unchanged: chains, narrower side, rooms, turn cut, pins, SMOOTH_M/SMOOTH_PER_LINE_M/SMOOTH_MAX_M, a line's own window.
  A step mixes the two sides' functions of pitch with its one S-curve weight. What goes is the ribbon change `fitGroups`
  made inside a walk: that is now the pack moving, with no ease.
- **What is left of T-6163's per-line easing:** where a link ends while its pool is still merged at the zoom in view,
  lines still step one by one (today's behaviour and its 1-2.5 m disagreement at steep splays). The longer hold (landing 2)
  makes that happen only for big groups zoomed out and splays past 25 degrees.
- **Width:** a line narrows from its lone width to its band width as a neighbour closes in, over the pitches between where
  their lone widths would touch and where they pool, so nothing pops or overlaps on zoom (case 1). Stored as two pitches.
- **Record per segment end** (fixed stride, Int16): offset base, slope, two bends (pitch, slope change), width-ramp
  pitches. 8 numbers an end, 16 a segment, against 6 today: 4 vec4 attributes replacing `a_band` and `a_band_m`, 14 of
  WebGL2's 16. A step's mix of two functions can have up to four bends: the two nearest are merged into one, which keeps it
  continuous. Pitches and offsets in ground metres (`kAtY`), so `shiftKept` across draw-anchor jumps stays valid.

## The five visible cases
1. **Width pops 2x on zoom where a lone line pools (and overlaps before it):** fixed, by the width ramp above.
2. **LIRR N, outside the 20-30 m reach:** partly fixed. Landing 2 holds a link (once two tracks have been within 20 m)
   out to 70 m both ways, so a line joining a 13-line group lands right beside it from about z15.3 in (7 pitches of
   10 m). Below that the link ends while pooled and the line steps in as today, and a track that never comes within 20 m
   is still covered zoomed out. Accepted: wider linking pulls in lines on parallel streets and likely slows edits. Her call
   below.
3. **Times Square north at z14 (the 4+2 split needs 64 m):** fixed by the 70 m hold, if its curve stays within 25 degrees
   until the split; the Times Sq north shape (landing 1) shows whether. If not, that is a step as today.
4. **Junctions with no splay (shared edge to a node, grazes under 200 m, 25 degree turns):** fixed in the design text:
   steps stay there, unchanged, so shapes 1 (Bastioni pins), 2 (Kaubamaja turn cut), 4, 5 and 6 pass as they are.
5. **Tracks in the opposite ground order to the network's:** accepted. Any order that follows the ground jumps on zoom;
   the pair sits between its tracks only while the other line is in the way of its slot, and crosses in the step where
   their link ends. Shape 18 (her W 4th St) checks one order all along.

## Edit time, memory, Traffic view
- **Zoom:** no CPU work; `strokeCache` already redraws on zoom, and the shaders evaluate a few bends per vertex.
- **Traffic view (risk 1):** keeps today's layout, the pack at the z15 pitch (riders' widths don't follow a line's
  pitch). trafficBands reads the stored function at that fixed pitch on CPU, when demand layers arrive, as now.
- **Knots (risk 2):** a knot is dropped only when all its numbers are in line with its neighbours', so splays keep more
  knots. Gate in landing 3: segments on her NYC save within +10% of today's 142,662, else drop knots whose evaluated place at
  three pitches is within 0.1 m.
- **Cross-edge edits (risk 3):** no new cross-line state. Steps and line ends work as today, so `redo` (walk-linked lines
  of dirty edges) covers what it covers now; t4153-net and `?patch=check` in every landing.
- **Memory:** about +20 B a segment, about +2.9 MB on her NYC save on the CPU and the same on the GPU; perf_bench in
  landing 3. The 70 m hold: a 2.3x wider corridor search, edit_bench in landing 2.

## Landings: four tasks, each under 150 min (Opus; from T-6077's 34+52+23 min for +861/-509 in one file)
1. **T-6163: pack in placeAt at today's pitch (80-100 min).** lineBands: one walk per place in network order
   (`shapeOf` over the whole walk), drop `fitGroups`/`FIT_ZOOM`/`DepPool.grp`, `place` returns the whole walk. ribbonSlots
   `placeAt`: merge events, read at the z15 pitch (moved from lineBands until landing 4), SPAN_M as the pool cap. Values
   stay in today's `Strokes.band`. Review: ribbonSlots.test shapes 1-18 unchanged (7 passes as today, its steps are kept);
   shape 14 at two pitches; a Times Sq north shape from notes/T-6163-plan.md (asserts 1-2); t4153-net; mids.mjs on her save.
2. **New task: hold reach 70 m (45-60 min).** corridors.ts: a link once within CORRIDOR_M holds out to 70 m (HOLD 1.5 to
   3.5), carried through joints of two lined pieces as steadyBeside's hold is. Review: corridors.test, the Times Sq shapes,
   t4153-net, edit_bench on NYC (orchestrator's builder).
3. **New task: the band record as a function of pitch, read at the fixed pitch (120-150 min).** No visible change. Writer:
   ribbonSlots knots and steps, trackStrokes quantize/pack (T-6137's track tangents get their own fields, so `band[0..3]`
   stops meaning two things). Evaluator: bandConstants (`sampleOnStroke`, `bandShiftAt`, `BAND_STRIDE`, GLSL). Readers:
   rendererShaders STROKE_VS, rendererStrokes and strokeGather (attributes), strokePost (`WIDTH`), strokeLod (`bandDiffers`,
   merged copies), networkLines (`bandPoints`, `windowPoints`, `sameStroke`, `sampleBand`), pick (`widestShift`) and
   renderer `bandReach`, rendererDraw margin, trackHover, lineAhead, trafficBands, networkEval `bandAt`. Trains and
   chevrons get values evaluated on CPU at the fixed pitch, as now. Checks t2222, t1799, t5262, t3157 and the unit tests
   (bandConstants, strokeWidth, lineAhead) read through one exported reader, none by stride. Review: t2222 joined jumps not
   above master's 108 and 71, segment count, perf_bench NYC.
4. **T-6166: the pitch in view (110-140 min).** The view's pitch into STROKE_VS, pick, trackHover and lineAhead; trains: a
   second per-sample texture with the function (`u_lane_tex` has three numbers used and one free) and TRAIN_VS
   `shiftAt`, networkEval for train picks; oneWayMarks chevrons (`a_band` vec4, stride 12) get the function; the width
   ramp. Docs: ui-map side by side; DECISIONS: T-6147's z15 fit retired, the 70 m hold, network-order packs; changelog.
   Review: Times Sq sheet at z14/15.5/17, LIRR N at z14/15/16, t2222.

Landings 1 and 2 together are what fix her Times Sq wiggle at z15; landing 4 is what she'd see change with zoom.

## The builder's tree (.tw-trees/t6163)
Drop it. Its proposals, change keys (CHANGE_M), windows and SlotState.eases are derived state this model doesn't need.
Its diff also carries unrelated market-rows.json and registry.json changes (-2414 lines) that must not land. Its notes,
notes/T-6163.md, are already on master.

VERDICT: simplest (the pack per place at the pitch in view, computed where the drawn lines are known, with today's steps
only where the walk itself changes).
