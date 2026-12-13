# T-6405 plan: a double's drawn halves meet at every join

**Order: lands after T-6404 (T-6238-plan.md L3), on the band record T-6404 leaves; T-6404 does not wait for this.**

Planner: Opus, 2026-12-13. Read-only plan; the diagnosis below is copied from the t6405 worker's notes, whose tree
will be removed. The Neon check's fixes (notes/T-6405-check.md section 5) are folded in, checked against master
66f0c5b2b. Line numbers in the readers table are master's today; T-6404 moves the band ones.

## What the worker found (kept here)

On `T-007-real-nyc.save`, opened the full game way (`play.mjs reload`, camera [-73.9905, 40.751] zoom 15), the clock's
live I5 check (`clockInvariants.ts` calling `drawnJoinBreaks`) reports six "parted" breaks, three joins each way:

| Line | Pieces | Rail gap | Angle between drawn segments | Parted | Each half to its routed end |
|---|---|---:|---:|---:|---|
| N (25) | 714 -> 715 | 4.0046 m | 26.45 deg | 0.915 m | 0.916, 0.002 |
| PATH (31) | 867 -> 868 | 4.0045 m | 34.33 deg | 1.180 m | 1.150, 0.033 |
| Ronkonkoma Branch (47) | 683 -> 998 | 4.0046 m | 15.66 deg | 0.545 m | 0.504, 0.041 |

- Run 1 reverses each pair with the same figure. Both sides: two tracks, `isApart` false, stroke flags 384
  (LINE_STROKE | LINE_PAIR), lane 255. Routed ends coincide exactly across each join, and so do the stroke middles.
- The whole gap is the two halves using different normals: two 2 m offsets from one middle, turned by angle t, sit
  4 sin(t/2) m apart. That formula gives all three figures. `drawnJoins.ts` offsets along the end segment's normal and
  `STROKE_VS` offsets each segment along its own projected normal.
- The kink is all on one side (0.916 against 0.002 m): the sim's rails meet at the node along one heading (every
  piece leaves a node along `node_heading`, R9), and the last *drawn* segment of 714 runs 26 deg off it. The likely
  cause is coarse sampling at a sharp end, made coarser by the app's 8-unit point thinning (`MIN_SEG_M`, whose
  last-point rule stretches the last chord back to the point kept before). The plan does not depend on which.
- Ruled out: the width cutoff (H1, 4.05 m): neither side is self-drawn and no rail gap is too wide.
- `checks/drawn-joins.mjs` passed only because it skips the game's save opening: on NYC it built 109 lines but zero
  line rail sets and zero cached line entries, and its guard only looks at lines that have rows. Given the frame
  conversion, save level and older-release flag that `clockSaveOpen.ts` passes to `openNetwork`, it got 1,364 edges
  (the game has 1,715) and four different breaks. A regression check must use the game's fully opened model.

## Simplest model and invariant

**Invariant: at every point of a drawn stroke, a double's two halves sit at the sim's two rail points: the middle plus
or minus (lane/255) x 2 m along that point's across direction. Each point has one across, which both segments meeting
there read.** At a node, both rails of each piece end at the same two points (R9), so the halves of consecutive
strokes meet whatever angle the drawn segments make.

The across is stored once, by the sim, per point: the direction from one rail to the other, which it already has in
hand where it averages them (`sample_mid`). It travels beside `lane` and reaches the shader as one axis per segment
end. No neighbour lookup, no repair at joins, no tolerance.

Why nothing simpler works:
- **A mitre from the two drawn segments, in the app** (the brief's suggestion) needs the neighbouring stroke at each
  join. Consecutive strokes are separate adds in `rowStrokes`, often out of order (shared stroke rows), and track
  strokes meet three ways at junctions. It would also put each half about 0.46 m off the sim's rail at these joins,
  so "drawn equals routed" (R37, R38) would stay broken there.
- **Keeping more points near stroke ends** shrinks the angle but does not close it: about 0.3 m left at a sharp
  end. That passes the half metre but does not make the halves meet.
- **The 4.05 m width cutoff** does not touch these joins.

The same fault has cousins, fixed by the same rule: bare double track drawn as one stroke parts at the same vertices
(`railPoints` stroke, `u_kind` 0). Side-by-side lines (ribbon band shifts) also offset along each segment's own normal
and part the same way. Every sideways offset at a segment end moves to the across. The quad's own width stays on the
segment's normal.

## What the player will see

Close in (about zoom 19 and nearer) at sharp corners like Herald Square and Penn Station, a line's two lanes, bare
double track and side-by-side line ribbons meet at the corner. Before, the outside of the bend showed a step where the
round ends no longer covered the gap. At zoom 15-18 the gap was under the stroke's round ends and nothing visible
changes. On gentle curves the halves move by millimetres. Hover and click on parted double track follow the drawn
tracks, in the Line and Traffic views alike, as before. No control, rule or figure changes; trains are untouched.

## Changes

Sim (one buffer column):
- `sim/src/track/wasm/polylines.rs#sample_mid#Rail::sample_into#LINE_PT_STRIDE`: each line point carries its across
  as a plane unit vector (two numbers, `LINE_PT_STRIDE` 4 -> 6): for a pair, from one rail's point to the other's (the
  same `p`, `q` it averages); for a single rail row, the rail's left normal from `Rail::tangent`. The rest of
  `line_polylines_in` only moves the stride. `polyline_strides` reports it.

The record (on T-6404's layout: 8 Int16 per segment end, end 0's block then end 1's, 16 a segment):
- `app/src/map/bandConstants.ts#BAND_STRIDE#writeAcross#acrossAt#copyAcross#ACROSS_GLSL#bandDiffers`: the one owner.
  The across goes after the two end blocks, one Int16 per end (slot 16 end 0, slot 17 end 1; `BAND_STRIDE` 16 -> 18),
  so T-6404's blocks and its four `ivec4` reads stay as they are. It is an axis (angle mod 180 deg). 0 means none,
  which keeps today's own normal, so previews and zero-filled bands draw as now; every real axis encodes into
  1..32767, so an axis that rounds to angle 0 (track running exactly one way) is never read as none. `joinBand`
  takes the first segment's end-0 across and the last's end-1 across, so merges, `copyBands`, `sameBands`,
  `strokeGather` and `strokePost` copies keep it. **`bandDiffers` skips the two across slots** in both its
  same-band test and its start-against-end test: the across turns along every curve by design, and without the skip
  `strokeLod` (`significance`, `runBreak`) would never merge a curved line run. `sameBands` itself still compares
  them, so a moved across redraws. `copyAcross(out, i, src, j)` copies one segment's two across values (for
  trafficBands below). The reader returns the half's offset in the segment's own frame (along its normal, along its
  direction), turned to the segment's left normal; it falls back to the normal when there is no axis, or when the
  axis lies within a few degrees of the segment. TS and GLSL twins sit side by side, decoding from the same
  constants, like `TRACK_TANGENT_GLSL`.
- **One list of the band buffer's attributes.** Today four places name them by hand: renderer.ts `init` (the
  `strokeLoc` list, :412), rendererStrokes.ts `vaoOf` (:240-247) and `bindAt` (:647-648), and strokeGather.ts's
  constructor (:70-76). A name missing from `strokeLoc` reads as `undefined`, which `bindAt`'s `loc < 0` test lets
  through and WebGL takes as attribute 0, so the strokes' `a_seg` is overwritten; strokeGather's own VAO would read
  the across as zero. If T-6404 has not already made one list (name, size, integer or normalised, byte offset),
  make it in rendererStrokes.ts and have all four read it; then add `a_across` (2 x `gl.SHORT`, normalised, byte 32
  of the 36-byte record) to it once.

App, carrying the across where `lane` already goes:
- `app/src/workers/railPolylines.ts#LINE_PT_STRIDE#lineRailsOf`: map the across into local units by putting the point
  1 m along it through the same `local` transform as the point, keep its direction (per point, reversed with `dir`);
  `distTo` and `i5Breaks` only read the new stride.
- `app/src/workers/protocolState.ts#DrawnLineRow`: an `across` per point beside `lane`.
- `app/src/map/trackStrokes.ts#LanePoints#StrokeBuilder.add#railHit`: `LanePoints` gains an optional per-point across;
  `add` writes each segment end's across through `writeAcross`. `add` allocates the band when it is given a band or an
  across (today only a band, :92), so a builder that is neither line nor track keeps the across it is handed.
- `app/src/map/networkEdges.ts#pairLane#railPoints`: a double drawn as one stroke takes its across per vertex from
  its two rails, beside the lane it already computes from them, in both returns: the early one for a plain double
  whose middle is the given points (:223, the most common bare double) and the general one.
- `app/src/map/networkLines.ts#bandPoints#linePoints#windowPoints#addAlong#rowStrokes`: interpolate the across
  wherever lane is interpolated (knots, window cuts) and pass it on. Pieces without rows (`pieceStrokes`) have none.
- `app/src/map/trafficBands.ts#trafficBands`: `compute` writes the Traffic view's `pick` band with `writeBandEnd`
  into a fresh band (:159-160); it also copies each segment's across from the line band `LB` (`copyAcross`), so a
  Traffic-view pick lands on the same tracks the stroke shader draws.
- `app/src/map/rendererShaders.ts#STROKE_VS`: the lane shift (:441), the band/ribbon shift (:446-450) and the
  part-picked shift (:459-466) use the across from `ACROSS_GLSL` in place of `nrm`. The part-picked test samples both
  segment ends (`u0`, `u1`), so it builds one shift per end from that end's across, not one shared shift.
- `app/src/map/drawnJoins.ts#drawnEnd#drawnJoinBreaks`: the half's place from `acrossAt`. "Banded" then compares the
  two shifted middles directly, and the bisector arithmetic goes.
- `app/src/map/pick.ts#topSeg`: offset along `acrossAt` (screen frame built from the same two coefficients), so picks
  land on the drawn tracks; `railHit` in trackStrokes.ts likewise.
- `app/src/map/strokeWidth.test.ts`: its `LANE_SHIFT` string assertion follows the new shader line, and its attribute
  stub gains `a_across`.

Orientation rule for the worker to state in the code once: the across is an axis; each segment end turns it to its
own left normal. Two strokes running opposite ways at a join swap which pass (lane mode 2 or 3) draws a rail, and
both still land on the same rail point.

## Readers, from a search

| Reader | What it reads | Owner after |
|---|---|---|
| app/src/map/rendererShaders.ts:441 | lane shift along `nrm` | `ACROSS_GLSL` |
| app/src/map/rendererShaders.ts:446-450 | band/ribbon shift along `nrm` | `ACROSS_GLSL` |
| app/src/map/rendererShaders.ts:459-466 | part-picked shift along `nrm`, one for both ends | `ACROSS_GLSL`, per end |
| app/src/map/drawnJoins.ts:19-25, 50-52 | end normal, parted and banded | `acrossAt` |
| app/src/map/pick.ts:216-220, 227-230 | band shift and parted rails along the screen normal | `acrossAt` |
| app/src/map/trackStrokes.ts:616-626 | `railHit` one-stroke double along the centre-line normal | `acrossAt` (or its rails) |
| app/src/map/trackStrokes.ts:92 | band allocated only when a band is given | allocates for an across too |
| app/src/map/networkEdges.ts:223 | plain double's early return | carries the across |
| app/src/map/trafficBands.ts:143, 159-160 | Traffic `pick` band, fresh, no across | `copyAcross` from `LB` |
| app/src/map/strokeWidth.test.ts:39-41, :49 | shader text of the lane shift; attribute stub | follows the shader |
| app/src/map/renderer.ts:412 | `strokeLoc` attribute names | the one attribute list |
| app/src/map/rendererStrokes.ts:239-247, 647-648 | band attributes, `BAND_STRIDE` bytes | the one attribute list |
| app/src/map/strokeGather.ts:70-76 | its own VAO's band attributes | the one attribute list |
| app/src/map/strokeLod.ts:123, 158 (`bandDiffers`), 212-235 | run breaks; merged band | `bandDiffers` skips the across; `joinBand` keeps ends |
| app/src/workers/railPolylines.ts:8, 79, 106, 116, 140-152, 175, 202 | `LINE_PT_STRIDE` | `polyline_strides` |
| sim/src/track/wasm/polylines.rs:19, 67-79, 104-117, 611-623, 819 | line point layout | polylines.rs |
| sim/src/track/wasm/polylines_tests.rs:108, 349, 981; mend_tests.rs:816 | point stride (the constant) | polylines.rs |

Not changed (same fault, other owner, no I5 check): the train shader's across (rendererShaders.ts:1375), which places
trains on a double from run 0's own tangent, and a single track's station split (`splitPoints`), which has no across
and keeps the own normal. Optional fold, worker's call: on track strokes T-6137's Direction tangent (`writeTrackTangent`)
could become the across turned a quarter. If it is not folded, name it in the report as a second per-end direction on
track strokes.

## Deletes

- `checks/drawn-joins.mjs`, its `checks/INDEX.md` row, and its mention in `docs/track-rules.md` E19's check column.
  It reported green on NYC while measuring no lines, and it cannot match the game's opening without becoming a
  second save opener. The live check in the clock (`clockInvariants.ts`, read by `reads.invariants()`) replaces it.
- In `drawnJoins.ts`: the per-end normal (`nx`, `ny`) and the bisector arithmetic of the banded measure.
- The hand-written band attribute lists (unless T-6404 already removed them): the one list replaces them.
- Docs: `notes/T-5473-s5a.md` line point layout gains the two across numbers. track-rules R37 and R38 already name
  these files; R38's code column gains `bandConstants.ts` `acrossAt`.

## Edit time and derived state

- No whole-world scan, no skipped cache. The sim adds two numbers per line point, only for the lines it redraws:
  free for pairs, and two extra rail points per point for single rows. The app interpolates one more value beside
  lane.
- GPU and kept strokes grow 4 bytes per banded segment (the record 32 -> 36 bytes on T-6404's layout); track strokes
  carry the record too. On NYC that is well under 1 MB. Curved runs still merge in `strokeLod` (the `bandDiffers`
  skip), so the simplified copies keep their segment counts; the game run's segment count beside master shows it.
  The orchestrator decides whether that needs a `perf_bench` run; I'd skip it.
- Derived state: none new. The across is worked out from the rails when the points are sampled, like `lane` (sim for
  line rows, `pairLane` for track), and kept in the same caches. `sameBands` compares it, so a moved across redraws.
  `pairLane` repeating `sample_mid`'s rail-to-rail arithmetic is an existing copy (lane today). Name it for the code
  health review.

## Production files

- sim/src/track/wasm/polylines.rs#sample_mid#Rail::sample_into#LINE_PT_STRIDE
- sim/src/track/wasm/polylines_tests.rs#(new test)#polyline_strides test
- app/src/workers/railPolylines.ts#LINE_PT_STRIDE#lineRailsOf
- app/src/workers/protocolState.ts#DrawnLineRow
- app/src/map/bandConstants.ts#BAND_STRIDE#writeAcross#acrossAt#copyAcross#ACROSS_GLSL#joinBand#bandDiffers
- app/src/map/trackStrokes.ts#LanePoints#StrokeBuilder.add#railHit
- app/src/map/networkEdges.ts#pairLane#railPoints
- app/src/map/networkLines.ts#bandPoints#linePoints#windowPoints#addAlong#rowStrokes
- app/src/map/trafficBands.ts#trafficBands
- app/src/map/renderer.ts#init
- app/src/map/rendererStrokes.ts#vaoOf#bindAt (and the attribute list)
- app/src/map/strokeGather.ts#StrokeGather (constructor)
- app/src/map/rendererShaders.ts#STROKE_VS
- app/src/map/drawnJoins.ts#drawnEnd#drawnJoinBreaks
- app/src/map/pick.ts#topSeg
- app/src/map/strokeWidth.test.ts#LANE_SHIFT
- checks/drawn-joins.mjs (deleted), checks/INDEX.md, docs/track-rules.md (E19, R38 rows), notes/T-5473-s5a.md

## Done command, tests, fixture

- Rust, `agent_cargo.py test` (not `--full`: no route or capacity moves). New test in `polylines_tests.rs`, scene copied
  from `t6004_two_way_plain_double_is_one_stroke_on_the_middle`, with the double turning at a node. It must show:
  every LINE_PAIR point's middle plus or minus lane x 2 m (x `k_at`) along its across equals the two rails' points to
  1e-6 m, and the last point of one entry's stroke and the first of the next carry the same across.
- Typecheck; `strokeWidth.test.ts`, `railHit.test.ts` and `bandConstants.test.ts` still pass. bandConstants.test.ts
  gains: an axis at angle 0 writes non-zero and reads back; `bandDiffers` is false for two segments that differ only
  in across; `joinBand` keeps the first's end-0 and the last's end-1 across.
- One game run (App logic row), tree beside master in the same session: `play.mjs reload` `T-007-real-nyc.save`,
  `act.camera([-73.9905, 40.751], 15)`, `wait.final()`, `reads.invariants()`. It must show no I5 "(parted)" break
  where master shows six (N 714/715, PATH 867/868, Ronkonkoma 683/998, both runs), no I5 break master lacks, and the
  line strokes' simplified segment count within a few of master's. One screenshot at zoom 20 on Herald Square, line
  view, as the picture.
- Stop rule: if a join still parts, compare the across at its two ends. If they differ, the sim's rails do not meet
  there: R9 is broken in the sim, so stop and report. Don't widen the half metre.
- `node trainworld/checks/gates.mjs --change fix`.

## Estimate and builder

About 85 minutes of one agent: T-6004 (sim rows plus app strokes) took 62, T-6112 (shader widths) 32. This is one
small sim column plus plumbing beside `lane` through eight app files, one shader block, the shared attribute list and
the `bandDiffers` skip, on T-6404's record. One landing, after T-6404. Builder: Gemini Neon (track work). Changelog:
one fix item in the schematic area ("a double line's two lanes meet at sharp corners").

VERDICT: simplest
