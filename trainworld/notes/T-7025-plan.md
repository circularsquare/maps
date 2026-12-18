# T-7025 plan: a double's crossovers and splits stay inside its outline

Written 12-18 against master 3d63b269f, planning around T-7021 (running: crossover rows pair with their host track), T-6998
landing 2 (open: Traffic onto the Line stroke) and T-7024 (running: tram 0.75 in Line view). Read only; nothing run. Her
words and ten pictures: notes/T-7025.md, artifacts/trainworld/review/t7025-her/1.png to 10.png. Her clarification 12-18:
"where one drawn line branches into multiple, i'd like the three branches to alll have the same endpoint if the strokes
are the same width". Paths under `trainworld/app/src/map/` unless they say otherwise.

**Goal L3 at the top (her call, 9b).** L3: "Lines sit as close to their own tracks as they can, spreading out only where
they would overlap." Landing 2 draws a lone line on one track of a double up to half a line width toward the pair's
middle at z15-16.5 (its track and trains stay put; the track stays under the line). That is what her T-7025 words ask
("i'd like their endpoints to visually shift"), so the ask and L3 disagree. The version that keeps L3 narrows the line
instead of moving it, which breaks L1 ("A line's width depends only on how many lines run beside it") and her own
reasoning ("they are the same thickness as the double track individually so thats the only way"). I'd build the shift
and read L3 as "a line always covers its own track". Ask Anita before landing 2.

## Causes, one per complaint
1. **Crossovers stick out** (1-4): a line row on one track (a crossover single, or one track of a double drawn track by
   track) comes from the sim at its true rail (`polylines.rs` `line_polylines_by`, `Rail::sample_into`) and `STROKE_VS`
   draws it a full line width W there, while the pair stroke beside it is W + `lineSpreadPx` (strokeWidth.ts), which is
   under W + 4 m until the tracks part (T-6998 L1). The one-track stroke reaches past the pair's edge by (4 m - spread) / 2.
2. **Split to two singles bulges** (5-7): the same. Each single leg starts on its double's track (`Rail::off_at`'s end
   ramp, T-3955) and is drawn full width there, so at the node two W strokes 4 m apart meet one W stroke.
3. **High speed's middle widens** (7): `STROKE_FS` `MIDDLE` branch: the middle is `max(v_wire_hw, v_stripe.x)` and its
   centre line a third of that; `v_stripe.x` is `innerGap` (`STROKE_VS`), the real gap, which grows along an island spread.
4. **Jittery island approach** (8): `STROKE_VS` builds each segment's quad with round-cap overhangs of half its width at
   each end and hands every per-end value (half width `v_cap.w`, gap `v_stripe.xy`, wire offset `v_wire.w`, the quad's
   edge) to the corners at the overhang, so the value at the segment's own end is off by (w1 - w0) x overhang / quad length.
   Along a spread the 8 m segments (`MIN_SEG_M`) each taper, and neighbours disagree at every joint: a step per segment.
   (From the code; landing 1 confirms the steps sit on joints before changing anything.)
5. **Station tracks fold early** (9-10): inside the box the line is a pair stroke whose gap opens once spread > W, that is
   rails about 2W apart (`lineSpreadPx`'s floor g - W); outside, the approach is two one-track rows at their true rails,
   whose gap opens at 1W apart. Same cause as 1 and 2.

## Simplest model
- **Invariant (1, 2, 5):** a line stroke on one track of a double is drawn at half the pair's spread from the pair's
  middle: a rail o px off its piece's centre line is drawn at `sign(o) x lineSpreadPx(2|o|, growth, W) / 2`, the same W and
  growth the pair stroke uses. Two one-track strokes then cover exactly the pair stroke's outline at every zoom, and every
  stroke meeting at a split ends at one point while the widths are equal (her clarification), at the pair's two drawn
  tracks as it widens. Once the tracks have parted it is the true rail, so close in nothing moves. Tracks and trains keep
  their true offsets (her 12-11 "i really never want a track's spot to change position in world space" is about track,
  and is kept).
- **Why it is one function:** the pull depends only on the rail's offset, the zoom and the line's own W, so the shader does
  it from one stored number per point; no per-zoom walk, no repair. In a ribbon the shift fades with `bandShare` (the
  ribbon already places the line from its true track, as the pair's spread fades there).
- **Why nothing simpler works:** narrowing one-track strokes to W + spread - 4 m keeps positions but thins a line to 3/7
  of its width at mid zoom (breaks L1, and her words reject it). Pairing every shape in the sim (T-7021's route) can't
  cover a split into two pieces going different ways, or a line on a crossover with no row on the other host track. Going
  back to W + 4 m doubles undoes T-6998 L1 (L1).
- **The model leaves 3 and 4:** they are separate faults. 3: a high speed stroke's centre line (white far out, thin line
  close in) is a constant width along the line, a third of a plain double's middle; extra room between tracks is pale.
  4: every value that differs between a segment's two ends is exact at those ends.
- **T-7021 as landed:** where it pairs a crossover with its host (one pair stroke at every zoom, both host tracks
  coloured close in), there is no one-track stroke left to pull, so this draws it the same. The pull covers what it leaves
  one-track: a line on a crossover with no row on the other host track, one-way crossovers whose other run is elsewhere,
  splits into separate pieces. Those draw on the crossover's true diagonal close in, where their trains ride.

## Landings, in order (each after T-6998 L2 and T-7024, which edit STROKE_VS)
**L1. Tapered segments are exact at their own ends** (fixes 4)
- Context: Her dark green tram at an island steps at every segment: each segment's per-end values are spread over its
  round-cap overhang, so neighbours disagree at joints.
- Goal: A stroke's width, gap, wires and shift change smoothly along its length, with no step at any joint.
- Files: rendererShaders.ts#STROKE_VS (the width chain into one function of the end, called for both ends; each corner gets
  its end's value extrapolated over the overhang); rendererShaders.ts#STROKE_FS only if `v_wire_hw` (flat) needs the same;
  strokeWidth.test.ts#*.
- Player sees: line edges, gaps and tram wires along island approaches run smooth instead of stair-stepped.
- First: one frame of her save at the spot of picture 8, z17, master; if the steps don't sit on segment joints, stop and report.

**L2. Lines on one track of a double stay inside its outline** (fixes 1, 2, 5) {after: T-7021}
- Context: One-track line strokes (crossovers, split legs, station approaches) are drawn a full line width at their true
  rail, so at mid zoom they stick out of the pair stroke beside them, which is narrower until its tracks part.
- Goal: Crossovers, splits and station approaches stay inside the pair's outline at every zoom, meeting at one endpoint.
- Files: sim/src/track/wasm/polylines.rs#LINE_PT_STRIDE#sample_into#sample_mid#line_polylines (7th point number: the rail's
  offset from its piece's centre line, m, along the sent axis; on pieces of one or two tracks; 0 on pair rows and on pieces
  of 3+); sim/src/track/wasm/polylines_tests.rs#check_strokes#t7025_one_track_rows_send_their_offset;
  app/src/workers/railPolylines.ts#LINE_PT_STRIDE#lineRailsOf (an `off` array per row beside `across`);
  networkLines.ts#bandPoints#windowPoints#addAlong#rowStrokes (carry `off` as `across` is carried);
  trackStrokes.ts#StrokeBuilder (`lane` 2 to 4 bytes a segment: the signed offsets at both ends);
  rendererStrokes.ts#vaoOf (`a_lane` 4 wide); strokeWidth.ts#lineOffPx#LINE_SPREAD_GLSL (the pull, CPU and GLSL);
  rendererShaders.ts#STROKE_VS (a built one-track line stroke shifts by `lineOffPx(o) - o` times `1 - bandShare`);
  strokeWidth.test.ts#*; docs/track-rules.md (R38); docs/ui-map.md; DECISIONS.md; notes/T-5473-s5a.md.
- Precision: the offsets cover at least ±16 m at 1/8 m; the shift is 0 once parted, so rounding never shows close in.
- Player sees: at z15-16.5 crossovers, one-way crossovers and the start of single legs leaving a double sit inside the
  line's outline; where a double splits, the branches start from one point and fan out to their tracks as you zoom in;
  station tracks and their approaches fold and part at the same zoom.

**L3. High speed's centre line keeps one width** (fixes 3)
- Context: Near an island the middle of a high speed double, and its thin centre line, widen with the gap between tracks.
- Goal: The white middle far out and the thin centre line close in are each one width along the whole line.
- Files: rendererShaders.ts#STROKE_VS (`v_wire_hw` = the plain double's middle, the stroke's width chain at one track pitch
  from L1's function); rendererShaders.ts#STROKE_FS (middle colour inside that width as T-7004, pale beyond it out to the
  real gap, centre line a third of the plain middle); strokeWidth.ts#HSR_WHITE_SHARE (comment); strokeWidth.test.ts#*;
  docs/ui-map.md "High-speed track".
- Player sees: on a plain high speed double nothing changes; approaching an island the extra room between the tracks is
  pale and the white (far out) or thin centre line (close in) stays its plain-track width. Builder: resume t7004's.

## Readers, from a search (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| line point stride, lane field | polylines.rs:21, :51-53, :80-95 `sample_mid`, :819, :832, :1028, :1049; polylines_tests.rs:68, :146-147; mend_tests.rs:782, :929; railPolylines.ts:12, :22, :105, :132, :142, :164-179, :202, :230; clockQueries.ts:22-23 | polylines.rs |
| row `across` path (`off` follows it) | railPolylines.ts:165-179; networkLines.ts:455 `bandPoints`, :510, :554, :567 `windowPoints`, :1135 `addAlong`, :1219-1220, :630 `joinLineAxes` | railPolylines.ts |
| segment lane bytes | trackStrokes.ts:46, :79, :90; rendererStrokes.ts:245-249; renderer.ts:414; rendererShaders.ts:244, :354-356 | trackStrokes.ts |
| `lineSpreadPx`, `lineGrowth` | strokeWidth.ts:45-56; rendererShaders.ts:289, :417-418; strokeWidth.test.ts:56-64, :170, :190, :518, :673-709 | strokeWidth.ts |
| width chain per end | rendererShaders.ts:408-476 (w, lineWidth, pairW, innerGap), :488-518 (quad, v_cap), :600, :609, :620 | `STROKE_VS` |
| middle | rendererShaders.ts:146, :455-459, :606-613, :698-744 | `STROKE_VS`/`STROKE_FS` |
Unchanged: trains (`run_samples`, true rails), picking (reaches from rails, which stay inside the drawn stroke),
drawnJoins.ts (geometric joins; L2 must keep it passing), bare and blueprint track (already drawn at true offsets in an
outline that covers them).

## Deletes
- L1: the per-vertex width chain written inline (now one function). L3: the middle's growth with `innerGap` for the white
  and the centre line. L2: ui-map's "Every track, line, train and pick point sits at the track's true place" (lines out).

## Track rule rows
0 added, 0 removed, 1 rewritten. R38, 21 words to 26: "Each track draws at its true offset, one width per view, zoom
and kind; a line on or off a double stays inside the pair's stroke." Code column gains strokeWidth.ts `lineOffPx`.

## What the player will see
Line view (Traffic too once T-6998 L2 has landed, with no extra code): at mid zoom a crossover, a one-way crossover, a split
into two singles and a station's approach all stay inside the line's outline, and where a line branches the branches start
at one point while they are as wide as the trunk, drifting to their own tracks as you zoom in. Station tracks and the
tracks leading to them part at the same zoom. Island approaches draw smooth. High speed's centre line keeps its width near
islands, the extra room pale. Close in nothing moves: lines are on their tracks as today.

## Not asked for
- A lone line on one track of a double for a long stretch (a line using only one track) also sits up to half a line width
  toward the middle at z15-16.5, its track still under it. OK? It is the same rule; I'd accept it.
- Near islands, the room between a high speed double's tracks beyond the plain middle is pale at every zoom (today it is
  white far out). Pale, or see-through like regular lines? I'd go pale.
- Idea: trains on a pulled stroke could follow it so they sit centred in the line at mid zoom. It would break L4 (trains on
  their track), so not proposed for building.

## Edit time, derived state, goals
- Edit time: one more number per line point, from the offset `Rail::point` already works out; no scan, cache or loop
  added. Memory: 2 bytes more per line segment on the GPU. L1 and L3 are render only (the width chain twice per vertex).
- Derived state: none; the offset is sent with the points on every read.
- Goals: L3 as at the top. L1 kept (no width changes), L2 kept (L2 keeps joins; drawnJoins check), L4 kept (trains on true
  rails, inside their line's stroke as on pair strokes today). Track goals untouched (drawing only).

## Tests and done (each landing)
- L1: the strokeWidth.test.ts harness: two consecutive segments with different lanes (and band shifts) give the same half
  width, gap, wire offset and shift at their shared joint (within 0.01 px), at zoom 14-20 every 0.05, rail, tram, high
  speed, muted and selected; every existing loop passes unchanged.
- L2: a loop: for lane 1 and 2.5, mute 1 and `MUTE`, alone and in a 2-line ribbon, zoom 9-20 every 0.05: two one-track
  strokes at ±o cover exactly the pair stroke's outline; the drawn offset is continuous in zoom and equal to the true one
  once `lineGrowth` is 1; the GLSL twin matches. Rust: `t7025_one_track_rows_send_their_offset` (a single leg off a double
  sends the end ramp's offset; a pair row sends 0; a 4-track piece sends 0); `check_strokes` holds in every scene.
- Each: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts
  src/map/bandConstants.test.ts`; `node trainworld/checks/shader-varyings.mjs`; gates `--change fix`. L2 adds
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `agent_cargo.py wasm`, `node trainworld/checks/track-rules.mjs`.
- Sweep (deciding check, UI budget): her Leeds save (artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save),
  z14-18 every 0.2, Line view, master beside after, at the spots of her pictures 1-10 (copy
  artifacts/trainworld/scratch/t6998/sweep.js). Name any frame where a one-track stroke leaves the pair's outline, branches
  don't share an end, or neighbouring zooms jump.

## Estimate
Similar: T-7004 (+68/-24, about 45 min after T-7003), T-7008 (+154/-7, about 61 min), T-6998 L1 (85 planned). L1 about
60 min, L2 about 90 min (sim field, plumbing, shader, tests, sweep), L3 about 40 min: about 190 min in all, Gemini Neon.

VERDICT: simplest (one stored offset per point makes 1, 2 and 5 a single shader rule; 3 and 4 are separate faults)
