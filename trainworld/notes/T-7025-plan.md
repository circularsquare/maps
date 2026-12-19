# T-7025 plan: a double's crossovers and splits stay inside its outline

**Her call 12-18 ~22:55, replacing the pull (this plan's model below is retired):** "ok yeah i dont think a pull is the right approach here. could we just stop drawing crossovers between track in a bundle when zoomed out? i think that should cover basically all the cases." Re-plan: below a zoom, crossovers between tracks of one bundle aren't drawn; the switched-off pull and its plumbing (LINE_PT_STRIDE 7, a_rail_off, end_meets_double, pull_off_at) are deleted.

**Mid-build call (orchestrator 19, 12-18 22:15), from T-7025's close check (artifacts/trainworld/review/close-check-T-7025-2026-12-18.md, goal L3):** a 1-track line sits on its track's drawn centreline. The only pull is the one that keeps a one-track line inside a 2-track pair, so a 1-track piece is pulled only at an end that meets a double (`Rail::end_meets_double` in `Rail::pull_off_at`); a lone single, eased or not, is never pulled. This is the 12-18 20:40 call (2-track pieces plus end ramps) made exact, not a new case.

**Mid-build call (orchestrator 19, 12-18 20:40), from the Code written review (artifacts/trainworld/claude-reviews/tdraw-code-written.md finding 3):** send `off` only on 2-track pieces, plus the end ramps from lead-moved ends. A single track is in no pair, so it has no pair outline to stay inside and is never pulled. This replaces the plan's "1-2 track pieces".

Call, 12-18 18:10 (orchestrator 17, for T-7027, T-7028 and T-7025): her words "lets try to keep this drawing code simpel and
reuse things where possible". Each builder reuses the existing width chain, spread helper and band block rather than adding
a parallel path, and its report says what it reused and what it added.
Call, 12-18 18:25 (orchestrator 17, for T-7025 L2): T-7029 makes the I5 drawn-join check place ends through one function
shared with STROKE_VS (notes/na-i5-gaps-2026-12-18.md). L2's pull goes through that same function, so the check sees it;
if T-7029 has not landed when L2 starts, L2 rebases onto it first.

Written 12-18 against master 3d63b269f; L2 revised 12-18 against 105a0a529 after notes/T-7025-check.md. T-7025 is now
landing 2 only; landings 1 and 3 are T-7027 and T-7028 and keep their sections here. Read only; nothing run. Her words
and ten pictures: notes/T-7025.md, artifacts/trainworld/review/t7025-her/1.png to 10.png. Her clarification 12-18:
"where one drawn line branches into multiple, i'd like the three branches to alll have the same endpoint if the strokes
are the same width". Paths under `trainworld/app/src/map/` unless they say otherwise.

**Goal L3, answered.** Her 12-18 (a-2026-12-18-31): "R38/L3 yes this is fine". GOALS.md L3 now reads "Lines get as close
to covering their own track as they can, spreading out only where they would overlap." L2 makes that true as worded: a
one-track line keeps its track under its stroke (the pull is at most half a line width) and stops sticking out of its
pair. R38 already reads as L2 needs. Nothing here waits for her.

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
  stroke meeting at a split ends at one point while the widths are equal (her clarification). Once the tracks have parted
  it is the true rail, so close in nothing moves. Tracks and trains keep their true offsets (her 12-11 "i really never
  want a track's spot to change position in world space" is about track, and is kept).
- **Why it is one function:** the pull depends only on the rail's offset, the zoom and the line's own W, so the shader does
  it from one stored number per segment end; no per-zoom walk, no repair. A pair row and a 3+ piece send 0, so the pull is
  0 there with no branch. In a ribbon it fades with `bandShare`, as `pairW` does.
- **Where the number lives (L2, revised):** in the band block, as one more start/end pair after the across axes and
  counts. `BAND_STRIDE` (bandConstants.ts) is already the one owner of that block's size: every copier (`copyBands`,
  `joinBand`/`copyAcross`, strokeLod, strokeGather, strokePost, lineAhead, rendererStrokes) moves whole blocks by it, and
  `bindBands` binds every `BAND_ATTRS` entry by name. An all-zero block means "no offset", which every default fill
  already writes. The offset sits beside the across axis it is measured along.
- **Why not widen `Strokes.lane`:** 2 to 4 bytes touches 11 files that hardcode stride 2 (the check's 10 plus
  strokePost.ts `WIDTH` and fill), and every `.fill(LANE_ONE)` would need a 0-m byte of 128 beside it. A named lane stride
  constant still edits all of them. A separate `off` array per segment is a new field every copier must learn, the same
  problem. Overloading the lane byte (lane and offset never both set) is a second meaning on one number.
- **Its costs:** one more vertex attribute (`a_rail_off`, 15 of WebGL2's guaranteed 16 on `STROKE_VS`), and 4 bytes a
  segment on every banded stroke, track included (the block 40 to 44 bytes), CPU copy and GPU buffer.
- **Why nothing simpler works:** narrowing one-track strokes to W + spread - 4 m keeps positions but thins a line to 3/7
  of its width at mid zoom (breaks L1, and her words reject it). Pairing every shape in the sim (T-7021's route) can't
  cover a split into two pieces going different ways, or a line on a crossover with no row on the other host track. Going
  back to W + 4 m doubles undoes T-6998 L1 (L1).
- **The model leaves 3 and 4:** they are separate faults. 3: a high speed stroke's centre line (white far out, thin line
  close in) is a constant width along the line, a third of a plain double's middle. 4: every value that differs between a
  segment's two ends is exact at those ends.
- **T-7021 as landed:** where it pairs a crossover with its host (one pair stroke at every zoom, both host tracks
  coloured close in), there is no one-track stroke left to pull, so this draws it the same. The pull covers what it leaves
  one-track: a line on a crossover with no row on the other host track, one-way crossovers whose other run is elsewhere,
  splits into separate pieces. Those draw on the crossover's true diagonal close in, where their trains ride.

## Landings, in order (each after T-6998 L2 and T-7024, which edit STROKE_VS)
**L1. Tapered segments are exact at their own ends** (fixes 4; now T-7027)
- Context: Her dark green tram at an island steps at every segment: each segment's per-end values are spread over its
  round-cap overhang, so neighbours disagree at joints.
- Goal: A stroke's width, gap, wires and shift change smoothly along its length, with no step at any joint.
- Files: rendererShaders.ts#STROKE_VS (the width chain into one function of the end, called for both ends; each corner gets
  its end's value extrapolated over the overhang); rendererShaders.ts#STROKE_FS only if `v_wire_hw` (flat) needs the same;
  strokeWidth.test.ts#*.
- Player sees: line edges, gaps and tram wires along island approaches run smooth instead of stair-stepped.
- First: one frame of her save at the spot of picture 8, z17, master; if the steps don't sit on segment joints, stop and report.

**L2. Lines on one track of a double stay inside its outline** (fixes 1, 2, 5; T-7025) {after: T-7021, T-7027}
- Context: One-track line strokes (crossovers, split legs, station approaches) are drawn a full line width at their true
  rail, so at mid zoom they stick out of the pair stroke beside them, which is narrower until its tracks part.
- Goal: Crossovers, splits and station approaches stay inside the pair's outline at every zoom, meeting at one endpoint.
- Order: after T-7027 so its per-end function takes the pull as one more end value; if T-7027 slips, L2 may go first and
  T-7027 then covers the pull too.
- Sim: `LINE_PT_STRIDE` 6 to 7. `Rail::sample_into` (line stride) adds `off_at(s)`, ground m left looking a to b, the
  lead-moved end included, on pieces of 1-2 tracks, 0 on 3+; `sample_mid` adds 0. The `line_polylines` doc gets the
  7-number point. Every other reader goes through the constant (readers table).
- App, the row: `lineRailsOf` reads it into an `off` array beside `across`; `DrawnLineRow` and `LanePoints` gain `off`;
  `bandPoints` (scratch, `push` interpolates it linearly, return), `windowPoints` (`put`, return), `addAlong` and
  `rowStrokes` carry it exactly where they carry `across`. Track pieces, the station-split branch (`ec`) and the line
  tool's path preview pass none.
- App, the stroke: `StrokeBuilder.add` takes `off` and writes each segment's two ends with `writeRailOff`, negated when
  `reverse`, so it is left of the stroke's own travel, the side `acrossAt` turns the axis to. bandConstants.ts: the block
  gains the pair (`BAND_STRIDE` 20 to 22), a `BAND_ATTRS` entry `a_rail_off` (normalized, 2 wide), `writeRailOff`, and
  `RAIL_OFF_RANGE_M` 16 (Int16: 0.5 mm steps; an island double's tracks lie up to 13 m off its middle).
- The pull: strokeWidth.ts `lineOffPx` and its GLSL twin in `LINE_SPREAD_GLSL` (CPU and GLSL of the invariant's
  formula). `STROKE_VS`, line strokes in lane mode 0 only (where the pair stroke uses the spread; in modes 2-3 the pair's
  tracks are at their true places, and so is the one-track stroke): `off` moves along `axis` by `lineOffPx(o) - o` times
  `1 - bandShare`, o from `a_rail_off` at the vertex's end, in px by G / 4 m as lanes are; W, growth and cap are
  `loneSpread`'s. Blueprint lines draw their pair at true spacing (`pairW`'s `bpLine` branch), so their pull is 0: one
  helper gives both `pairW` and the pull the spread, so they can't drift.
- Precision: the shift is 0 once parted, so rounding never shows close in.
- Player sees: at z15-16.5 crossovers, one-way crossovers and the start of single legs leaving a double sit inside the
  line's outline; where a double splits, the branches start from one point and fan out to their tracks as you zoom in;
  station tracks and their approaches fold and part at the same zoom.

**L3. High speed's centre line keeps one width** (fixes 3; now T-7028)
- Context: Near an island the middle of a high speed double, and its thin centre line, widen with the gap between tracks.
- Goal: The white middle far out and the thin centre line close in are each one width along the whole line.
- Files: rendererShaders.ts#STROKE_VS (`v_wire_hw` = the plain double's middle, the stroke's width chain at one track pitch
  from L1's function); rendererShaders.ts#STROKE_FS (middle colour inside that width as T-7004, pale beyond it out to the
  real gap, centre line a third of the plain middle); strokeWidth.ts#HSR_WHITE_SHARE (comment); strokeWidth.test.ts#*;
  docs/ui-map.md "High-speed track".
- Her 12-18 (a-31) changes the extra room: white far out, pale only close in ("pale only happens when ur zoomed in").
- Player sees: on a plain high speed double nothing changes; approaching an island the white (far out) or thin centre
  line (close in) stays its plain-track width. Builder: resume t7004's.

## Readers for L2, from a search at 105a0a529 (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| line point stride | polylines.rs:21, :44-56 `sample_into`, :80-95 `sample_mid`, :817-832, :1026-1028, :1049 (doc); polylines_tests.rs:68, :146-147; mend_tests.rs:731, :782, :929; railPolylines.ts:12, :22 (sim stride check), :105, :132, :142, :164-178, :202-204, :230-231; clockQueries.ts:22-23. All read the constant: only the two writers and `lineRailsOf` change | polylines.rs `LINE_PT_STRIDE` |
| row `across` (`off` follows it) | railPolylines.ts:165, :173, :179; protocolState.ts:493; trackStrokes.ts:90, :95, :132-135 `add`, :429 `LanePoints`; networkLines.ts:445, :455, :495, :510, :554 `bandPoints`, :567-590 `windowPoints`, :630 `joinLineAxes` (end axes only: unchanged), :1137-1139 `addAlong`, :1220 `rowStrokes`; unchanged, no `off`: networkEdges.ts:232-236, :632 (track), lineToolAhead.ts:79-81 (track-coloured preview), drawnJoins.ts:31-49 | railPolylines.ts `lineRailsOf` |
| band block (carries `off`) | bandConstants.ts:70-81, :96-105, :142-143, :150-154, :262, :331-336, :352-359; bandConstants.test.ts:51 (layout pin 20 to 22), :72; trackStrokes.ts:81, :95, :189, :207, :220, :229; strokeLod.ts:240, :263, :307; strokeGather.ts:8-21 `bindBands`, :107-108, :146, :155, :157; strokePost.ts:26; rendererStrokes.ts:215, :252, :259-260, :387, :398, :843; lineAhead.ts:74, :84, :210, :220, :228; renderer.ts:414. All by `BAND_STRIDE` or `BAND_ATTRS`: none change | bandConstants.ts `BAND_STRIDE`, `BAND_ATTRS` |
| `Strokes.lane`, 2 bytes (stays) | trackStrokes.ts:46, :79, :129-130, :187, :207, :221, :230; rendererStrokes.ts:209, :214, :245-250, :259-260, :387, :398, :842; strokeGather.ts:31, :57, :83, :104, :143, :149; strokeLod.ts:240, :259-261, :275, :306; strokePost.ts:26, :73; lineAhead.ts:74, :83, :96, :157, :210, :219, :228, :249, :365; lineAhead.test.ts:21, :31; drawnJoins.ts:41; pick.ts:163, :189, :200-201; crossoverPick.test.ts:20-21, :30, :99; strokeWidth.test.ts:89; renderer.ts:414; rendererShaders.ts:242, :352-354. None change | trackStrokes.ts `StrokeBuilder` |
| `lineSpreadPx`, `lineGrowth` | strokeWidth.ts:47-58; rendererShaders.ts:416-417; strokeWidth.test.ts:56-64, :170, :190, :527, :696, :703-704, :720 | strokeWidth.ts |
| a line stroke's place | rendererShaders.ts:498-513 (`off`, `axis`, lane and band shifts) | `STROKE_VS` |
Unchanged and why: trains (`run_samples`, true rails); picking (pick.ts reaches from the true rail, which the pull keeps
inside the drawn stroke: it moves at most W/2); drawnJoins.ts (models every stroke at its true rail, pair and one-track
alike, so it stays consistent); bare and blueprint track (true offsets, R38).

## Deletes
- L1: the per-vertex width chain written inline (now one function). L3: the middle's growth with `innerGap` for the white
  and the centre line. L2: ui-map's "Every track, line, train and pick point sits at the track's true place" (lines out).

## Track rule rows
L2: 0 added, 0 removed, 0 rewritten. R38 already reads "a line on or off a double stays inside the pair's stroke"; at
landing its "(target: T-7025)" goes and its code column gains strokeWidth.ts `lineOffPx`.

## What the player will see
Line view (Traffic too once T-6998 L2 has landed, with no extra code): at mid zoom a crossover, a one-way crossover, a split
into two singles and a station's approach all stay inside the line's outline, and where a line branches the branches start
at one point while they are as wide as the trunk, drifting to their own tracks as you zoom in. A lone line on one track of
a double sits up to half a line width toward the middle at z15-16.5, its track still under it (her 12-18 yes). Station
tracks and the tracks leading to them part at the same zoom. Close in nothing moves: lines are on their tracks as today.

## Not asked for
- Idea: trains on a pulled stroke could follow it so they sit centred in the line at mid zoom. It would break L4 (trains on
  their track), so not proposed for building.
- Refactor idea, no question: `a_lane` could move into the band block too, freeing an attribute and one buffer per set.

## Edit time, derived state, goals
- Edit time: one more number per line point, from `Rail::off_at`, already worked out inside `Rail::point`; no scan, cache
  or loop added. Memory: 4 bytes a stroke segment, track and line (band block 40 to 44 bytes), CPU and GPU.
- Derived state: none; the offset is sent with the points on every read and copied with the band block.
- Goals: L3 true as now worded. L1 kept (no width changes), L2 kept (branches share an end), L4 kept (trains on true
  rails, inside their line's stroke as on pair strokes today). Track goals untouched (drawing only).

## L2 production files
- trainworld/sim/src/track/wasm/polylines.rs#LINE_PT_STRIDE#sample_into#sample_mid#line_polylines
- trainworld/sim/src/track/wasm/polylines_tests.rs#t7025_one_track_rows_send_their_offset
- trainworld/app/src/workers/railPolylines.ts#LINE_PT_STRIDE#lineRailsOf
- trainworld/app/src/workers/protocolState.ts#DrawnLineRow
- trainworld/app/src/map/trackStrokes.ts#LanePoints#StrokeBuilder
- trainworld/app/src/map/networkLines.ts#bandPoints#windowPoints#addAlong#rowStrokes
- trainworld/app/src/map/bandConstants.ts#BAND_STRIDE#BAND_ATTRS#writeRailOff#RAIL_OFF_RANGE_M#bandDiffers#TRACK_TANGENT_GLSL
  (check fixes: `bandDiffers` compares the RAIL_OFF pair as it does COUNTS, so LOD never stretches a ramp's pull over a
  whole piece; TRACK_TANGENT_GLSL emits each attribute at its own size)
- trainworld/app/src/map/bandConstants.test.ts#* (the stride pin; index COUNTS + 1 by name, not `b.length - 1`; a
  `bandDiffers` case for rail_off)
- trainworld/app/src/map/trackStrokes.ts#StrokeBuilder also allocates `band` when only `off` is set (check fix)
- trainworld/app/src/map/strokeWidth.ts#lineOffPx#LINE_SPREAD_GLSL
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS
- trainworld/app/src/map/strokeWidth.test.ts#*
- trainworld/docs/ui-map.md ("Double track as its two tracks"), trainworld/DECISIONS.md (offset in the band block, the
  pull), trainworld/notes/T-5473-s5a.md (the line point layout)

## Tests and done
- L2, strokeWidth.test.ts (copy the T-6592/T-6998 spread loop): for lane 1 and 2.5, mute 1 and `MUTE`, cap 0 and 4, rail,
  tram, high speed, alone and in a 2-line ribbon, zoom 9-20 every 0.05: two one-track strokes at +o and -o, pulled by
  `lineOffPx`, cover exactly the pair stroke's outline in lane mode 0; the GLSL `lineOffPx` read from STROKE_VS matches the
  CPU one; the pull is 0 wherever `lineGrowth` is 1. STROKE_VS holds the pull line verbatim (as `LANE_SHIFT` is checked).
- L2, the sign: a one-track row at +2 m added to a `StrokeBuilder` forward and reversed: the stored offset times the
  `acrossAt` axis takes each segment end from its rail back to the piece's centre line (1e-6).
- L2, Rust `t7025_one_track_rows_send_their_offset`: `single_off_double(None)` (scenes.rs scene 6): the single leg's points
  send the end ramp's `off_at`; `double_line` with `one_way_stop` (as t7008): its one-track rows send ±2 m and its pair rows
  0; `four_track` sends 0. `check_strokes` and `check_i5` hold in each.
- Done: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts
  src/map/bandConstants.test.ts src/map/lineAhead.test.ts src/map/crossoverPick.test.ts src/map/ribbonSlots.test.ts
  src/map/strokePost.test.ts`;
  `node trainworld/checks/shader-varyings.mjs`; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`;
  `agent_cargo.py wasm`; `node trainworld/checks/track-rules.mjs`; `node trainworld/checks/gates.mjs --change fix`.
- Sweep (deciding check, UI budget): her Leeds save (artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save),
  z14-18 every 0.2, Line view, master beside after, at the spots of her pictures 1-10 (copy
  artifacts/trainworld/scratch/t6998/sweep.js). Name any frame where a one-track stroke leaves the pair's outline, branches
  don't share an end, or neighbouring zooms jump.

## Estimate
L2 about 200 changed lines (sim 20, its test 40, row plumbing 25, band block 15, pull and shader 25, TS tests 60, docs
15): one landing. Similar: T-7008 (+154/-7, sim and test, about 61 min), T-7004 (+68/-24, shader, about 45 min). L2 about
90 min with the WASM build and sweep, under the 120 cap. Builder: Gemini Neon (sim and app).

VERDICT: simplest (the offset rides in the band block, whose one stride owner every copier already uses; one stored
number per end makes 1, 2 and 5 a single shader rule)
