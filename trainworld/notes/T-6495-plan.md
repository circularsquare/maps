# T-6495 plan: lines are pushed apart on the map, never pulled together

**Call made mid-build, 12-16 07:18 (orchestrator, answering t6495's question 1):** Landing 1 only. Landing 2 gets its own task with a sheet for Anita; name its title, context and goal in your report and I'll file it. Checks: typecheck, the three TS suites the plan names (they guard what you change), and one screenshot of the Seoul Guro/Onsu spot at medium zoom, beside master's at the same view. No sweep, no benchmarks. Question: "Plan says Landing 1 T-6495 and Landing 2 new task with sheet for Anita before landing. Confirm this run is landing 1 only as I recommend, or both? Budget says typecheck and one screenshot, plan also names three TS suites, sweep and Seoul game. I recommend three TS suites and one Seoul screenshot, no sweep or benchmarks here. Confirm scope and checks please."

**Call made mid-build, 12-16 07:53 (orchestrator, to t6495):** Both reviews failed (visual: artifacts/trainworld/claude-reviews/t6495-visual.md; code: artifacts/trainworld/gemini/t6495-review.md). The diagnosis in your tree, notes/T-6495-diagnosis.md, names the causes. Fix all four: include 1- and 2-track rail offsets in pairSums (rowOffsets/meanRail) so the corridor order holds; use s*sum/K for K===1 in placeAt's snapshot; refresh ribbon.rails on lineBands' sameUsed fast path; guard empty pairs.get(q) in planOf. Then rerun the three TS suites and typecheck, and retake the Guro screenshot at the same view beside master's. The approaches outside the station box must look like master's (no bulge, pinch or crossing, no blotchy band) while lines inside stay on their tracks. Ask with question.py before changing any test's expected result.

## Settled (12-14, wins over the text below)
- **Look A.** Anita: "zoomed far out the current look is nice. so i think A." Far out (zoom 15 and out) must look like today: as many bands, as wide. She wasn't sure
  what the options meant, so landing 2's sheet goes to her before it lands.
- **The Traffic view** keeps one band per line.
- **Both landings' briefs** carry the four fixes in notes/T-6495-check.md item 5 and its T-6201 notes (railOffAt goes there; restore it or read its replacement).

Written 12-14 against master 34d1a55d0. No game, build or test was run. Her Seoul save
(`C:\Users\anita\Downloads\trainsworld-seoul-day-26.save`, 12-14 09:30) was read once through the built WASM for the track figures
below. App paths are under `trainworld/app/src/map/`.

## What happens today
The rule she states is already the stored rule on 8800 (T-6163, T-6238): `ribbonSlots.ts#placeAt` moves a line off its track only
as far as its neighbours need at the zoom in view. It starts from the wrong places:
1. **Every line on a piece counts as being on the piece's centre line.** `RibbonPlace.off` is per piece. `bandPoints` then
   takes each stroke from its rail back to that centre (`TrackShift`, T-5262, T-5265).
2. **A line has one slot**, at the mean of its pieces (`members`), so a line out on one track and back on another is pulled
   to one place, even with another line running between its two tracks.
3. **Real tracks only come back close in**: `rendererDraw.ts` scales the whole shift by `1 - lanes.grow`, 4 m going from 4 to 7 px
   (about zoom 15.9 to 16.7 in Seoul). That is the spreading she sees.

| Station | Pieces and tracks, m from the centre line | Why it bunches |
|---|---|---|
| Guro (node 192) | One piece (167), 11 tracks, centre line between the two northwest tracks. L0 on +2 and -12, L1 on -2 and -16, L2 on -30 and -44 | The platforms push everything southeast, so the centre is at the northwest edge. Cause 1 |
| Onsu (node 350) | One piece (293), 4 tracks. L1 on +12 and -12, L2 on +2 and -2 | Both lines average to 0. Cause 2, and fixing cause 1 alone changes nothing |

## Her rule, and the one change to the reading
The brief's reading (gap = the larger of the real distance and the width needed) holds at Onsu. Taken literally at Guro it shoves
every line of the station sideways whenever two are tight, which breaks her 12-11 rule (a line leaves its track only for lines in its way).
**So: a line sits on its own track, and moves only as far as needed to leave one band between it and its neighbour.**
Two lines can end up nearer than their tracks only when others push, and never closer than touching
(Guro's 10 m gap at zoom 15.9: 10 px real, 7.1 px drawn).

## Invariant
**At zoom 15.5 and closer, each stroke is on its own rail plus the least push that leaves one band between different lines, in
the order the rails lie on the ground. At zoom 15 and out each line is one band, pushed from the middle of its own tracks.
Between the two, its place runs straight from one to the other. All of it is one stored function of the zoom per stroke.**

- **Pushed from where:** its own rail. Metres are stored from the rail, so an unpushed stroke stores 0.
- **Lines sharing one track:** side by side around that track, as today (her 12-11: "lines side by side is still desired").
- **A line on both tracks of a pair:** its strokes on tracks one spacing (4 m) apart are one unit. Pushed, the unit is one band on
  the pair's middle, as on a plain double. Not pushed, each stroke is on its rail.
- **A line on tracks further apart:** one unit per track. Two units of one line next to each other need no gap.
- **More lines than fit:** the group grows evenly both ways around its mean, as today.
- **Bare tracks between lines:** stay visible. They take no room.
- **Close in (4 m over 4 px):** today's fold onto the rails stays. From zoom 15.5 it can only take back a push.

**Why nothing simpler works:** one band per line at its true middle (landing 1 alone) leaves Onsu as it is. One band per track at
every zoom is look B below. Moving today's fold further out slides lines that overlap, with no push.

## Looks for her
Pixels from the piece's centre line at 6.9 px a band, worked out from the rule and the save:
| Zoom | Guro's real tracks | Today | A, my pick | B |
|---|---|---|---|---|
| 14 | 0 to -12 | 3 bands, 6 to -6 | 3 bands, 1 to -10 | 5 places, 9 to -14 |
| 15 | 1 to -23 | 3 bands, 7 to -7 | 3 bands, 0 to -20 | 8 to -23 |
| 15.5 | 2 to -33 | 7 to -7 | 5, -2, -9, -16, -22, -33 | as A |
| 15.9, hers | 2 to -44 | 7 to -7 | 3, -3, -11, -17, -30, -44 | as A |
| 17 | 4 to -93 | on the tracks | on the tracks | on the tracks |

Onsu at 15.9, real tracks at 12, 2, -2, -12: today 3 and -3. A and B: L1 at 12 and -12, L2 in the middle. At 14, A is 2 bands and B is 3.
- **A: bands follow their tracks from zoom 15.5 in, one band per line from 15 out.** Far zooms keep today's widths.
- **B: bands follow their tracks at every zoom.** Nothing slides across, but far out a line on two tracks is drawn twice with
  other lines between, so a four-track trunk is 1.5 to 2 times as wide at city zooms.

## What the player will see (look A)
- **Far (15 and out):** as many bands as today, as wide. At stations whose platforms sit to one side, the group is over its
  own tracks (Guro's moves southeast).
- **Between 15 and 15.5:** a line on two separated tracks parts from one band into two. One of them may slide across another line.
- **Medium (15.5 to about 16.7):** Guro: the first four strokes side by side, up to 2 px off their tracks at 15.9, then L2's two
  on their own tracks. Onsu: L1 on the two outer tracks, L2 down the middle. At every island platform, lines go around it on their two tracks.
- **Close (about 16.7 and in):** as today.
- **Worse:** up to twice as many bands at medium zoom where lines share wide track, so more map is covered. At 15 to 15.5 lines
  cross each other while zooming. A line alone on a quad's outer tracks is two strokes from 15.5 in, where T-5265 kept it one.
- Changelog (schematic, fix): "Lines stay on their own tracks at medium zoom where a station has many tracks".

## Cost: no new work for the GPU
A place that is straight between a few zooms is what T-6404's bend table holds. The hand-over is two more bends a knot (at the
zoom 15 and 15.5 band widths), and the pushes inside 15.5 are bends as now. Strokes, trains, chevrons and picking read it
through one evaluator with its GLSL twin. Zooming rebuilds nothing, and the function has no step in it.
Along a line, a changed set or order of units is a new walk, so it eases over the existing 250 to 800 m S-curve.

## Landing 1, T-6495: lines are placed from their rails (about 90 min)
- **ribbonSlots.ts** `SlotStroke` gains its track (a pair stroke names both). `coverOne` and `covers` keep it. `placeAt` adds each
  stroke's rail offset to its piece's, and returns metres from the stroke's own rail. A line alone on a piece takes its own tracks' middle
  as its band from 15 out, and joins today's fold until landing 2.
- **ribbonSlots.ts `lineSlots` joints:** ends meet where their rails meet (`JOINT_M`), a pair end meeting either rail, not merely at one
  node. An anchor pins a place on the ground, and each end restates it from its own rail. This is the risky part.
- **networkLines.ts** `planOf` names the track. `bandPoints` and `linePoints` stop subtracting the centre line.
- **networkEdges.ts** `railOffAt` is the one source of a rail's offset. If T-6201 removed it with the train samples, it stays for this.
- **lineBands.ts** pair sums add the two lines' mean rail offsets, or Guro's approach sorts by line number where the centre lines
  coincide. `EdgeFp` holds the edge's rails object, so a platform push marks the edge changed.
- **Pack off (published builds):** rails count as 0 from the centre, so it draws as before.

## Landing 2, new task: one place per track from zoom 15.5 in (about 90 min, after landing 1)
- **ribbonSlots.ts `placeAt`:** the merge loop becomes one function taking places and the gap each neighbour needs (1 band, or 0 within a
  line). It runs twice: lines in the walk's order (today's), and units in ground order, ties in the walk's order.
  Contact is the difference of means over the difference of mean gaps. Equal gaps never merge.
- **Joining them:** the zoom-15 tangent and everything further out come from the lines, everything inside 15.5 from the units. A unit's pair
  closes onto its middle over the same pitches as the width ramp. The ramp ends at the smaller of the units' contact
  and the larger of (the lines' contact, zoom 15's pitch).
- **Walk identity** includes the units in order. Traffic's ribbons and recipes still come from the lines.
- **`sweepKnots`:** the thinning pitches gain 15.5 and 16.
- **bandConstants.ts:** a knot may now pass `RADIX`'s 127 bends and throw on a 32-track walk: raise it to 180 (two counts still fit
  Int16), shader and TypeScript from the one constant. `bandBounds` takes the largest value at the bends instead of summing them,
  or culling and picking reach too far.
- **Sheet before review:** both stations, A and B, at 14, 15, 15.2, 15.5, 15.9, 16.4 and 17. The two hand-over zooms are judged by eye.

## Readers, from a search
```
ribbonSlots / SlotStroke  networkLines.ts:12 902 1123 1128 1148 1150 1156 1226  network.ts:11 136  ribbonSlots.ts:29 86 88 95 176 198 431
RibbonRead / place        lineBands.ts:19 45 1213 1227  ribbonSlots.ts:36 266 324
linePoints / TrackShift   networkLines.ts:366 379 429 494 1103 1111  strokeWidth.test.ts:262
railOffAt                 networkEdges.ts:126  networkLines.ts:814 815
knotBand                  bandConstants.ts:394  networkLines.ts:447 477
bandAt                    pick.ts:190  drawnJoins.ts:17  oneWayMarks.ts:82  trafficBands.ts:160 161  networkEval.ts:374 (own, for trains)
                          checks t1799-bands:105 t2222-band-sweep:39 42 61 t3157-look:67
bandEnd / curveShift      rendererShaders.ts:374 375 1393  oneWayMarks.ts:467
sampleOnStroke            networkLines.ts:797  trafficBands.ts:222
bandBounds                pick.ts:159  renderer.ts:250
RADIX                     bandConstants.ts:63 144 203 218 273 323
```
Owner of a line's place: `placeAt`. Evaluator: bandConstants.ts. Trains, chevrons, ahead strokes, picking and hover follow with no
edit. Station boxes already cover the drawn rails, and dots read no bands. The schematic uses none of it.
**The Traffic view** keeps one band per line at every zoom, measured from its own tracks after landing 1.

## Deletes
- `TrackShift`, `trackShiftOf`, `NO_BAND`, the centre-line subtraction in `bandPoints`, `linePoints`' track argument
- `strokeWidth.test.ts`'s T-5265 case that a lone line folds to the centre line, replaced by its new place

## Not asked for
- Should the Traffic view follow the tracks too? Its bands are as wide as their riders, so it needs its own layout.

## What her words change
- **T-5265** (12-03, one width on every shape of piece): now only from zoom 15 out where a line's tracks are apart.
- **T-6148** (12-11, one order along a ribbon): inside 15.5 the ground's order, so lines cross where their rails do.
- **R39** "around one middle per place": rewritten to the invariant. Its "side by side on one track" stays.
- **T-6147** (12-11, off their tracks only for lines in the way) is kept, and now true inside a piece.

## Edit time and derived state
- No whole-world scan. Rail offsets are read once per 25 m sample per redrawn line, cached by rail. The merge runs twice a place.
- Derived state: the kept line slots, as now. One new input, rails, synced through `EdgeFp`. `?patch=check` compares them.
- **Stop rule:** `edit_bench` and `perf_bench` NYC, tree and master in one run (orchestrator's builder). Stop if the edit wait or memory
  is outside master's own spread, or line segments grow over the 10% T-6403 was held to.

## Done
- **ribbonSlots.test.ts, landing 1:** shapes with no rails off centre equal master at every stored pitch. Guro's piece gives means -5, -9
  and -37. Two track strokes meeting a pair stroke join at one place. A platform push redraws its lines, and kept equals whole.
- **Landing 2:** Onsu and Guro give look A's places. No stroke moves unless a neighbour is within a band. Different lines are at least one
  band apart at every pitch inside 15.5. No step across pitches at 15, 15.5 and each merge. At 15 and out, landing 1's drawing.
- `npm run check --prefix trainworld/app`, bandConstants, strokeWidth and ribbonSlots tests, `checks/t2222-band-sweep.mjs` against master's counts.
- One game run on a copy of her save: both stations, a train on each line on its stroke, a click picking the line under it.
- `node trainworld/checks/gates.mjs --change fix`. Docs: ui-map.md "Lines sharing track side by side" and "Each track at its own offset", R39, DECISIONS.md.

## Production files
```
trainworld/app/src/map/ribbonSlots.ts#SlotStroke#ribbonSlots#coverOne#context#lineSlots#sweepKnots
trainworld/app/src/map/networkLines.ts#bandPoints#linePoints#buildLines
trainworld/app/src/map/networkEdges.ts#railOffAt
trainworld/app/src/map/lineBands.ts#lineBands#bands
trainworld/app/src/map/bandConstants.ts#bandBounds#bendWriter
trainworld/app/src/map/ribbonSlots.test.ts
trainworld/app/src/map/bandConstants.test.ts
trainworld/app/src/map/strokeWidth.test.ts
trainworld/docs/ui-map.md
trainworld/docs/track-rules.md
trainworld/DECISIONS.md
```

## Order and limits
- **First:** T-6480, then T-6201, which rewrites how trains read strokes in networkLines.ts. T-6473 is in. T-6477 edits `makeSamples` in the same
  file: before or after, not at the same time. The handoff also holds T-6495 until the release branch is cut.
- **Players see it only once `PACK_LINES` goes on in published builds**, which waits for her word (DECISIONS T-6163).
- **Left as is:** tracks on different pieces count as beside each other by their centre lines, so two lines on neighbouring outer tracks of
  two wide stations may overlap a little.

## Estimate
Two landings of about 90 minutes, review 15 to 20 each. Same files: T-6403 logged about 50 agent minutes, T-6404 landed 95 minutes after
it, and T-6238 205 minutes after that with its reviews, so either landing can run over. Builder: Astra, which built those, not Neon: the joints are where a quiet mistake would survive.

VERDICT: simplest for look A. Look B drops the hand-over, but the Traffic view reads the zoom-15 place from the same record and
needs one band per line there, so B has to store that place separately. It saves little.
