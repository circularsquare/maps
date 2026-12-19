# T-7156 rest plan: her Tashkent save opens with no drawing banner

Planner p7168, 12-19, against master 73ed445cc (T-7156 landed in df9bdeebb, T-7148 in 3ac4c0460). Nothing here was run.
Paths are under `trainworld/` unless they say otherwise.

**Widened 12-19 after t7156b's first step** (artifacts/trainworld/scratch/orchestrator/T-7156-t7156b-notes.md): master
still shows 6 drawn-gap breaks at z15-15.8 besides the parted rails, so the plan now covers both.

## For Anita first
- **Two faults, one landing if the second is where the code points.**
  - The 0.76 m "parted rails" banner is the check reading the wrong rail for a crossover drawn inside a pair; the drawing
    is right (t7156b's screenshots at z15-17, artifacts/trainworld/scratch/t7156b/p13_z15.png). Fix the check.
  - The drawn-gap breaks are real, at least the worst: in t7156b's p15_z15.8.png the line's band has a visible step of a
    few pixels at the reported spot, where a pair stroke meets the same line's two separate rows. Fix the drawing.
- Goals: none made less true; this serves Lines 2 ("A line's drawn path has no gaps at joins, on any save") and Lines 3.
  Track rules: 0 added, 0 removed, 0 rewritten. R39 ("each line shifts from the mean of its occupied rails") already
  says where the two rows belong; this makes the code follow it.

## Fault 1: the 0.76 m parted rails (pieces 13 -> 13): the check is wrong
- Crossover 13 runs between tracks 2 and 3 of the 4-track piece 11. T-7156 cuts its row where 2 and 3 pass 7 m apart
  (`cut_rows`, `pair_crossings` in sim/src/track/wasm/polylines.rs). Before the cut it is drawn inside the 2+3 pair
  (`stroke_groups`, `crossover_between`); after it, it pairs with track 2 itself.
- The app draws a crossover inside a pair along its own points (`networkLines.ts` adds an `F_PAIR_XO` stroke for every
  row `pairCrossovers` lists, `lpts: row.pts`, lane 0). But `drawnEnd` (app/src/map/drawnJoins.ts) works out every row's
  rail as its stroke's middle plus half the stroke's lane toward the row: before the cut that is track 3's rail, after
  it the crossover's. 0.76 m is the crossover's distance from track 3 at the cut.
- **Invariant: the parted check reads each row's rail end from the stroke that draws that row's own track.** A row
  `pairCrossovers` lists has its own end point as its rail end; every other row keeps today's reading. `pairCrossovers`
  stays the one owner of which rows get their own stroke.

## Fault 2: the six drawn gaps: the drawing is wrong (to confirm per spot)
| # | Pieces | Worst | What meets there (from the code) |
|---|---|---|---|
| 1 | 15 -> 15, run 1 | 3.73 px, z15.8 | a pair and the same line's two rows, at a 7 m cut inside piece 15 |
| 2, 3 | 23 -> 23, runs 0 and 1 | 3.72 px, z15.8 | the same, piece 23 |
| 4 | 11 -> 11, run 0 | 3.50 px, z15.8 | the same, piece 11 (beside crossover 13's cut) |
| 5 | 15 -> 0, run 1 | 2.82 px, z15 | pair on 6.16 m piece 15 meeting the two rows of 16.3 m piece 0, at the joint |
| 6 | 0 -> 1, run 0 | 2.82 px, z15 | the same at piece 0's other joint |
- **Why the check and the shader agree on a step:** both place a stroke end with `lineShiftPx` (bandConstants.ts) from the
  stroke's band. At the cut the rails are exactly 7 m apart, and with no ribbon the pieces match: the pair sits on the
  middle with spread `lineSpreadPx(7 m)`, and each row is pulled by its `shared_mid` (3.5 m) less half the same spread.
  So without a ribbon the outlines are equal (the T-7025 proof in strokeWidth.test.ts). All six worst views are at z15-15.8,
  where ribbons fade in (`bandOn` between 0 and 1). There the pair stroke is one ribbon member, while the two rows of the
  same line come with their own slots and count as more than one (`band.n > 1`). That makes `inRibbon` 1, so their pull
  to the middle is weighted by `1 - bandOn` and a slot shift is added. The pair gets the full pull and a pair edge instead.
  The two sides then sit differently by up to about half a gap: 3.5 m is about 3.7 px at z15.8, which matches the 3.5-3.73 px.
- **Invariant: one line's rows on the two tracks of a split double are one ribbon member at the mean of those rails (R39),
  the same member and place as the pair stroke they continue.** So across a pair cut or a pair-to-rows joint, slot,
  member count and pull are the same on both sides at every zoom.
- **Owner:** where the band columns (`Strokes.band`: slot, metres, `COUNTS`) are built for a line's strokes. A line's rows
  on two tracks of one piece must get the line's one slot and count once, as its pair stroke does. Find the writer of
  `COUNTS` and the slot per stroke (from `bandAt`'s reads back to the builder: app/src/map/ribbonSlots.ts `placeAt`,
  lineBands.ts, networkLines.ts) and give the line one member there. No change in the sim, the shader or the check.
- **Why nothing simpler:** a looser gap threshold hides a step she can see. Keeping wide pairs (no 7 m cut) undoes her
  approved E19. Making the rows ignore ribbons would make them jump when ribbons turn on everywhere else.

## Changes, by file and function
- **app/src/map/drawnJoins.ts** (fault 1): `drawnJoinBreaks` builds the set of rows `pairCrossovers(lr)` lists once per
  line; `drawnEnd` takes whether its row is in it, and if so its rail point (`px`, `py`) is the row's own end point
  (`rx`, `ry`). Shift and spread for the drawn gap stay on the pair stroke. While there: if no `rowSegs` entry can point
  at an `F_PAIR_XO` segment (they are appended after `rowSegs` is filled), `drawnEnd`'s `F_PAIR_XO` lane branch goes.
- **The band builder** (fault 2): the function that gives a line's strokes their slot and member count (named once
  found; candidates above). One line's rows on two tracks of one piece share its slot and count as one member.
- **Tests**
  - drawnJoins.test.ts: a crossover row drawn inside a 7 m pair meeting its next row drawn by a crossover-and-host pair
    reads 0 m apart.
  - The band builder's test file (bandConstants.test.ts or ribbonSlots.test.ts, whichever covers it): a line split from
    a pair into its two rows at a 7 m cut gets the same slot and count on both sides, and `joinGapPx` reads no gap there
    at the fold views (z15-16). Fixture: copy the shape of piece 15 on her save (a pair, then two rows on 7 m+ rails).

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `drawnEnd` | app/src/map/drawnJoins.ts:50 | drawnJoins.ts:105 (`drawnJoinBreaks`, the only caller) |
| `drawnJoinBreaks` | app/src/map/drawnJoins.ts:96 | app/src/workers/clockInvariants.ts:44 |
| `pairCrossovers` | app/src/workers/railPolylines.ts:49 | app/src/map/networkLines.ts:1187, :1285; drawnJoins.ts (new) |
| `lineShiftPx` (unchanged) | app/src/map/bandConstants.ts:467 | rendererShaders.ts:354, :1561; drawnJoins.ts:78; pick.ts:218-219; oneWayMarks.ts:475; networkEval.ts:351 |
| `bandAt` (reads the band columns) | app/src/map/bandConstants.ts:179 | drawnJoins.ts:71 and the shader's twin; the builder adds the writer's readers once found |

## Deletes
- `drawnEnd`'s `F_PAIR_XO` lane branch, only if dead as above.

## What the player will see
At z15-16 on a double whose tracks part past 7 m, the line's band no longer steps where its single stroke splits into a
line on each track; it narrows smoothly. Her Tashkent save opens with no drawing banner. One changelog fix item (map).

## Not asked for
- None.

## Edit time
- None per edit: the band columns are built when line strokes are built today; the change is which member a row joins.

## Derived state
- None new. The band columns are already derived per line build.

## Production files
- `app/src/map/drawnJoins.ts#drawnEnd#drawnJoinBreaks`, `app/src/map/drawnJoins.test.ts#*`
- The band builder file `#` its slot and count function (named in the report), and its test file.

## Done, fixture, budget
- **First, on master before editing** (t7156b did the banner read; this adds the pictures and numbers): her save
  `artifacts/trainworld/scratch/d-tash/trainsworld-tashkent-day-1.save`, paused. For each of the six breaks, one
  screenshot at its worst zoom centred on its spot (lngLats in the t7156b notes), cropped and enlarged, plus the two ends'
  parts at that view (slot, metres, rail offset, `n`, pair edge, spread, from `drawnEnd(...).at(view)`).
  - Every break with a visible step and the slot or count differing, as predicted: build fault 2 at the band builder.
  - A break with no visible step: that one is a check fault; name which term the check reads differently from the shader.
  - Some other term differs (for example `metres` or the rail offset): stop and report it before editing.
- Then: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/drawnJoins.test.ts` and the
  band builder's test; the same save on the tree: `tw.invariants()` empty at opening; the six spots again at the same zooms
  plus piece 13's cut at z15, z16, z17, beside master's. If any line visibly jumps or steps, stop and report.
  `node trainworld/checks/gates.mjs --change fix`.
- Budget row: "App logic" (typecheck plus one game run; the before and after shots are that run). No benchmarks.
- **Split rule:** if the band builder's change is more than about 60 min of work, land fault 1 alone and report fault 2's
  owner and numbers as a new task.

## Estimate and builder
- Similar: T-7148 (drawnJoins.ts, +59 -27, about 32 min launch to land), T-7025 (band and stroke code, 115 min with reviews).
- Fault 1 about 25 lines; fault 2 about 40-60 lines plus a test: **70-90 min**, Gemini Neon.

VERDICT: simplest (if the first step confirms the band count; otherwise the report names the real term)
