# T-7156 rest plan: her Tashkent save opens with no drawing banner

Planner p7168, 12-19, against master 73ed445cc (T-7156 landed in df9bdeebb, T-7148 in 3ac4c0460). Nothing here was run.
Paths are under `trainworld/` unless they say otherwise.

## For Anita first
- **Only the parted-rails banner needs work.** The 1.12 px gap no longer shows on master (worked out below). The 0.76 m
  "parted rails" banner is the banner check reading the wrong rail for a crossover drawn inside a pair; the drawing
  itself is right. So the fix is to the dev-only check, not to what players see. Nothing changes on the map.
- Goals: none made less true; this serves Lines 2 ("A line's drawn path has no gaps at joins, on any save") by making its
  check true to what is drawn. Track rules: 0 added, 0 removed, 0 rewritten (R37 and E19 rows unchanged).

## The 1.12 px gap at zoom 12 (pieces 15 -> 0) no longer counts
- T-7156's sweep must have run under the old rule (any gap over 1 px; its tree started before T-7148 landed, and under
  the new rule a 1.12 px gap at zoom 12 could not have been listed). T-7148's `joinGapPx` (app/src/map/
  drawnJoins.ts) counts a gap only past `max(1, 0.25 x line width)` in each view. At zoom 12 a train line is
  `3.9 x 1.3 = 5.07` px of ramp, times `LINE_K` 1.24: 6.29 px at scale 1 and 12.57 px at scale 2, so the bar is 1.57 px
  and 3.14 px. The gap there is a band-shift difference; at zoom 12 four metres is about 0.14 px, so the new spread
  allowance moves it by under 0.1 px. 1.12 px is under both bars.
- Not proven at the closer views: there the new allowance can be smaller than the old one, and the small-scale view's
  bar is 1.33 px. So the run below reads the banner rows on master first.

## The 0.76 m parted rails (pieces 13 -> 13): cause
- Crossover 13 runs between tracks 2 and 3 of the 4-track piece 11. T-7156 cuts its row where 2 and 3 pass 7 m apart
  (`cut_rows`, `pair_crossings` in sim/src/track/wasm/polylines.rs). Before the cut it is drawn inside the 2+3 pair
  (`stroke_groups`, `crossover_between`); after it, it pairs with track 2 itself (rows 2 and 13).
- The app draws a crossover inside a pair along its own points (`networkLines.ts` adds an `F_PAIR_XO` stroke for every
  row `pairCrossovers` lists, `lpts: row.pts`, lane 0). But `drawnEnd` (drawnJoins.ts) works out every row's rail as its
  stroke's middle plus half the stroke's lane toward the row. For the row before the cut that gives track 3's rail (the
  2+3 pair is 7 m wide), not the crossover's; after the cut it gives the crossover's. 0.76 m is how far the crossover lies
  from track 3 at the cut. The line covers the crossover's rail on both sides (one stroke covers 7 m, `PAIR_COVER_M`), and
  the drawn-gap check on the same two ends passes.

## Simplest model and invariant
- **Invariant: the parted check reads each row's rail end from the stroke that draws that row's own track.** A row
  `pairCrossovers` lists (a crossover drawn inside a pair) is drawn along its own points, so its rail end is its own end
  point. Every other row keeps today's reading: its stroke's middle plus half the lane toward it.
- One owner: `pairCrossovers` (app/src/workers/railPolylines.ts) already decides which rows get their own `F_PAIR_XO`
  stroke; the check takes its answer instead of a second test.
- **Why nothing simpler:** not cutting crossover rows at 7 m would bring back the wide pair strokes T-7156 removed (her
  approved E19). A looser `I5_JOIN_M` (0.5 m) would hide real parts everywhere. Leaving it leaves a banner on her save.

## Changes, by file and function
- **app/src/map/drawnJoins.ts**
  - `drawnJoinBreaks`: per line, the set of rows `pairCrossovers(lr)` lists (computed once per line, not per row).
  - `drawnEnd`: takes whether its row is in that set; if so, its rail point (`px`, `py`) is the row's own end point
    (`rx`, `ry`). The stroke's shift and spread (the drawn-gap measure) stay on the pair stroke, as now.
  - Check while there: whether any `rowSegs` entry can point at an `F_PAIR_XO` segment (they are appended after
    `rowSegs` is filled, networkLines.ts "Appended last"). If none can, `drawnEnd`'s `F_PAIR_XO` lane branch is dead and goes.
- **app/src/map/drawnJoins.test.ts**: one case, built like the existing ones: a crossover row drawn inside a 7 m pair
  meeting the same crossover's next row drawn by a crossover-and-host pair. Its rails read 0 m apart; the same two ends
  read as two pair rows (today's rule) give the gap to the outer track, so the test shows which rule ran.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `drawnEnd` | app/src/map/drawnJoins.ts:50 | drawnJoins.ts:105 (`drawnJoinBreaks`, the only caller) |
| `drawnJoinBreaks` | app/src/map/drawnJoins.ts:96 | app/src/workers/clockInvariants.ts:44 |
| `pairCrossovers` | app/src/workers/railPolylines.ts:49 | app/src/map/networkLines.ts:1187, :1285; drawnJoins.ts (new) |
| `joinGapPx` (unchanged) | drawnJoins.ts:85 | drawnJoins.ts:120; drawnJoins.test.ts:31-66 |

## Deletes
- `drawnEnd`'s `F_PAIR_XO` lane branch, only if the check above shows no row's segments are `F_PAIR_XO`.

## What the player will see
Nothing on the map. Players never see the banner (dev check). Her Tashkent save opens with no drawing banner. No
changelog item (diagnostic only), no player text.

## Not asked for
- None.

## Edit time
- None. `pairCrossovers` runs once per checked line inside the dev-only banner check, as networkLines already runs it.

## Derived state
- None.

## Production files
- `app/src/map/drawnJoins.ts#drawnEnd#drawnJoinBreaks`
- `app/src/map/drawnJoins.test.ts#*`

## Done, fixture, budget
- First, on master's build before editing: open `artifacts/trainworld/scratch/d-tash/trainsworld-tashkent-day-1.save`
  with `play.mjs` (paused) and read `tw.invariants()`. Expect the 13 -> 13 parted row only. If the 15 -> 0 drawn gap is
  still there, stop and report its worst view and size (the plan then needs widening).
- Then: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/drawnJoins.test.ts`;
  the same save again on the tree: `tw.invariants()` empty at opening, and one screenshot each at z15, z16 and z17 on
  piece 13's cut (`g.state.trackPoint({ edge: 13, ... })`, as `artifacts/trainworld/scratch/t7156/sweep.mjs` does) showing
  the line on the crossover unbroken. If the line visibly jumps at the cut, the drawing is wrong, not the check: stop and
  report. `node trainworld/checks/gates.mjs --change fix`.
- Budget row: "App logic" (typecheck plus one game run). No benchmarks.

## Estimate and builder
- Similar: T-7148 (same file, +59 -27, about 32 min launch to land).
- About 25 lines plus one test case: **30-40 min**, Gemini Neon.

VERDICT: simplest
