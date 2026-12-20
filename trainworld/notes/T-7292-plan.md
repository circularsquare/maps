# T-7292 plan: two `across` edits leave rails drawn 2 m apart

Written 12-20 against master 820048e91, from notes/T-7292-diagnosis.md and a read of the code named below. Nothing here
was run. Paths are under `trainworld/`.

**Before anything else**
- **T-7254 does not touch drawnJoins.ts.** Tree t7254's change (`git diff HEAD`) is rendererShaders.ts (`strokeCorner`,
  the shader's corner), strokeWidth.test.ts, docs/ui-map.md and changelog/next.json. `bandViews` and `drawnEnd` are as
  on master, and its notes say "`drawnJoins.ts` checks endpoints only". So there is no shared file and no rebase. This
  task can land before or after T-7254.
- **Not proven by reading.** Every path I traced puts both sides of a join on the same rail: a lone row's stroke is its
  own points with lane 0, so its rail end is its sim end exactly; a pair member's end is the pair middle plus half the
  lane, which the sim's `check_strokes` (polylines_tests.rs) holds to its rail. So the 2.00 m comes from a number I
  can't see without the failing rows. The same "2.00 m (pair)" shows in T-6544 (arc join, pieces 5 -> 4) and T-6899
  (Korea, pieces 9664 -> 9663), so it is one fault, and HALF_GAP_M (2 m, half the track pitch) is in it.
- Nothing here differs from her ask, makes a goal less true, or adds a refusal.

## Simplest model and invariant
- **Invariant (R37, E19): at every join of a line's consecutive rows, each row's drawn rail end is its own sim end
  (`row.pts`), within I5_JOIN_M (0.5 m).** i5Breaks already holds the two sim ends together, so checking each side against
  its own sim end is the same promise, and says which row is off.
- **One rule for "the rail a stroke draws nearest a point":** the stroke end, moved half its lane gap along its across
  axis toward the point. The sim's test check (`nearest_half`, polylines_tests.rs) and the app's `drawnEnd` both use it.
  The app's copy differs in two inputs: its axis is the one `joinLineAxes` wrote at the joint and `acrossAt` turned to the
  segment, and its lane is the built stroke's `Strokes.lane`.
- **Why nothing simpler:** a 2.00 m signature has only three sources, each with one owner. The step 1 read picks one:
  - **(a) The sim's pair end doesn't straddle the row's end.** `sample_mid`'s first or last point and lane put no rail on
    the member's own end. Owner: `stroke_groups` / `pair_fits` in sim/src/track/wasm/polylines.rs, which formed a pair or
    took a member at a window the member doesn't share. This shape slips past `check_strokes` only because no scene has a
    turnback crossover beside a node station.
  - **(b) The app's built stroke differs from its sim stroke row at that end.** Its end point, lane or axis is not the sim
    row's. Owner: `rowStrokes` / `joinLineAxes` in app/src/map/networkLines.ts: the `rowSegs` mapping, or the joint
    axis rewrite.
  - **(c) Both agree with the row, and `drawnEnd` reads the wrong thing.** It picks the wrong stroke end or side, or
    misses an own-rail row (as T-7156's 0.76 m did). Owner: `drawnEnd`, app/src/map/drawnJoins.ts.
- Storing each row's drawn rail end in the sim would make the check compare the sim with itself, so it would stop
  checking the drawing. The one-rule fix in the owner that step 1 names is the simple one.
- **Track rules:** adds 0 rows and removes 0. The rows enforced are R37 and E19 (I5).

## Changes
1. **Step 1, the deciding read (about 10 min).** Run the setup with play.mjs: paused NYC, `across` at
   [-73.89, 40.74] and [-73.89, 40.76], `km: 1`. While it runs, add a log in `drawnJoinBreaks` for each parted join. Per
   side (p, q) it records:
   - drawnBy; the stroke's flags (pair or not); `isPairCrossover`; the row's piece and the stroke row's piece;
   - laneVal at the picked end and which end was picked;
   - `|x - r|`, `|px - r|` and `(r - x)·axis`, in m;
   - the sim stroke row's own end point and lane (`lr.strokes[drawnBy].pts`, `.lane`), and `|that end - x|`.

   The row whose `|px - r|` is 2.00 m is the faulty side. If its sim stroke row's end already misses r by 2 m, it is (a).
   If the sim row is right and the built stroke isn't, it is (b). Otherwise it is (c). Write the records into notes/T-7292.md
   and delete the log.
2. **The fix, in that one owner:**
   - **(c)** `drawnEnd` reads the row's rail end by the one rule above, from the stroke that draws that row's own track.
     That reading may be the row's own end, as for an own-rail crossover. `drawnJoinBreaks` reports `|px - r|` per side,
     naming the row, in place of `|a.p - b.p|`.
   - **(b)** `rowStrokes` / `joinLineAxes` keep the sim stroke row's end point, lane and across axis at each row end
     unchanged. A joint may turn the axis only where both sides are the same kind (pair to pair, lone to lone).
   - **(a)** `stroke_groups` admits a member only where the pair's two rails straddle that member's own ends, the rule
     `check_strokes` already asserts. No new rule.
   - In every case the per-side report from (c) lands too. It is one line and makes the next banner name its row.
3. **Stop rule:** if step 1 shows none of (a)-(c), or more than one owner, stop and report the records. Don't patch two
   places.

## Readers, from a search (file:line on master)
| Thing | Defined | Readers |
|---|---|---|
| `drawnEnd` | app/src/map/drawnJoins.ts:50 | drawnJoins.ts:111, :112 (`drawnJoinBreaks`, only caller) |
| `drawnJoinBreaks` | drawnJoins.ts:102 | app/src/workers/clockInvariants.ts:44; drawnJoins.test.ts:103, :135, :142 |
| `joinGapPx`, `BandView`, `DrawnEnd` | drawnJoins.ts:91, :11, :22 | drawnJoins.ts:127; drawnJoins.test.ts:7-71 |
| `HALF_GAP_M` | app/src/map/trackStrokes.ts:421 (set by `setDrawParams` :428) | drawnJoins.ts:65; networkEdges.ts:202-203; networkMarks.ts:180; trackStrokes.ts:443, :562; strokeWidth.test.ts:686 |
| `isPairCrossover` | app/src/workers/railPolylines.ts:48 | railPolylines.ts:59 (`pairCrossovers`); drawnJoins.ts:111-112 |
| `joinLineAxes` | app/src/map/networkLines.ts:672 | networkLines.ts:1284 (`rowStrokes`, only caller) |
| `rowSegs` | networkLines.ts:1252 | drawnJoins.ts:51; networkLines.ts:1284 (`joinLineAxes`) |
| `stroke_groups` / `sample_mid` | sim/src/track/wasm/polylines.rs:875 / :70 | polylines.rs:1148 / :1174 (`line_polylines_by`, only callers) |
| `check_strokes`, `nearest_half` | sim/src/track/wasm/polylines_tests.rs:232, :150 | polylines_tests.rs:393 (`check_i5`), :187 (`check_drawn_joins`) |

One owner each: the check is `drawnEnd`; the built stroke is `rowStrokes`; the pair and its members are `stroke_groups`.
Only one of them changes.

## Deletes
- Step 1's log, before the report.
- Under (c): the `|a.p - b.p|` comparison and its `HALF_GAP_M` import, if the one rule reads the gap from the stroke's
  lane times the sim pitch already there. No old path is kept beside the new one.
- No old system is replaced, so nothing else goes.

## What the player will see
Nothing in the game itself. On 8800 and dev builds, the red "I5 parted rails" banner stops showing for a line laid
across built track like this. Where a join really is apart, the banner names the row that is off. If step 1 finds case
(a) or (b), the line's stroke at that join is drawn on its rail at close zoom, where it was up to 2 m off before. No new
player text, and no changelog item unless (a) or (b) moves a visible stroke; then one `--fix` item in area schematic.

## Edit time and derived state
- **Edit time ok.** The check stays one pass over a line's rows. A fix in `stroke_groups` or `joinLineAxes` keeps their
  per-line loops; no whole-world scan and no new per-edit work.
- **Derived state: none new.** The built strokes are already rebuilt per line from `line_polylines`.

## Test and fixture
- **Regression, by owner:**
  - **(b) or (c):** a drawnJoins.test.ts case built from step 1's dumped rows, shaped like case 10 (the Tashkent cut). It
    must read 0 m parted on both sides, and a control row moved 2 m must still report.
  - **(a):** a polylines_tests.rs test that runs `check_i5` and `check_drawn_joins`. The shape is the across edit's:
    `chain(api, None)` (docs/test-scenes.md) cut to two double pieces, three 200 m stations placed on its nodes with the
    station tool, then the line set with trains so the turnback crossovers are laid. It must show the join within
    I5_JOIN_M where master shows 2 m.
- **Done:** `npm run check --prefix trainworld/app`; `npx vite-node src/map/drawnJoins.test.ts` from trainworld/app;
  under (a), `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `agent_cargo.py wasm`. Then one
  play.mjs rerun of the two across edits on the worker's own Vite: no I5 banner. Then
  `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** App logic (typecheck plus one game run); "Trip figures, sim" without `--full` if (a). No benchmarks.

## Production files
- `app/src/map/drawnJoins.ts#drawnEnd#drawnJoinBreaks`
- `app/src/map/drawnJoins.test.ts#*`
- `notes/T-7292.md`
- Only if step 1 names them (gates.mjs lists the extras, one line why):
  - `app/src/map/networkLines.ts#joinLineAxes#rowStrokes` (b)
  - `sim/src/track/wasm/polylines.rs#stroke_groups#pair_fits` and `sim/src/track/wasm/polylines_tests.rs#*` (a)
- Overlap: none with t7254. Check the "taking" marks for networkLines.ts and polylines.rs before (a) or (b).

## Estimate and builder
- About 40-50 min of one Astra worker: 10 min for the read, 15-20 min for the fix and test, 10-15 min for checks and the
  NYC rerun. Under (a), add about 15 min for the WASM build and the Rust suite.
- Similar runs: T-7156's drawnEnd own-rail fix (t7156c, +22/-9 lines), and the T-7156 rest landing (+233/-117).
- Builder: Astra (the brief's pick). Gemini Neon is the usual for track work, and either fits a fix this size.

VERDICT: simplest once step 1 names the side. Reading the code can't tell which of three numbers carries the 2 m, so
the plan has one 10-minute read before the one-owner fix.
