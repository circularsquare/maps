# T-7148 plan: the drawn gap banner counts only gaps a player sees

**Call made mid-build, 12-19 15:26 (orchestrator, answering t7148's question 1):** Orchestrator answer: keep the 1/4-width factor exactly as planned; no 0.26 (a factor tuned to one save's 0.005 px is a fitted number). But those 8 tram joins are pair-to-single joins, which are pair ends, and your task's plan gives pair ends their allowance: check that allowance is applied to them. If it is applied and they still trip, they are real by the settled rule: report them as such with one screenshot crop at z15.5 so it can be judged by eye. The 36 NA and 8 Tashkent wide-double gaps are T-7156's (landing soon): list them as expected, don't fix them here. Question: "On NA save, the 8 opening 2.00 px drawn-gap banners are tram pair-to-single joins (e.g. Line 202 in Amsterdam, pieces 7483->7484, kind 3 tram) at close(1) z15.5 where G=4 so growth=0 and S=0. A tram loneW is 8.58*1.24*0.75 = 7.9794 px, so 0.25*loneW = 1.99485 px, and a 2 m unpulled step (2.00006 px, 25.06% of width) trips the 25% threshold by 0.005 px. Also the other 36 NA gaps (5 px at Mestre 8113->8111 etc.) and 8 Tashkent gaps (12 px at Mirabad SW) are the wide-double gaps T-7147 deferred to T-7156 L2 (still in flight). Options: (A) keep the plan exact 0.25*loneW and report these 8 tram joi"

Planner p7148, 12-19, against master ed585c2ae, planned on the drawing T-7147 L1 leaves (notes/T-7147-plan.md: a row on a
double sends the metres to the middle of that double's two rails). Nothing here was run. Paths under `trainworld/app/src/`
unless they say otherwise. {after:T-7147} (L1; L2 changes nothing this check reads except through `lineSpreadPx`).

## For Anita first
- Track rules: 0 added, 0 removed, 0 rewritten. I5 ("drawn join") keeps its wording; this changes how the dev check
  measures it, not the rule.
- Goals: none made less true. Goal L2 ("A line's drawn path has no gaps at joins, on any save") is what the banner
  watches; it now counts the gaps that goal is about.
- Players never see the banner (dev Vite, 8800, `?invariants=1`), so nothing changes for them.

## Simplest model and invariant
- **Invariant: a drawn join is a gap when the two ends' drawn inks are apart by more than max(1 px, a quarter of the
  thinner line's width) at some view, after the part of one end that lies inside the other's drawn spread.**
  - Round caps make a sideways step and an along-track gap the same shape (two discs), so one threshold covers both. A
    quarter-width offset narrows the joined ink by about 3%, which nobody sees (T-7138); the 1 px floor keeps thin lines
    (trams, z12) honest.
  - The allowance is the shader's own: half the difference of the two ends' drawn spreads at that view,
    `0.5 * |S_a - S_b|`, `S = lineSpreadPx(lane * G, growth, loneW, 0)` (a single's S is 0). Today it is the true half
    spacing in metres (`|hA - hB| * perM`), which is wider than what is drawn below full growth, so a real step up to the
    half spacing hides, while a pair end whose segment lane reads 0 gets nothing (Line 4 at Mestre).
- **Diagnostics carry the banner rows**, from the one place the pill reads (`invariantBreaks`), with whether the check ran
  at all, so an empty list on a live build is not read as "no breaks".
- **Why nothing simpler:** raising the flat 1 px threshold to a bigger flat number misses real gaps on thin lines and still
  flags 2 px steps on fat ones; keeping the metres allowance and only adding the threshold leaves the check blind to the
  pull bugs T-7147 fixes.

## Places that change
- **map/drawnJoins.ts**
  - `drawnEnd`: returns, per view, its line width (`loneW`, from `view.line` and its own `lineK`) and its drawn spread `S`
    (the `lone` term already worked out for `pairEdge`), in place of `h`.
  - `joinGapPx`: subtracts `0.5 * |S_a - S_b|` instead of `|hA - hB| * perM`, and returns the gap and that view's threshold.
  - `drawnJoinBreaks`: reports "drawn gap" when any view's gap passes its own threshold; `size` is that view's gap (px), the
    detail names the view's zoom.
  - First, on her North America save, look at why Line 4's pair end at Mestre reads lane 0 (T-7138). If the shader draws
    that end with lane 0 too, the allowance is right as is. If the shader reads a lane elsewhere, `drawnEnd` reads it where
    the shader does (`strokeEnd`'s inputs, rendererShaders.ts:499-500); no second copy of the lane.
- **game/runtimeInvariants.ts**: new `invariantRows()`: each row without its example list, plus its worst example, as
  main.ts:1151 builds them today; main.ts's `tw.invariants` calls it (one copy).
- **game/freezeTrace.ts** `download.onclick` and `deliver`: loads `./runtimeInvariants` with the other two dynamic imports;
  the report gets `invariants: { on: INVARIANTS_ON, rows: invariantRows() }`. No static import, so the recorder stays small;
  not in diagnosticsExport.ts, which runtimeInvariants.ts already imports (a cycle).
- **trainworld/tools/diag_report.mjs**: prints a "banners" block after the save line: "banner check off", "no banners", or
  one line per row (inv, cause, count, since opening or found later, worst detail and size).
- **docs**: notes/T-4206.md (the diagnostics file's fields) gets the `invariants` entry, if it lists fields.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `joinGapPx` | map/drawnJoins.ts:84 | drawnJoins.ts:116; map/drawnJoins.test.ts:22, :26, :30, :34, :38 |
| `DrawnEnd.h` | drawnJoins.ts:61-62 | drawnJoins.ts:90 |
| `drawnJoinBreaks` | drawnJoins.ts:93 | workers/clockInvariants.ts:44 |
| `invariantBreaks` | game/runtimeInvariants.ts:23 | runtimeInvariants.ts:36, :54, :58, :75; main.ts:1151; ui/InvariantPill.tsx:17 |
| `tw.invariants` | main.ts:1151 | checks/lib/play.mjs:192 (`SEE.invariants`) |
| diagnostics report | game/freezeTrace.ts:91-116 | tools/diag_report.mjs |
| `lineSpreadPx` | map/strokeWidth.ts:153 | (read only here; T-7147's table has the rest) drawnJoins.ts:74 |

## Deletes
- `DrawnEnd.h` and the `HALF_GAP_M` import in drawnJoins.ts (if nothing else there reads it); the `gap > 1` literal.
- main.ts:1151's inline row mapping (moved to `invariantRows`).

## Tests
- map/drawnJoins.test.ts (`npm --prefix trainworld/app run test:ts -- src/map/drawnJoins.test.ts`), the T-7138 cases:
  - a single 2 px off a pair end on an 8.6 px line at the close view (Line 4 at Mestre) is not a gap;
  - a 3 px step on the same line is a gap; a 1.5 px step on a 4 px tram line is a gap (the 1 px floor);
  - a single pulled to `S_pair / 2` from a pair's middle (T-7147's drawing at growth 0.5) reads 0;
  - a single 16 px off (Line 5 at Mestre on master) is a gap.
  - Existing case 2 (a pair meeting an unpulled single 2 m off) now reads 2 px, under the 2.15 px threshold: its expected
    value changes, on purpose, with this plan. Cases 1, 3, 4, 5 keep theirs; if one moves, stop and report it.
- game/runtimeInvariants: a Node case (beside diagnosticsExport.test.ts) that two noted breaks come out of
  `invariantRows()` as one row with count 2 and the larger as worst.

## What the player will see
- Nothing. On 8800 the red banner names only joins with a step she could see; her "Download diagnostics" file lists the
  banner rows, and `diag_report.mjs` prints them.
- No player text, no changelog item (dev tooling).

## Not asked for
- Should the banner also show the zoom at which a gap is worst, so she can find it on the map? The detail will carry it;
  showing it in the pill is a one-line change.

## Edit time
- None added to edits. The sweep's cost per join is the same six views; per view one more `lineSpreadPx` per end.

## Derived state
- None.

## Production files
- `app/src/map/drawnJoins.ts#drawnEnd#joinGapPx#drawnJoinBreaks`
- `app/src/map/drawnJoins.test.ts#*`
- `app/src/game/runtimeInvariants.ts#invariantRows`
- `app/src/game/freezeTrace.ts#start`
- `app/src/main.ts#tw`
- `tools/diag_report.mjs#*`
- `app/src/game/runtimeInvariants.test.ts#*` (exists; the new case goes there)

## Done command and fixtures
- `npm run check --prefix trainworld/app`; `npm --prefix trainworld/app run test:ts -- src/map/drawnJoins.test.ts`
  and `src/game/runtimeInvariants.test.ts`; `node trainworld/checks/gates.mjs --change fix`.
- One game run on her saves (docs/test-scenes.md "Her saves"):
  `artifacts/trainworld/scratch/orchestrator/na-1219/north-america-day-861.save` and
  `artifacts/trainworld/scratch/d-tash/trainsworld-tashkent-day-1.save`, opened with `?diagnostics=1`, waiting for the
  opening sweep. Done when, on a tree with T-7147 L1 landed, both open with 0 drawn gaps, and the downloaded diagnostics
  file has `invariants.on: true` with the rows the pill shows (`diag_report.mjs` prints them).
- Stop rule: run the same two saves on master in the same run. Master's Line 5 Mestre gap (16.00 px) must still be
  reported by the new check on master's drawing (a real gap is never hidden); if it isn't, stop and report the view numbers.
- Budget: "App logic": typecheck and one game run; no benchmarks.

## Estimate and builder
- Similar: T-7090 (join check, +33 -9, 22 min), T-7029's check part (tdraw, +199 -146 across three tasks).
- About 90 lines: **45-55 min**, Gemini Neon.

VERDICT: simplest
