# T-7029 plan: the drawn join check measures ends where the shader draws them

**Mid-build call (orchestrator 19, 12-18 22:15), from T-7025's close check (artifacts/trainworld/review/close-check-T-7025-2026-12-18.md, goal L3):** a 1-track line sits on its track's drawn centreline. The only pull is the one that keeps a one-track line inside a 2-track pair, so a 1-track piece is pulled only at an end that meets a double (`Rail::end_meets_double` in `Rail::pull_off_at`); a lone single, eased or not, is never pulled. This is the 12-18 20:40 call (2-track pieces plus end ramps) made exact, not a new case.

Check fixes, 12-18 18:35 (orchestrator 17, from notes/T-7029-check.md item 5; her 12-18 "keep this drawing code simpel and
reuse things where possible"):
1. `lineShiftPx` and `LINE_SHIFT_GLSL` call `ribbonPull` inside, so oneWayMarks.ts and STROKE_VS stop calling it themselves;
   the tests run over `(bandOn, slot, metres, width, zoom)`. Where this plan passes an already-pulled `toMidPx`, read that.
2. The new drawnJoins.test.ts opens with a comment pointing at its doc heading (`// docs/ui-map.md "<heading>"`), so
   `checks/track-rules.mjs` accepts it.
3. `drawnEnd`'s pair edge follows STROKE_VS exactly: only when shared and not a blueprint line, `TRAM_WIDTH` for trams, and the
   unscaled line width (never `line * on` passed on into `lineShiftPx`).

Written 12-18 against master 455a24eb8, by the agent that diagnosed the breaks (notes/na-i5-gaps-2026-12-18.md). I reran
`drawnJoinBreaks` once in the clock worker on her North America save (38 breaks on master) and nothing else. Paths are
under `trainworld/app/src/map/` unless they say otherwise. Serves Goal L2 ("A line's drawn path has no gaps at joins, on
any save"): the check that guards L2 stops crying wolf. One landing, app only. Builder: Astra.

## Simplest model
- **Invariant:** I5's drawn check puts each line stroke end where STROKE_VS puts it: its polyline point plus
  `lineShiftPx` along its joint axis. The CPU function and its GLSL twin are checked equal by a test. Two consecutive
  ends meet within 1 px, plus the difference of their rows' half track spacings (a stroke covering rails ±h meets one
  covering ±h').
- **Why this is the fault:** `drawnEnd` adds a pair end's rail offset (`rail * (1 - bandFraction(on * widthLoss))`) on
  top of band metres that `ribbonSlots.ts` `valAt` already measures from each stroke's own base (the middle for a pair,
  the rail for a single). Close in, alone in its ribbon, a line gets 2 m (or 4.6 m on a pushed-apart double) counted
  twice. The shader adds no rail term (rendererShaders.ts:508-512). Worked out the shader's way, all 38 joints meet
  within millimetres at all six views the check samples.
- **The allowance is the rule T-5852 already set for the Rust I5** ("a join that touches a pair row may be up to half the
  track pitch further away"), made general as |hA - hB|. `h` is what `drawnEnd` already reads (`lane / LANE_ONE *
  HALF_GAP_M`): 0 on a single, 2 m on a plain double, 4.56 m on line 223's. It is enough because strokeWidth.test.ts
  already proves a pair stroke covers both its rails at every zoom (`lineSpreadPx`'s floor `g - W`). That covers the
  case T-6900's rail term was written for: the `K === 1` pin (`ribbonSlots.ts` `lineSlots`) leaves a lone line's single
  at its rail and the pair on its middle, h apart. That is R38's "a line on or off a double stays inside the pair's
  stroke", and it gets its own test case. Both pair ends: 0 allowed. Both singles: 0 allowed.
- **One function placing a line stroke end:** `lineShiftPx(bandOn, slotPx, toMidPx, pairEdgePx, capScale)` in
  bandConstants.ts beside `ribbonPull`, with `LINE_SHIFT_GLSL` as its twin. It is the shader's one formula
  `bandOn * (slotPx + toMidPx + 0.5 * pairEdgePx) * capScale`. STROKE_VS calls it for both branches: Traffic passes
  `u_width.x * a_wmul` as the slot and 0 pair edge, cap 1. `oneWayMarks.ts` chevrons call it too (0 pair edge, cap 1),
  folding a third copy. `drawnEnd` calls the CPU one with the band values it already reads. `pairEdgePx` comes from
  the existing `pairExtra` twin with `lone` from `linePx` + `lineSpreadPx`/`lineGrowth` (CPU twins strokeWidth.test
  already pins). Cap 1: the check samples no station box, as today.
- **Why nothing simpler works:**
  - Dropping the rail term alone makes the `K === 1` joints (common: every lone line leaving a double) read 2 m gaps.
    The allowance is needed, and |hA - hB| is the plainest form of it.
  - Widening the `K === 1` pin to "alone at this zoom" can't work: `n` changes with zoom, and metres are stored once per
    stroke.
  - Keeping the check's own copy of the shader formula, without the GLSL twin, is how it drifted (T-6900 changed both
    by hand). Her 12-18: "keep this drawing code simpel and reuse things where possible".
- **How T-7025 L2's pull goes through it:** the pull `(lineOffPx(o) - o) * (1 - bandShare)` is one more term of the
  same end position. T-7025 L2 adds a `pullPx` argument to `lineShiftPx` and its twin (not under `bandOn`). It reads
  `o` from `a_rail_off` in the shader and, on the CPU, from the band block reader it adds beside `writeRailOff`. So the
  check sees the pull the moment the shader draws it. The |hA - hB| allowance still holds after the pull (the pull moves
  a single toward the middle, never past it). T-7025 L2 may then tighten the pair-single case to "meets the pair's drawn
  rail, `side * pairW / 2`". That is its call, and a line in its plan.

## Track rules
0 rows added, 0 removed, 0 rewritten. R37 already names `drawnJoins.ts` `drawnJoinBreaks`. The allowance is the only
reading of R38 plus E19 together. R38's "(target: T-7025)" stays: T-7029 changes no drawing.

## Places that change
- bandConstants.ts: new `lineShiftPx` and `LINE_SHIFT_GLSL` (it calls `ribbonPull`, so it follows `RIBBON_PULL_GLSL`).
- rendererShaders.ts `STROKE_VS`: include `LINE_SHIFT_GLSL`; the band block's `off += axis * bandOn * (...)` becomes one
  call. `toMid` and `pairEdge` stay where they are computed. `capScale` is the existing `u_cap` factor, named.
- oneWayMarks.ts (chevron vertex shader): include the twin; its inline `u_band * (u_line * band.x + ribbonPull(...))`
  becomes the call.
- drawnJoins.ts:
  - `drawnEnd`: the `shift` closure returns `lineShiftPx` from `bandAt`'s slot and metres, the view's `on`, `width` and
    `perM`, and the pair edge. The end also carries its `h` (half spacing, metres). The rail term goes.
  - New exported `joinGapPx(a, b, view)`: the existing hypot, minus |hA - hB| times the view's px per metre, floored at 0.
  - `drawnJoinBreaks`: the max over `bandViews` uses `joinGapPx`.
  - `bandViews` returns what `pairExtra` needs (line width, band gap px from `bandGapPx`, lane `G`).
  - The `parted rails` check is unchanged (true rails, 0.5 m).
- Tests: strokeWidth.test.ts (verbatim call), bandConstants.test.ts (twin parity, fold the hand copy), new
  drawnJoins.test.ts (below).

## Readers (grep at 455a24eb8; owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| line stroke band shift (formula) | rendererShaders.ts:508-512 (STROKE_VS); oneWayMarks.ts:467 (chevrons); drawnJoins.ts:43-48 (`shift`); bandConstants.test.ts:151 (`stroke`, hand copy); strokeWidth.test.ts:123 (verbatim `u_width.x * slot + toMid + pairEdge * 0.5`) | new bandConstants.ts `lineShiftPx` / `LINE_SHIFT_GLSL` |
| `ribbonPull`, `RIBBON_PULL_GLSL` | bandConstants.ts:451-454; rendererShaders.ts:10, :288, :509, :1479, :1500 (trains, unchanged); oneWayMarks.ts:11, :420, :467; pick.ts:204-205; bandConstants.test.ts:144-154, :208 | bandConstants.ts |
| `bandShiftAt` (trains, CPU) | bandConstants.ts:456; drawnJoins.ts:4, :47 (moves to `lineShiftPx`); networkEval.ts:5, :375 (unchanged); bandConstants.test.ts:2, :153 | bandConstants.ts |
| `pairExtra` twin | bandConstants.ts:27-35; rendererShaders.ts:440; strokeWidth.test.ts:122-124 | bandConstants.ts |
| `drawnJoinBreaks` | workers/clockInvariants.ts:7, :44 | drawnJoins.ts |
| row half spacing `h` | drawnJoins.ts:41 (`lane / LANE_ONE * HALF_GAP_M`); trackStrokes.ts:416-422 `HALF_GAP_M` | trackStrokes.ts |
Not folded (left for the code health review): pick.ts:204-205 and networkEval.ts:375 keep their own band-shift
arithmetic (picking folds `bandOn` into both numbers; trains measure in metres).

## Deletes
- drawnJoins.ts: the rail term in `shift`, and its `bandFraction` import.
- bandConstants.test.ts: the hand-written `stroke` copy of the shader line (its readers compare against `lineShiftPx`).
- The inline shift expressions in STROKE_VS and the chevron shader (now the call).

## What the player will see
Nothing on the map: the shader draws exactly what it draws today. On 8800 the red track banner no longer lists "drawn
gap (banded)" at places where a line leaves double track onto single, as on her North America save. A drawn gap it
still lists is a real one.

## Not asked for
- Idea: `pick.ts` could call `lineShiftPx` too, so hovering reads the same function as drawing. A refactor, no
  question: proposed for the code health review rather than this landing, to keep it small.

## Edit time and derived state
- Edit time: none added. The check runs in the quiet invariant sweep, a few lines a tick. Per end it adds one
  `pairExtra` and one `lineSpreadPx` per view (6 views). No scan, no cache skipped, dev builds and 8800 only.
- Derived state: none. The check reads the stroke buffers the shader draws from.

## Production files
- trainworld/app/src/map/bandConstants.ts#lineShiftPx#LINE_SHIFT_GLSL
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS
- trainworld/app/src/map/oneWayMarks.ts#* (the chevron vertex shader's shift line and its GLSL includes)
- trainworld/app/src/map/drawnJoins.ts#bandViews#drawnEnd#joinGapPx#drawnJoinBreaks
- trainworld/app/src/map/drawnJoins.test.ts#* (new)
- trainworld/app/src/map/bandConstants.test.ts#* (twin parity; the T-2141 offsets loop reads `lineShiftPx`)
- trainworld/app/src/map/strokeWidth.test.ts#* (the pair-edge verbatim assertion becomes the call line)
- trainworld/docs/ui-map.md: one clause where the drawn-join check is described, if it is (grep `drawn gap`); else none

## Tests and done
- bandConstants.test.ts: `LINE_SHIFT_GLSL`'s body, read from STROKE_VS by regex the way strokeWidth.test reads
  `lineSpreadPx`, equals `lineShiftPx` over the existing T-2141 grid (bandOn, slot, metres, width, zoom) with pair edge
  0 and ±2 px and cap 0.5 and 1. STROKE_VS and the chevron shader each hold the call line verbatim.
- drawnJoins.test.ts, `joinGapPx` on hand-built ends shaped from her save (probe-out.json in
  C:\Users\anita\AppData\Local\Temp\claude\s\974538152855\scratchpad\na-i5\, line 1 pieces 270 -> 8016 at the close view):
  - A pair end (h 2 m, metres 0.559) meeting a single 2 m off (h 0, metres 2.561) reads 0 px.
  - R38's lone-single case: the same with metres 0 at both ends (the `K === 1` pin) is within the allowance.
  - Line 223's pushed-apart double (h 4.56 m) meeting its single reads 0 px.
  - Two singles whose drawn centres are 3 m apart at 1 px/m read about 3 px (a real gap is still caught).
  - Two pair ends 2 m apart read 2 px (no allowance between equal spacings).
- Stop rule: her North America save (C:\Users\anita\Downloads\trainsworld-north-america-day-856.save) opens on the
  tree's Vite with 0 "drawn gap" breaks, against master's 38 in the same run, read from play.mjs `knownInvariants`
  after the opening sweep. Any break left is listed with its joint, and the builder stops and reports it rather than
  widening the allowance.
- Done: `npm run check --prefix trainworld/app`;
  `npm run test:ts --prefix trainworld/app -- src/map/bandConstants.test.ts src/map/strokeWidth.test.ts src/map/drawnJoins.test.ts`;
  `node trainworld/checks/shader-varyings.mjs`; `node trainworld/checks/track-rules.mjs`;
  `node trainworld/checks/gates.mjs --change fix`.
  Budget row: App logic (typecheck + 1 game run, the stop rule's).

## Estimate
About 110 changed lines: twin 15, two shader call sites 10, drawnJoins 30, tests 55. Similar: T-7004 (+68/-24, shader
plus a test, about 45 min), T-7024 (+28/-26), T-7008 (+154/-7, about 61 min). About 60 min with the one game run on
her save (it takes about 2.5 minutes to open). Astra (app only).

VERDICT: simplest (one end-position function shared by shader and check through the existing GLSL/CPU twin pattern; the
only allowance is the half spacing difference the Rust I5 and strokeWidth.test already rest on)
