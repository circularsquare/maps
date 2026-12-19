# T-7104 plan: a line keeps its width past an island platform

**Call made mid-build, 12-19 07:40 (orchestrator, answering t7104's question 1):** Do the plan's sweep sheet (a change to how lines are drawn always gets the zoom sweep every 0.2 from 14 to 18, which overrides the one-screenshot budget) and its named tests. Save the sheet as artifacts/trainworld/T-7104/island-sweep.png or in your scratch folder if that is refused. Add your own changelog item in your tree with tools/changelog.py add; the landing merges it. Question: "Plan calls for one comparison sheet of 42 crops plus four named TS tests and a baseline strokeWidth run. Brief says one screenshot and no extra measuring, and lists changelog/next.json under t7102. I would do the plan sheet in scratch and named tests, and add the required independent changelog item in my own tree. OK or restrict to one shot and leave changelog to landing?"

**Call made mid-build, 12-19 07:56 (orchestrator, to t7104):** Visual review: artifacts/trainworld/claude-reviews/t7104-visual.md (FAIL on the sheet, not the code): the sheet shows no master/after difference and doesn't frame an island approach outside the station box (east side cut off, no trains), so the change is unverified. Redo the sweep at a spot where master visibly widens the line at an island (the plan's z15.2+ trams / z15.6+ rail range), framed so both sides of the island stretch and the stretch itself are in view outside the station box, with trains running, master beside after at every 0.2 from 14 to 18. If Berlin's island has no spot where master widens, say so and pick another save from docs/test-scenes.md that does. Save it as before and report.

**Call made mid-build, 12-19 07:58 (orchestrator, answering t7104's question 1):** You can reopen it yourself: node trainworld/checks/play.mjs start <the Berlin save> --port 6149 (with your own Vite on 6149 running; restart that first if it stopped). An open game stops by itself after --idle minutes unused (30 by default), which is likely what happened; pass --idle 60 if your inspection is slow. Question: "The hosted game on 6149 disappeared during read-only Berlin inspection. play.mjs status --port 6149 reports no games open. Please restart the hosted game so I can capture the required running comparison. I will continue preparing the check."

**Call made mid-build, 12-19 07:59 (orchestrator, answering t7104's question 2):** Understood. End this run now with a short report (what you have, Fate: left: sweep sheet still to capture); I'll resume you at once, and the runner hosts a fresh game on resume. Question: "Worker rules explicitly forbid play.mjs start or own Vite, as processes started in a tool call die with it. The game vanished within one minute of a successful read so not idle. Please restart externally or resume me with a new hosted game if unavailable."

**Call made mid-build, 12-19 07:59 (orchestrator, to t7104):** Resumed with a fresh hosted game. Capture the sweep sheet the visual review asked for (artifacts/trainworld/claude-reviews/t7104-visual.md): a spot where master visibly widens the line at an island, both sides and the stretch framed outside the station box, trains running, master beside after every 0.2 from 14 to 18. Save it to your scratch folder and report with Fate.

Written 12-19 against master 8e2fa25fd (T-6592 L2 landed: `WIDTH_CHANGES` in strokeWidth.ts and its loop in
strokeWidth.test.ts; T-7087 2f91a602e and T-7025 3cf521f8d in the same shaders). Read only; nothing run. Paths under
`trainworld/app/src/map/` unless they say otherwise.

**Approval (goal L3, 9b).** Goal L3: "Lines get as close to covering their own track as they can, spreading out only
where they would overlap." This plan makes L3 less true beside island platforms. Her call that settles the trade, ask
a-2026-12-18-12 (12-18): "yes this is fine probably", to trains up to 2 px outside a double's line at zoom 15.3-16.5.
Her 12-14 on this spot: "gets thinner whenever nearish an island platform". Land with `--goal-ok a-2026-12-18-12`.

**Read first: where this goes past what she said yes to (9c).**
- Her yes named **2 px on a plain double**. Beside an island the tracks are further apart, so trains show further out.
  From the geometry at the Berlin scale (4 m = 2.8 px at z15; a train 3 m wide on its true track), just before the
  double starts to widen: a 10 m island (2.5 pitches, the usual one) puts trains about **4.6 px** outside a train
  line's edge and **3.4 px** outside a tram line's; the widest islands seen (20 m, 5 pitches, Middleton in T-7087) put
  trains wholly beside the line, about 12 px out. The sweep below shows the real figures; the orchestrator judges
  whether her yes covers them, or shows her the sheet before landing.
- "Same width as either side" holds until double track starts to widen (z16.1 trains, z15.7 trams at Berlin). From
  there an island's two tracks part wider than a plain double's because they really are further apart: that is the
  `parting` entry (geometry), unchanged.

## Simplest model and invariant
- **Invariant:** a built line on two tracks adds `g x growth` to its width (g its tracks' spacing on screen, growth
  `lineGrowth`), so until 4 m on screen reaches 4/7 of the line's width it is the single-track width whatever the
  spacing; `WIDTH_CHANGES` has no island entry and the loop proves it.
- **The fault is one term.** `lineSpreadPx` takes `max(g x growth, g - W, 0)`; the floor `g - W` is the only thing
  that widens a line beside an island (T-6900, "keep both rails inside"). Drop it and the spread is `g x growth x
  (1 - ribbon)` (g and growth are never negative, so the `0` goes too). Everything else already reads that one owner:
  the pair stroke (`strokeEnd`), singles leaving a double (`lineShiftPx`, T-7025), one-way arrows, picking, the join
  check, tram wires, high speed's middle, T-7087's crossover colour gate. Each follows with no edit of its own.
- **Why nothing simpler works:** keeping the floor is today's bulge (up to 43% wider at a 10 m island). Moving the
  drawn tracks together at islands breaks R38 ("each track draws at its true offset") and L4. Capping the floor
  at some width is a second rule beside `lineGrowth` with a number nobody chose.
- **Plain doubles are untouched:** at one pitch `g - W` never beats `g x growth` (below G = W it is negative, from
  there growth is 1), so the T-5878 pair row cover check (lane 1) and I5's half-pitch allowance stay sound.
- **Track rules:** 0 rows added, 0 removed. R38 ("one width per view, zoom and kind; a line on or off a double stays
  inside the pair's stroke") gets truer and still holds: a single leaving an island track starts inside the stroke.

## Changes
- **strokeWidth.ts `lineSpreadPx` and `LINE_SPREAD_GLSL`:** spread is `g x growth x (1 - ribbon)` in both twins;
  the doc comment loses "never less than keeps both rails inside W". The width argument stays in the signature this
  landing (TS renames it `_W` for `noUnusedParameters`), so no caller changes: dropping it reaches `lineShiftPx`'s
  `loneW` and its call in TRAIN_VS, which T-7086 is editing (follow-up below).
- **strokeWidth.ts `WIDTH_CHANGES`:** delete the `coverTracks` entry; the header comment is unchanged.
- **strokeWidth.test.ts, spread loop (the T-6592 L2 / T-6998 L1 block):** the "rails outside stroke" assertion
  applies to lane 1 only. This changes a test's expected result for lane 2.5, by her call a-2026-12-18-12 named in
  the task; the builder doesn't stop for it. Nothing else in the file changes: the other lane-2.5 loops (transparent
  centre, spread, ribbon) compute their expected values from `lineSpreadPx` and follow it.
- **strokeWidth.test.ts, "one width along a line's way" loop:** no edit. Must show it passes with three entries; a
  case it now fails is a real width change master doesn't explain: report it, add no entry.
- **docs/ui-map.md "Widths and double track":** the `WIDTH_CHANGES` sentence drops "covering widely spaced rails";
  the double-track paragraph drops "never narrower than covers both rails" and names the gap: beside an island
  platform the tracks and trains show past the line until it starts to widen (goal L3, accepted a-2026-12-18-12).
- **Changelog:** one raw item, `--fix`, map area, e.g. "Lines keep their width past island platforms, instead of
  widening to cover both tracks." No in-game strings.

## Readers, from a search (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `lineSpreadPx` / `LINE_SPREAD_GLSL` | rendererShaders.ts:288 (STROKE_VS include), :305 (`strokeEnd` loneSpread), :1527 (TRAIN_VS include); oneWayMarks.ts:425; bandConstants.ts:481, :485; drawnJoins.ts:74; strokeWidth.test.ts:82, :92, :205, :227-228, :587, :763-764, :779, :1044, :1051; bandConstants.test.ts:178-180, :234 | strokeWidth.ts |
| spread via `lineShiftPx` (doubleMidPx term) | rendererShaders.ts:355 (STROKE_VS); oneWayMarks.ts:475; pick.ts:218-219; drawnJoins.ts:78. Not reached: rendererShaders.ts:1549 (TRAIN_VS) and networkEval.ts:375 pass doubleMidPx 0, so trains don't move | bandConstants.ts |
| spread via `pairW` / `innerGap` | rendererShaders.ts:306, :316, :320, :330, :332, :347; T-7087 gate :555-558; line gap :630; high speed middle :637-645; tram wires :656, :659 | rendererShaders.ts `strokeEnd` |
| `WIDTH_CHANGES` `coverTracks` | strokeWidth.ts:136-139; strokeWidth.test.ts:809, :815; docs/ui-map.md:122 | strokeWidth.ts |
| rails-inside assertion | strokeWidth.test.ts:775 | strokeWidth.test.ts |
| cover clause in the docs | docs/ui-map.md:149-150 | docs/ui-map.md |

Not edited: rendererShaders.ts, networkLines.ts, terminalBays.ts, pick.ts, bandConstants.ts, any sim file.

## Deletes
- strokeWidth.ts: the `g - W` floor and the `0` clamp in `lineSpreadPx` and `LINE_SPREAD_GLSL`; their doc clause; the
  `coverTracks` entry of `WIDTH_CHANGES`.
- strokeWidth.test.ts: the lane-2.5 half of the rails-inside assertion.
- docs/ui-map.md: "covering widely spaced rails" and "never narrower than covers both rails".

## What the player will see
Beside an island platform a line now stays the width it has on the double track either side, in Line and Traffic
view alike, where master swelled it to cover both tracks (at Berlin: from z15.6 trains, z15.2 trams at a 10 m
island, from z14.6 and z14.2 at the widest, until double track starts to widen at z16.1 and z15.7). The two grey
tracks and the trains on them show either side of the line there. Crossovers between an island's tracks stay grey
until the line opens its see-through gap, where master drew them in the line's colour at wide islands (the same
T-7087 rule: no gap, no colour). Through an island's station box the line is as thin as through any other box.
Closer in nothing changes: the line opens into its two tracks as before.

## Not asked for (one question each; out of the build)
- Ask (closes the L3 gap this files): beside an island, draw the line as one stroke per track, each a single's width,
  from the zoom the tracks are a line's width apart, so trains sit on the line again? Each stroke keeps one width,
  but the line takes about twice the room there. I'd leave it unless the sheet bothers her. Filed either way per
  the goals rule: line map-look, "Lines cover the tracks beside an island platform" {goal:L3}, P4 unless she says.
- Refactor, no question: after T-7086 lands, drop `lineSpreadPx`'s unused width argument and `lineShiftPx`'s
  `loneW` (it only fed it) from STROKE_VS, TRAIN_VS, oneWayMarks, pick, drawnJoins and the tests; about 15 min.

## Edit time and derived state
- Edit time: a shader formula loses one `max` term. No new work per edit, frame or preview; no scan.
- Derived state: none.

## Production files
- trainworld/app/src/map/strokeWidth.ts#lineSpreadPx#LINE_SPREAD_GLSL#WIDTH_CHANGES
- trainworld/app/src/map/strokeWidth.test.ts (the spread loop's rails-inside assertion; top-level code, no functions)
- trainworld/docs/ui-map.md ("Widths and double track")
- Overlap with t7086 (networkLines.ts#buildLines, rendererShaders.ts#TRAIN_VS#PROBE_VS, terminalBays.ts): none of
  those files is edited. TRAIN_VS pastes `LINE_SPREAD_GLSL` at runtime but calls `lineShiftPx` with doubleMidPx 0,
  so its output is unchanged and there is no text to merge. strokeWidth.test.ts reads STROKE_VS as text: if T-7086
  lands first, rebase before the test run. Its ui-map.md edits are in the train sections (~:825), not :120-152.

## Tests and done
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts src/map/bandConstants.test.ts src/map/drawnJoins.test.ts src/map/crossoverPick.test.ts`
- `node trainworld/checks/gates.mjs --change fix`
- Stop rules: the one-width loop passes with three entries (`parting`, `stationBox`, `plannedDouble`), and the
  T-5878 pair row check prints the same worst rail margins as master's run of it in the same tree (run it first).
- **Sweep (budget row "UI, text, CSS": typecheck plus this one sheet, no benchmarks).** Her 12-14 Berlin save
  `artifacts/trainworld/scratch/orchestrator/berlin/trainsworld-berlin-day-2.save` (docs/test-scenes.md), opened with
  `node trainworld/checks/play.mjs start <save> --port <yours>`, Line view, camera on an island stop of the purple
  tram line she pictured (`tram-width-a.png` beside it; an island is a stop whose platform picture shows one
  platform between two tracks). If that save has none, the T-6592 plan's `artifacts/trainworld/scratch/t6900/berlin.save`
  at Friedrichstrasse; say which. Zoom 14.0 to 18.0 every 0.2, one shot each, as in
  `artifacts/trainworld/scratch/t6998/sweep_berlin.js`: **first on the untouched tree (master), then after the
  edit**, the same camera. One sheet, master beside after per zoom: `artifacts/trainworld/T-7104/island-sweep.png`.
  No new invariant banner on the save after the edit (play.mjs lists them).

## Estimate
- Similar: T-6592 L2 (+35/-1) 5.7 min Astra; T-7084 (+6/-3) 8.7 min Astra; the sweep adds a save load and 42
  shots, about 10-12 min.
- About 10 lines changed plus the sheet: **about 25 min**. Builder: Astra (app only, brief's choice).

VERDICT: simplest
