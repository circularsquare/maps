# T-6592 plan, landing 2: one list of every place a line changes width, and the test that holds it

Written 12-19 against master 1b45eb5c5 (after T-7087 2f91a602e, T-7025 3cf521f8d, T-7084, T-7090). Read only; nothing
run. Paths under `trainworld/app/src/map/` unless they say otherwise. Her words: 12-10 "this is like the 5th time ... a
more general fix"; 12-14 "gets thinner whenever nearish an island platform"; goal L1 "A line's width depends only on how
many lines run beside it". The earlier landing's plan is notes/T-6592-plan.md (its landing 1 became T-6955, its landing
2 became T-6998 landing 1, 080824a4a).

**Read first (for the orchestrator and Anita):**
- **The task's Context is stale.** The 10.7 vs 8.0 px step was per-track strokes pulled onto the middle beside one
  stroke of W + G. On master a lone built line on double track is one stroke of W + spread, spread 0 until 4 m on screen
  reaches 4/7 of the line's width (strokeWidth.ts `lineGrowth`, `lineSpreadPx`; T-6998 L1), and a line on two tracks is
  one pair row on any built piece (T-6955), across station splits (T-7008) and crossovers beside stations (T-7021).
  `strokeWidth.test.ts` already asserts single = double before growth. T-6176's Goal no longer keeps a step: the pair
  extra reads `lone = W + loneSpread` (rendererShaders.ts `strokeEnd`), the same lone width drawn.
- **This plan differs from her ask.** It changes no width on screen. What is left are four width changes along one line
  (below); two are her own earlier calls and one only goes by letting tracks show past the line (goal L3), so each goes
  to her as a question. The landing names all four in one list and makes the test fail on any fifth.
- **Goal conflict (9b), not built:** making the line one width near island platforms, her 12-14 spot, makes L3 ("Lines
  get as close to covering their own track as they can") less true. Quoted and asked below; nothing here changes it.
- No rule of hers and no Goal of T-6176 changes.

## What still changes a lone line's width on master (Line view, built, outside ribbons)
Figures at the 12-14 note's Berlin scale (4 m = 2.8 CSS px at z15); W = 10.64 px rail, 7.98 px tram from z15.
1. **Tracks pushed apart (islands, widened approaches; 2.5 to 5 pitches):** `lineSpreadPx`'s floor `g - W` keeps both
   rails under the stroke, so the line is max(W, g) wide. On an island it widens from z15.2 (tram) or z15.6 (rail),
   half a zoom before plain double track does, and is 43% wider by the time plain double starts to grow. This is
   what she now sees near islands: wider, where 12-14 it was thinner.
2. **Station boxes:** the line through a box is at most 30% of the box's white (`u_cap`, `TRACK_IN_BOX`, T-236, her
   "maybe the track on top of the station"), from z14.
3. **Planned double track:** a planned line fills blueprint's middle, which includes the full 4 m (`bpLine` in
   `strokeEnd`, T-331): G wider than the same planned line on single track at every zoom.
4. **Close in, parting:** from 4 m = 4/7 of W (z16.1 rail, z15.7 tram) a double grows into its two tracks, then they
   part. Geometry: close in two tracks are wider than one. No model removes it (earlier plan, "Left that no model removes").

## Simplest model and invariant
- **Invariant:** at every zoom, a built Line-view line's drawn outer width on any form it is sent in (one track, a
  split's taper, a double, tracks pushed apart, a crossover drawn in its colour, a station box, planned) equals the
  same line's width on plain single track outside boxes, unless an entry of one list, `WIDTH_CHANGES` in
  strokeWidth.ts, names the case; then the existing checks hold that entry's own formula. Lines beside it (ribbons) and
  the view (VIEW_DIFFERENCES) are outside this list: L1 and T-6998 already own them.
- **Entries (key, reason, predicate):** `parting` (on two tracks and 4 m past 4/7 of its eased width; T-6998),
  `coverTracks` (two tracks further apart than its width; L3, T-6900's pair covers both rails), `stationBox` (cap > 0;
  T-236), `plannedDouble` (planned and on two tracks; T-331). Predicates read only the case: lane, 4 m on screen, the
  eased unbanded width, cap, planned.
- **Why this is the general fix:** every relapse since 12-03 came from a new form tested alone (12-14 note: "checks
  each form alone ... never that the two come out the same width"). One loop over every form against the single, with
  one named list, fails on the next new form unless someone adds an entry with a reason. Same shape as T-6998's
  `VIEW_DIFFERENCES`, which stopped the Line-vs-Traffic drift.
- **Why nothing simpler works:** closing T-6592 with no code leaves its Goal's "with a test that checks it" undone and
  the next form unguarded. Changing a width instead (removing entry 1, 2 or 3) is hers to decide (questions below).
  Storing a per-line width on the CPU would add a second owner beside the shader's.
- **Track rules:** 0 rows added, 0 removed. R38 already says one width per view, zoom and track kind.

## Changes
- **strokeWidth.ts:** `WIDTH_CHANGES` and its case type beside `VIEW_DIFFERENCES` (same entry shape, no fields list:
  the whole outer width is the field). The header comment names it as the one home of a line's width changes.
- **strokeWidth.test.ts, new loop "one width along a line's way":** from STROKE_VS's own source through `drawnOf`, as
  the other loops. Kinds rail, tram, high speed x lane 0, 0.5, 1, 2.5, 5 x pair crossover flag (F_PAIR_XO) on and off
  x cap 0 and 4 x planned or built x muted or not x selected or not x zoom 9 to 20 every 0.05, every lane mode
  `laneModes(apart, "line"/"band")` draws. Must show: (a) drawn `w` equals the plain single's `w` (lane 0, cap 0,
  built, same mute and selection) wherever no entry's predicate holds; (b) every entry's predicate holds somewhere
  (an unused entry fails, as `VIEW_DIFFERENCES` keys do); (c) a failure names the fix: "add an entry to WIDTH_CHANGES
  with its reason (a visible one goes to Anita first), or draw it at the single-track width".
- Remove the spread loop's "double differs from single before growth" assertion: the new loop covers it without its
  `g <= loneW` escape. Its pairW, rails-inside and jump checks stay.
- **docs/ui-map.md** "Widths and double track": one sentence that the places a line's width changes are listed in
  `WIDTH_CHANGES` (strokeWidth.ts), and the four in plain words.

## Readers, from a search (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `WIDTH_CHANGES` (new) | strokeWidth.test.ts (new loop); docs/ui-map.md:120-150 | strokeWidth.ts |
| pattern copied, `VIEW_DIFFERENCES` | strokeWidth.ts:80-117; strokeWidth.test.ts:12, :798-800, :893-920 | strokeWidth.ts |
| single width `lineWidthEased` | rendererShaders.ts:307, :477; pick.ts:215; oneWayMarks.ts:474; bandConstants.test.ts:198; strokeWidth.test.ts:790-793 | strokeWidth.ts |
| growth `lineGrowth` | rendererShaders.ts:478; pick.ts:216; drawnJoins.ts:71; bandConstants.test.ts:202-203; strokeWidth.test.ts:756, :763 | strokeWidth.ts |
| spread and cover floor `lineSpreadPx` | rendererShaders.ts:305; drawnJoins.ts:74; bandConstants.ts:481, :485; strokeWidth.test.ts:205, :227, :763 | strokeWidth.ts |
| box cap `u_cap` | rendererShaders.ts:182, :307, :340, :451, :456, :485, :497; rendererDraw.ts:92, :263, :427, :976 | rendererDraw.ts |
| planned spread `bpLine` | rendererShaders.ts:306, :316, :411 | rendererShaders.ts `strokeEnd` |
| crossover colour `F_PAIR_XO` | networkTypes.ts:40; networkLines.ts:36, :1321; rendererShaders.ts:416, :420-421, :552-561 | networkLines.ts |
| assertion removed | strokeWidth.test.ts:775 | strokeWidth.test.ts |

Unchanged: no shader, renderer, networkLines.ts or sim file is edited.

## Deletes
- strokeWidth.test.ts: the single-vs-double-before-growth assertion in the spread loop (subsumed).
- TASKS.md T-6592's stale Context (orchestrator, at landing: `finish` or close; see below).

## What the player will see
Nothing changes on screen. Lines draw exactly as on master; the landing adds a list and a test.

## Not asked for (one question each; out of the build)
- Ask (goal conflict, her 12-14 spot): near an island platform the tracks are pushed apart, so a line there widens to
  keep both tracks under it (43% wider from about zoom 15.2 for trams, 15.6 for trains, half a zoom before plain double
  track). Keep that, or keep the line one width there and let the tracks and trains show past its edges by up to about
  2 px until plain double track starts to widen? I'd keep it unless the sheet below shows it reads as a bulge to her;
  her yes makes L3 less true there and needs its own landing (`lineSpreadPx`'s floor, about 30 min).
- Lines are narrower through station boxes (30% of the box's white, her T-236 call). Keep that?
- A planned line on double track is 4 m wider than on single track, filling blueprint's middle. Keep that?
- Idea: in `strokeEnd` the pair extra reads the unmuted lone width while the lone line is drawn muted, so two muted
  lines side by side are relatively wider than one muted line. One owner (`loneW`) would fix it; visible only with a
  line selected. Worth a small task?

## Edit time and derived state
- Test and list only: no new work per edit, frame or preview; no whole-world scan.
- Derived state: none. `WIDTH_CHANGES` is constant data read by the test.

## Goals
None made less true; nothing drawn changes. L1 stays untrue at the four entries, each named in the list with its
reason, never written as a rule in the docs: entries 1-3 wait on her answers above, entry 4 is geometry (L3).

## Production files
- trainworld/app/src/map/strokeWidth.ts#WIDTH_CHANGES#WidthCase
- trainworld/app/src/map/strokeWidth.test.ts#*
- trainworld/docs/ui-map.md
- Overlap: T-7086 (tree t7086) edits rendererShaders.ts `TRAIN_VS`/`PROBE_VS`, networkLines.ts, terminalBays.ts,
  rendererDraw.ts and ui-map.md near its train sections (around :825-832). This plan edits none of those code files and
  a different ui-map.md section, so it need not wait. strokeWidth.test.ts reads `STROKE_VS` and rendererDraw.ts as text:
  if T-7086 lands first, rebase before the test run.

## Tests and done
- Fixture: strokeWidth.test.ts's `env` / `drawnOf` harness; the T-6998 parity loop and its `allowedDiffs` as the template.
- `npm run check --prefix trainworld/app`;
  `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts src/map/bandConstants.test.ts`;
  `node trainworld/checks/gates.mjs --change refactor`.
- Stop rule: the new loop passes on master's shader unchanged. If (a) fails anywhere no entry explains, that is a real
  width change master draws: report the case and zoom, don't add an entry for it without asking.
- Budget row "UI, text, CSS": typecheck plus one sheet, for her island question only: master, Line view, her Berlin save
  (artifacts/trainworld/scratch/t6900/berlin.save, or comparison.save), the tram line beside an island platform and a
  plain double stretch of it, zoom 14 to 18 every 0.2 (her 12-17), from artifacts/trainworld/scratch/t6998/sweep_berlin.js.
  Saved as artifacts/trainworld/T-6592/island-sweep.png. No benchmarks.

## Estimate
- Similar: T-6998 landing 1 (+26/-11, the spread owner); T-6176b (+72/-35) 16 min Astra; T-7084 (+6/-3) 9 min Astra.
- About 70 lines (list 30, loop 40), one docs sentence and the sheet: **about 40 min**. Builder Astra (app only).
- At landing T-6592 closes; the orchestrator files the island answer's landing as a task if she says yes.

VERDICT: simplest
