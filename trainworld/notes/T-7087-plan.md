# T-7087 plan: a line's colour runs along the crossovers its trains use

**Call made mid-build, 12-19 05:15 (orchestrator 4, to t7087):** Review findings: artifacts/trainworld/claude-reviews/t7087-code.md (FAIL: coloured crossovers bulge past the double's drawn tracks at z15.6-16.4, Line view, Middleton). Its PLAN CHANGE is accepted: the plan is no longer app only. A routed row with a host frame (a crossover) sends its offset from the host double's middle (`off_at_frame`, sim/src/track/wasm/polylines.rs) as `shared_mid` at its ends, so the existing shift pulls its ends onto the narrowed double's drawn tracks. One owner: the sim's shared_mid; no app-side correction. Add a Rust test beside `t7025_rows_send_shared_middle` that a crossover row sends the host double's middle. Build the tree's WASM (`agent_cargo.py wasm`), rerun the Middleton sweep z14-18 every 0.2 against master, and report Lady Lane's changed pair under stop rule 2 as the feature working.

**Call made mid-build, 12-19 05:04 (orchestrator, to t7087):** Review findings: artifacts/trainworld/claude-reviews/t7087-code.md (FAIL). Read the mid-build call now at the top of trainworld/notes/T-7087-plan.md on master (rebase with agent-tree.mjs rebase t7087 first): its PLAN CHANGE is accepted, the crossover's ends get the host double's middle from the sim's shared_mid. Fix it, add the Rust test it names, run agent_cargo.py test --full and your TS tests, build the tree's WASM, rerun the Middleton sweep z14-18 every 0.2 against master, and report. Ask before you change any test's expected result or loosen a check; fix everything else and carry on.

**Call made mid-build, 12-19 05:41 (orchestrator, to t7087):** Diagnosis (Opus): .tw-trees/t7087/trainworld/notes/T-7087-diagnosis.md, read it first. The shared_mid shift is right; keep the sim change. The crossover is culled by its own alpha gate: STROKE_VS F_PAIR_XO calls strokeEnd with lane 1.0, but Middleton's host double is 5 pitches wide, so the gap opens only at z16.6 (the pop). Fix: in rowStrokes give each F_PAIR_XO stroke its pair's lane sampled at the crossover's two ends; in STROKE_VS use that lane only in the alpha's strokeEnd call, lane 0 for e0/e1, lfm 0 so it never gets LINE_GAP; don't derive it from a_rail_off. Then typecheck, the TS tests you ran before, gates, and the Middleton and Lady Lane sweeps z14-18 every 0.2 against master: colour from z15.6 in the Line view, no pop, nothing outside the tracks. Report.

**Call made mid-build, 12-19 05:48 (orchestrator, to t7087):** Round 3 visual review: artifacts/trainworld/claude-reviews/t7087-visual3.md. Line view now PASSES. Traffic view FAILS stop rule 1: at Middleton a full-colour X shows from z14.0, but master's grey X first shows at about z14.6 (faint) to z15.0, and nothing fades in. Make the crossover's colour appear where master's own crossover first shows between the pair's tracks, in both views, and fade it in over a few 0.2 steps instead of an on/off cut, using the one gate you already have (no second, view-specific branch). Rerun the Middleton and Lady Lane sweeps z14-18 every 0.2, Line and Traffic, against master, typecheck, the TS tests and gates, and report.

Opus planner, 12-19, read only, nothing run. Written against master b433d9c25 (T-7090 landed: planOf now has the crossover
`flip` test and `rowEnds`). Her words 12-18: "yes of course a lines color should be drawn along the crossover. what do
you mean it was chosen on purpose?" Landing 3 of notes/T-7082-plan.md, revised against today's code. Paths under
`trainworld/` unless they start otherwise. Does what she asked; no goal made less true; nothing waits on her.

**Order: after T-7025 and after T-7082.**
- **T-7025** (notes/T-7025-plan.md, top block "Task 2"; check notes/T-7025-check3.md) edits `rowStrokes`, `addAlong` and
  `STROKE_VS` `strokeEnd`, the code this edits. What T-7087 takes from it, by name:
  - a one-track row outside a ribbon goes through `addAlong` with its shared-middle metres, so `lineShiftPx` draws a
    crossover's ends where its double's tracks are drawn while the double is narrower than its tracks (z16.1-16.55 in Leeds);
  - a crossover single sends that number at both ends (it meets the host double there; T-7025's "a lone crossover gets the
    double's middle at both ends");
  - `strokeEnd`'s `innerGap` and the pair's widths unchanged (T-7025 changes no width).
  If T-7025 slips, T-7087 still builds; its crossover ends then stick out past the pair's drawn tracks by up to
  (4 m - spread) / 2 over that zoom band, and the stop rule below catches it.
- **T-7082** (tree t7082, in build): order only, no shared code. Its diff (`crossovers.rs` `alt_ends_in`) replaces Steps A
  and C with the partner trains' way in and way out, so after it a line has a row on a crossover only where its trains
  run. On master, Step C adds a scissors leg no train takes as an alt row (Edward St leg 14, notes/T-7021.md), which this
  task would colour. Landing before T-7082 would colour unused legs.
- T-7086 (train shader) shares only the file rendererShaders.ts, a different shader: either order.

## Simplest model and invariant
- **Invariant: a line is drawn in its colour along every row it has, and shows it wherever the stroke over that row
  shows the track beneath.** Rows exist only where its trains run (T-7082), so a used crossover is coloured and an unused
  one stays grey with no test of "used".
- **What goes wrong today.** T-7021 folds a crossover row that lies between a host pair's two tracks into that pair
  (`stroke_groups`, the `crossover_between` branch): one stroke, right zoomed out. The row keeps its own points
  (polylines.rs `line_polylines_by` sends every row on its own rail), but `rowStrokes` draws only rows with `drawnBy < 0`
  and the stroke rows. Close in the pair opens its middle (STROKE_FS `LINE_GAP` cut by `innerGap`), so the crossover shows
  bare grey.
- **Fix (app only).** A crossover row absorbed into a pair that has two host tracks (planOf: `xoEnds` set and not
  `drawnOff`) is also drawn on its own points, after its pair, with the pair's plan entry: its slot profile, base,
  window and stretch. Its alpha is the pair's middle opening at that point: the same cut STROKE_FS makes at the stroke's
  centre, from `strokeEnd(ctx, lineK, 1.0, band, ...)` (the call the high speed middle already makes at one track pitch),
  and 1 once lines are drawn track by track (lane modes 2 and 3, where the pair has no middle). Zoomed out the gap is 0,
  so the crossover is not drawn at all and the double looks as now.
- **Host plus crossover pairs** (`can_pair`, `drawnOff`, the Lady Lane Y) are left alone: their second track is the
  crossover, already coloured close in by `sample_mid`'s per-point gap.
- **Ribbons.** The pair's slot profile on the crossover's points moves it by the same slot as its pair, so its ends meet
  the pair's tracks in a ribbon too. The profile is in shares of the host piece; `bandPoints` maps the row's points onto
  the pair's window by length. `rev` is the pair's, inverted when the row runs against its pair (the `flip` planOf
  already works out for `rowEnds`), and then the window is mirrored too (`1 - w1`, `1 - w0`): the profile's knots are
  stored in the pair's travel shares from `rev ? 1 - w1 : w0` (ribbonSlots.ts knot sweep, `f0`) and `bandPoints` reads
  `reverse ? 1 - pieceAt : pieceAt` over the window it is given, so a flipped `rev` with the pair's own (partial) window
  would read outside the pair's knots and clamp to the wrong end.
- **One owner each.** `pairCrossovers(lr)` (railPolylines.ts, beside `drawnRows`): each pair stroke's absorbed and
  paired crossover rows, with `flip`; planOf's `xoEnds` loop and rowStrokes both read it. The middle cut is one GLSL
  function pasted into STROKE_FS (its `LINE_GAP` cut) and STROKE_VS (the crossover's alpha).
- **Why nothing simpler.** Drawing the crossover only in lane modes 2-3 (the `F_TURNBACK` gate) leaves it grey in the
  zoom band where the pair's middle is already open in lane mode 0, which is her picture. Un-pairing it brings back
  T-7021's bulge zoomed out. Giving it a plan entry of its own registers it in `ribbonSlots`, which repacks other lines on
  the crossover piece for a stroke that is invisible zoomed out.

## Track rules (0 added, 0 removed, 0 rewritten)
- R37 (lines only along the sim's per-track paths) and R38 (each track at its true offset) already say a line runs along
  its crossover's rail; this is their only sane reading close in. E19 stays true (the pair is still one stroke down the
  middle). E19's code column gains `app/workers/railPolylines.ts` `pairCrossovers`. No row text changes; no words to count.
- Goals: L3 more true. L1 (no width change), L2 (no join moves: the extra stroke lies over its pair's tracks), L4
  (trains untouched) kept. No refusal or rollback added.

## Changes
- **workers/railPolylines.ts `pairCrossovers`** (new): for a `LineRails`, per `LINE_PAIR` stroke, its member rows on another
  piece, each with `flip` (the end-distance test now inline in planOf). One entry per (pair, piece): a two-way crossover
  (both runs, or a spine and a branch) gives `stroke_groups` (polylines.rs, the `crossover_between` branch) several member
  rows on one piece with the same `drawnBy` and the same window; the helper keeps one, a running row over a `LINE_FADED`
  one, so the crossover is drawn once (two would double its alpha while fading in and on faded lines). planOf's `addPt`
  point dedupe then has nothing left to drop. Pure, geometry only.
- **map/networkLines.ts `planOf`:** the `xoEnds` loop reads `pairCrossovers`; `rowEnds`, `drawnOff` and `tracks` come out
  as now.
- **map/networkLines.ts `rowStrokes`:** after the stroke rows and `joinLineAxes`, for each pair stroke whose plan entry is
  not `drawnOff`, each of its crossover rows: `addAlong` with the row's own points, lane and across (the routed-row branch
  of `draw`), the row's own piece and flags plus the new flag, and the pair's plan entry index `k` for `prof`, `base`,
  window and stretch; with `flip`, `rev` is `!s.rev` and the window is `1 - s.w1` to `1 - s.w0`. Appended last, so `rowSegs`, `firstStroke` and the train samples' stroke indices don't move; the
  row's `rowSegs` keep pointing at its pair.
- **map/networkTypes.ts:** one stroke flag, `F_PAIR_XO` (a free bit: 1024 is unused today; re-grep), "a crossover drawn
  over its pair, shown as the pair's middle opens".
- **map/rendererShaders.ts:** `MID_CUT_GLSL` (the cut `clamp(min(2 gap, gap + 0.5 - x), 0, 1)` as a function of gap and x),
  used by STROKE_FS's `LINE_GAP` branch in place of its inline cut, and by STROKE_VS: with `F_PAIR_XO`, `v_alpha` times the
  cut at x 0 of `strokeEnd(ctx, lineK, 1.0, band0/band1, ...).innerGap` (per end, mixed by `u`), or 1 in lane modes 2-3.
- **docs/ui-map.md** (double track section): one sentence: once a double's line opens its middle, the crossovers its trains
  take are drawn in its colour. **docs/track-rules.md** E19 code column.
- Changelog: one item, area map, `--fix` ("Close in, a line's colour runs along the crossovers its trains take").

## Readers, from a search (master b433d9c25; networkLines.ts lines moved while I read: re-grep)
| What | Readers (file:line) | Owner |
|---|---|---|
| crossover member of a pair (`xoEnds`, flip) | networkLines.ts:1163-1185 `planOf`; drawnJoins.ts:96 (`pair`, any member: unchanged) | railPolylines.ts `pairCrossovers` |
| `drawnBy` | networkLines.ts:626 `joinLineAxes`, :1168, :1251, :1261; railPolylines.ts:42 `drawnRows`, :123, :179; drawnJoins.ts:96; lineToolAhead.ts:79 (`drawnRows`, unchanged) | sim polylines.rs `line_polylines_by` |
| `drawnOff`, `rowEnds` | networkLines.ts:1205-1207; ribbonSlots.ts:33, :89-104, :298-307, :333, :428-429, :528; ribbonSlots.test.ts:1046-1068, :1110 | networkLines.ts `planOf` (unchanged output) |
| pair middle cut | rendererShaders.ts:742-743 (STROKE_FS `LINE_GAP`); `innerGap` :348, :618, :633 | rendererShaders.ts `MID_CUT_GLSL` |
| one-pitch `strokeEnd` call | rendererShaders.ts:625-626 (high speed middle) | `strokeEnd` |
| stroke flags copied whole | lineAhead.ts:82, :152, :217; strokeLod.ts:256; trackStrokes.ts:125 (keep the new bit; nothing masks it). lineAhead.ts:95 builds flags from track segments, never carries a line crossover | networkTypes.ts |
Unchanged and why: picking (pick.ts `linesAt` reads line segments: a click on the coloured crossover picks its line, as
on any line stroke; zoomed out it lies inside its pair, which picks the same line); I5 (drawnJoins.ts models rows, and the
crossover row's joins are its pair's, as now); trains; ribbonSlots (no new plan entry).

## Deletes
- planOf's inline end-distance `flip` test (moves into `pairCrossovers`).
- STROKE_FS's inline `LINE_GAP` middle cut (becomes `MID_CUT_GLSL`).

## What the player will see
Close in, once a double's line opens up between its two tracks, the crossovers its trains take are drawn in the line's
colour from one track to the other (her Middleton throat, Edward St's X in Leeds). The colour fades in together with the
gap between the tracks, so zoomed out the double looks exactly as now. A crossover none of the line's trains take stays
grey. Where two lines share the double, each line's crossover sits in its own lane, joining that line's tracks. Clicking a
coloured crossover selects its line, as clicking any line does.

## Not asked for
- Idea, not built: in the Traffic view the crossover takes its stretch's width, which counts every train of the stretch.
  Should it be only as wide as the trains that take it (often half, at a terminal)? I'd keep the stretch's width.

## Edit time and derived state
- **Edit time ok.** One more pass over a line's rows in `rowStrokes`, which runs only for lines whose strokes are rebuilt
  (the `cache.lines` test); `pairCrossovers` is linear in its rows. A few extra segments per used crossover. No whole-world
  scan, no skipped cache, no per-edit work beyond the line's own rebuild.
- **Derived state: none.** The extra strokes are made from `lr` and the plan each time the line's strokes are, and the
  line's cache is keyed on `lr.key` and its slots already.

## Production files
- trainworld/app/src/workers/railPolylines.ts#pairCrossovers
- trainworld/app/src/map/networkLines.ts#planOf#rowStrokes
- trainworld/app/src/map/networkTypes.ts#F_PAIR_XO
- trainworld/app/src/map/rendererShaders.ts#MID_CUT_GLSL#STROKE_VS#STROKE_FS
- trainworld/docs/ui-map.md; trainworld/docs/track-rules.md (E19 code column)

## Done, tests, fixtures
- No new unit test: the rule is drawing only and the sweep checks it directly (the CLAUDE.md test bar). If the
  strokeWidth.test.ts shader slice reads the old inline cut, update its slice, not its expected values.
- **Sweep (the deciding check, UI budget: one sweep in place of the screenshot).** Copy
  artifacts/trainworld/scratch/t7021/sweep-master.js and sweep-after.js into the worker's scratch folder as `.mjs`. Her Leeds
  saves: artifacts/trainworld/scratch/t7082/fetched/trainsworld-leeds-day-26.save at Middleton's east throat (nodes 211-212,
  view as artifacts/trainworld/scratch/d7082/middleton-z178.png); artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save
  at Edward St [-1.5411, 53.7993] and Lady Lane [-1.53848, 53.79847]. Line view and Traffic view, z14-18 every 0.2, master
  beside the tree in one run. Close in: each crossover a line's trains take is in its colour, ends on its tracks. Name one
  spot where two lines share the double at such a crossover (a ribbon), or say neither save has one.
- **Stop rules, against master in the same run:** (1) any frame that differs from master at a zoom below the first where
  master shows grey through the pair's middle at that spot; (2) any frame at Lady Lane that differs from master; (3) a
  crossover end outside its pair's drawn track in any frame. Report, don't patch.
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts
  src/map/ribbonSlots.test.ts src/map/crossoverPick.test.ts`; `node trainworld/checks/shader-varyings.mjs`;
  `node trainworld/checks/track-rules.mjs`; `node trainworld/checks/gates.mjs --change fix`.

## Estimate and builder
About 70 changed lines (helper 15, planOf 10, rowStrokes 20, shader 15, flag and docs 10) plus the sweep. Similar: T-7004
(+68/-24, shader only) 45 min from launch to landing; T-7021 (+371/-119, sim, app and the same sweep) 137 min. **About 55
min.** Builder: **Astra** (app only, by the rule); Gemini Neon if Astra is out.

## Plan check (notes/T-7087-check.md, pass with fixes), as folded
- Flipped window: right (ribbonSlots.ts knot sweep `f0 = s.rev ? 1 - s.w1 : s.w0`; networkLines.ts `bandPoints`
  `f = reverse ? 1 - fa : fa`). A flipped row now mirrors the window with `rev`.
- Duplicate crossover rows in one pair: right (polylines.rs `stroke_groups` pushes every matching crossover row into the
  group). `pairCrossovers` keeps one per (pair, piece), running over faded.

VERDICT: simplest
