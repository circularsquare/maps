# T-6789 plan: a line's joins have one sideways axis, pair joins too

**Call made mid-build, 12-17 05:19 (orchestrator, to t6789):** Orchestrator's call: one more t4170-one-path run on your tree is approved, then the North America I5 check. Premise: the Station click timeout at t4170-one-path.mjs:99 came from load (two landings' full Rust test runs and two other workers held most cores then), not from the axis change, which touches no tool or click path. If it times out again at the same step, don't retry: run the same check once on master in your tree's place (git stash nothing; just say so) is NOT allowed, so instead stop and report the step, the page's console errors and whether the Station tool button was visible, and I'll diagnose. Report with Fate: done or left.

**Call made mid-build, 12-17 05:20 (orchestrator, to t6789):** Correction to my note's muddled middle sentence: if the Station click times out again at the same step, run nothing else; stop and report the step, the page's console errors and whether the Station tool button was visible.

**Call made mid-build, 12-17 05:37 (orchestrator, to t6789):** Review findings: C:/Users/anita/projects/maps/artifacts/trainworld/gemini/t6789-review.md (Neon, VERDICT FIX, 1 finding: a pinched pair end with angle NaN still counts as a pair, which spoils the joint's weighting and the pair-wins rule). Fix it at the owner: an end with no usable axis counts for nothing in the joint. Then typecheck, gates and one t4170-one-path run on NYC (no North America run needed again). A failing test: fix your own code and carry on; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule. Report with Fate: done or left.

**Call made mid-build, 12-17 05:43 (orchestrator, answering t6789's question 1):** Yes, one more run with failure-only logging (pending counts, renderer and world versions, page errors), expectations and timeouts unchanged, and remove the logging before you report. Context: this hour 8800's rebuild and two landings' full Rust test runs held most cores, which fits both timeouts landing at different steps. If it times out again, report Fate: left with what the logging showed; don't retry. Question: "T-6789 post-review typecheck and gates passed. The one approved NYC run placed the station but timed out after 120000 ms in settle at t4170-one-path.mjs:127 before I5. No banner or other error. May I run it once more with failure-only logging of pending counts, renderer/world versions and page errors, leaving expectations and timeouts unchanged, or report left now? I recommend the retry to verify and diagnose."

Written 12-17 against master 2ce7e032f, read-only; nothing in the app was run. Paths are under `trainworld/app/src/` unless
they start with `trainworld/`. Builder: Astra (gpt-6.3-astra). Goal L2: "A line's drawn path has no gaps at joins, on any save."
Sources: notes/T-6787.md (the NYC run), notes/na-banner-2026-12-14.md (cause B), notes/T-6473.md (the same function, singles).

## What the four NYC gaps are
- `drawnJoinBreaks` (map/drawnJoins.ts) measures each join at six views as the base points' distance plus each end's
  band shift along its own stored axis (`acrossAt` on `Strokes.band`). A notch appears where the two ends' axes differ
  while the shift is large (about 20 px at zoom 12 in a ribbon): 20 px x 4 degrees is about 1.4 px.
- `joinLineAxes` (map/networkLines.ts) gives every joint one axis, but returns early for any end drawn by a pair stroke
  (`LINE_PAIR`, one stroke between a double's two rails). A pair's axis is across its two rails (`sample_mid` in
  sim/src/track/wasm/polylines.rs); the single row it meets has its rail's normal. Where the rails taper (station
  spreads, eased ends) the two differ by up to about 6 degrees (1 in 10, `TAPER_M`). Nothing reconciles them.
- NYC's worst break says "(pair)" (the other three weren't printed), as every row of her NA list did on 12-14
  (cause B there). The NYC joint is a new one:
  the save has 1,647 pieces (0-1646), so pieces 1722 and 1723 came from t4170's own edits, most likely a station placed
  mid-piece, which spreads the tracks.
- Base points need no fix: the single's rail end is one of the pair's two rails, so the pair's middle differs from it
  only along the pair's axis, and the band metres (`ribbonSlots` `pinFor`) carry that offset (error about 1.5 cm at 6 degrees).

## Model and invariant
- **Invariant: every joint of a line's strokes has one axis, and every stroke end there is written with it. A pair end
  fixes it, since its two drawn rails must stay on its tracks (R38); with no pair end it is the ends' mean, as today.**
- **Store once:** `joinLineAxes` becomes the one writer of the axis at every joint end. Today it is the writer for
  single-only joints and pair joints keep two independent values. A single row's lane is 0 (`sample_into`), so turning
  its end axis moves nothing but its band shift.
- **Why nothing simpler:** averaging a pair with the single moves the pair's drawn rails off its tracks (R38). Writing
  one normal per join in the sim misses strokes drawn from a piece's own points (rowStrokes' T-3212 branch reads
  `ec.across`), needs a WASM rebuild, and leaves `joinLineAxes` for that branch: more work, same result.
- **On the edge, not needed here:** a joint is still found twice: `ribbonSlots` by place, `joinLineAxes` by consecutive
  rows. One join id from the sim, read by both and by the check, would find it once
  (notes/track-warning-patterns-2026-12-14.md 4c). That is a refactor of slot easing, separate from these gaps.
- **Track rules:** 0 rows added, 0 removed. The fix makes code match R37 and goal L2 (Part C: a bug fix does not touch
  the page).

## T-6785 and this task
- **T-6785 covers the check, not the drawing.** It deletes `SHIFT_REACH` and `drawnJoinBreaks`' skip of joins far from
  the draw anchor, with positions in world units. Every join is then measured from opening, so a pan no longer turns old
  gaps into "found later" rows. It changes how no join is drawn: NYC's four (near the anchor, no pan) and NA's 49 stay.
- **T-6789 is the drawing fault:** the pair skip in `joinLineAxes`. Separate from T-6785.
- **Order: after T-6785.** T-6785 rewrites drawnJoins.ts whole and `rowStrokes`, which calls `joinLineAxes`. Its far
  skip would also hide most of the NA save from this task's stress check.

## Step 0 (gate, about 20 min, master in the worker's tree)
- A temporary dev-only probe in `drawnJoinBreaks`, removed before the report: each "drawn gap" detail also gives which
  end is a pair, the two axes' difference in degrees, and the gap with both ends on the pair end's axis.
- Run `node trainworld/checks/t4170-one-path.mjs http://localhost:<port>/` (NYC) as notes/T-6787.md did. Read its final
  review's drawn gaps: count, worst, and the worst's probe detail.
- **Stop rules:** if master's run shows no drawn gap in 2 runs, stop and report (the shape didn't reproduce). If the
  worst break has no pair end, or its gap on one axis stays over 1 px (the check's own limit), stop: it is another
  cause. Report the probe line; nothing is built.

## Changes
- **map/networkLines.ts `joinLineAxes`:** pair ends join their joints as fixed ends. A joint's axis is the mean of its
  fixed ends where it has any, else the mean of all its ends (today's weighting). The early return on `LINE_PAIR` goes,
  and the comment says the rule above. Turnbacks on one stroke end stay as they are (`a.ends[0] === b.ends[0]`).
- Nothing else. The probe comes out before the report.

## Readers, from a search (owner in bold)
- The axis at joint ends, in `LineStrokes.band` (`AXES` codes): writers **networkLines.ts:565 `joinLineAxes`** (called
  at :1150) and trackStrokes.ts:131-132 `StrokeBuilder.add` (per point, overwritten at joints).
- Its readers: rendererShaders.ts:504 (the line shader, `a_across`; layout bandConstants.ts:79); pick.ts:206, :216
  (click and hover); drawnJoins.ts:31 (I5); trafficBands.ts:159 (`copyAcross`, Traffic pick); strokeLod.ts:235 to
  bandConstants.ts:334 (`joinBand`, keeps outer axes); networkLines.ts:613 `sameStroke` and networkEval.ts:116, both
  through bandConstants.ts:351-354 `sameBands` (compares the axis codes).
- `LINE_PAIR`, owner **sim polylines.rs:30** (app copy railPolylines.ts:15): networkLines.ts:548 (this change), :1081
  (`planOf`), drawnJoins.ts:47 (the "(pair)" label). Unchanged.
- Trains do not read it: networkEval.ts:321 and rendererShaders.ts:1480, :1583 use terminalBays' own `acrossAt`.

## Deletes
- `joinLineAxes`' early return for pair strokes and its comment "A pair's axis is fixed by the two rails it must draw".
- The step 0 probe (temporary).

## What the player will see
Where a line passes from double track, drawn as one line between the two tracks, onto single track (often where a
station spreads the tracks or a double eases onto a single), its band no longer shows a notch of 1-2 px at zoom 12-16.
Tracks, trains and everything else are unchanged. No new player text.

## Not asked for
Nothing.

## Edit time and derived state
- **Edit time ok.** `joinLineAxes` runs per line inside `rowStrokes`, only for lines the rebuild gate redraws
  (networkLines.ts:1214), linear in the line's rows. Pair ends add a constant per joint. No scan, no skipped cache, no
  whole-save work per edit or preview.
- **Derived state: none new.** The joint's axis depends only on the line's own rows and lives in its band buffer,
  rebuilt with its strokes.

## Goals
- L2 more true. L3: a single's end shift turns at most about 6 degrees, so its distance from its track changes by under
  1% of the shift. L4: trains don't read the axis. Nothing is refused or rolled back.

## Production files
- trainworld/app/src/map/networkLines.ts#joinLineAxes

## Done
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- **Fixture:** the NYC run of t4170-one-path, which made the four gaps. No scene in docs/test-scenes.md is laid in the
  app with a pair joint, and the I5 check is already the standing test of this invariant, so no new unit test.
- t4170-one-path on the tree, same session and cores as step 0: no drawn gap in its final review, against master's run.
  Any left: report each with its probe line. If none closed, stop and report.
- Stress, after the fix only: her NA save `artifacts/trainworld/scratch/t6766/fetched/trainsworld-north-america-day-792.save`
  with `play.mjs start ... --cores 4`, then `wait.final()`. Read the I5 banner: drawn gaps (goal 0), and parted rails
  at any pair joint (a single with lanes turning its axis would show there; none expected). Rows left go in the report
  with their probe lines; the task stays open with them as its left part.
- One changelog item, area schematic, `--fix`: "Lines no longer show a small notch where they pass from double track
  onto single track".
- Budget: "App logic" plus step 0's master run and the NA stress open: three game runs, the orchestrator's OK. No benchmarks.
- May close part of T-6593 (boblovespi's save, same goal); not checked here.

## Estimate
- T-6473 changed this same function for singles: 37 lines, 33 min from launch to landing with before and after runs on
  her Tallinn save (launches.jsonl, landings.jsonl). This adds step 0 and a longer check (t4170) plus the NA load:
  **about 45-60 min**, about 25 if step 0 stops it. One landing, no split.

VERDICT: simplest
