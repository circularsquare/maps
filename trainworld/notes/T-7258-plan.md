# T-7258 plan: lines in a bundle keep one order and one width along a stretch

**Call made mid-build, 12-20 10:47 (orchestrator, answering t7258's question 1):** Orchestrator 10: the ledger is full, not stuck: 12 of 14 claimed (a 4-core bench hold for the load diagnosis, two 3-core Rust builds for t6567 and t6513, world data 2). Your claim is first in the queue and gets 3 cores when a Rust build ends, likely within 10-15 minutes. Keep one waiting call rather than retrying in parallel; meanwhile read ribbonSlots.ts against the plan's steps so the edits are ready once Warsaw confirms the cause. Question: "The hosted game on 6176 has timed out waiting for 3 free cores on both a 60s and 170s call, before Warsaw reload. Can you check ledger availability? I will retry the same reload while waiting, since the plan requires Warsaw before edits."

**Call made mid-build, 12-20 10:48 (orchestrator, answering t7258's question 2):** Orchestrator 10: no open task holds I5 drawn gaps (T-7025, T-7029 and T-7090 are closed). Use --banner-task T-7258 for now: a gap in a packed bundle is likely the same order and width fault. Note in notes/T-7258.md where the gap is (line, place, zoom) on the baseline, and say in your report whether your change clears it; if it doesn't, I file it as its own task. Question: "Warsaw baseline load worked but play.mjs do reports red invariant banner I5 drawn gap, since opening. Which existing task should I use for --banner-task? I would continue diagnosis on that baseline with the matching task if available."

**Call made mid-build, 12-20 10:50 (orchestrator, answering t7258's question 3):** Orchestrator 10: day-378 is her newest Warsaw save; there is none newer. Before stopping, match her pictures exactly: artifacts/trainworld/review/warsaw-swaps-*-2026-12-20.png (and warsaw-*-2026-12-20.png): same place (the street names in them) and the zooms she shows, on the 8800 build's packing. Her swaps may be at Warsaw East rather than Zupnicza, and she had assigned stops there on 8800 after that save. If no spot on day-378 shows a swap or width wobble within two looks, stop and report per plan with the shape you need; I'll ask her for the save she took the pictures on. Question: "Step 1 stop condition hit on day-378. At Zupnicza the lower corridor is 3,4,5 (red green yellow, no folded pair) and upper green yellow. No nested red yellow in 2801 cached samples. Screenshot scratch/t7258/east.png. Is there a newer correct save to use for step 1? Otherwise I will stop and report per plan."

**Call made mid-build, 12-20 11:34 (orchestrator, to t7258):** Orchestrator 10: her save for the pictures is in: artifacts/trainworld/scratch/orchestrator/her-warsaw-day382-2026-12-20.save (day 382, she redownloaded it). Rebase first (node trainworld/checks/agent-tree.mjs rebase t7258). Redo step 1 on it at her pictures' places and zooms; if it confirms the cause, build the plan as approved (calls at its top), with the zoom sweep 14-18 every 0.2 as the plan says. Note the I5 gap as before. Report as usual.

**Call made mid-build, 12-20 11:45 (orchestrator, answering t7258's question 1):** Orchestrator 10: agree, not a stop. The one slide at the fold is kept as decided; report the overlap at z15.4-15.6 and near z16.4 separately, with those two crops, and say whether master shows the same overlap there. Finish the tests, typecheck, gates, report; the visual review before landing judges it. Question: "The fixed Warsaw sweep removes z14 triple swap and green wobble. At z15.4-15.6 yellow covers part of red as it slides from the outer tracks to one slot, and red covers green near z16.4. See scratch/t7258/warsaw-z14-18.png and review2.png. The widths are stable but occlusion at the retained T-7174 slide changes visible ink. I would keep this per approved slide and report it separately from a width change. Agree or count as a stop? I5 at piece 449 remains identical."

**Call made mid-build, 12-20 11:57 (orchestrator, to t7258):** Orchestrator 10: the Opus visual review passed (trainworld/notes/T-7258-visual.md). The Neon code review asks for 3 fixes: trainworld/notes/T-7258-review.md. Check each against the code first; fix the real ones. If a fix would change the plan's rule (order by rail rank, width from the stretch's tightest sample, once per stretch), ask with question.py first. Then the ribbon tests, typecheck, gates, and the zoom sweep only if the drawing changed. Report.

**Call made mid-build, 12-20 12:01 (orchestrator, answering t7258's question 1):** Orchestrator 10: yes. The review shows the fixture's 0.2 is the bug (the splay should ease down to 0), so update only those width values, keep slots, metres and every other check, and list each changed row old -> new in your report. Then fix the other two, rerun, report. Question: "Review 1 is real. Copying q makes the splay in one walk fixedProfiles width field stay 0.2 instead of easing down to 0. The approved plan asks before changing ribbonSlots.z15.json. May I update just the affected width values for such fixture rows and rerun if this is the only failure? I would retain slot, metres and all checks. Other two findings are real and fit the rule."

**Call made mid-build, 12-20 12:01 (orchestrator, answering t7258's question 2):** Orchestrator 10: you're right, I had it backwards. Constant 0.2 through both splay rows: one width per stretch from its tightest sample is the plan's rule, so the ease to 0 inside the walk is the bug. Change those rows to constant 0.2, list old -> new, carry on. Question: "Clarification on direction: the current fixture eases from 0.2 to 0. The review wants 0.2 throughout, since 0.2 = bundled width loss, 0 = lone. I would change the existing 0.2 -> 0 ramp into constant 0.2 in both splay rows for the shared tightest width. Your answer said the reverse. Confirm constant 0.2?"

**Call made mid-build, 12-20 12:04 (orchestrator, answering t7258's question 3):** Orchestrator 10: yes, same rule. And for any further fixture row that fails only because a width loss eased to 0 inside one walk, change it to the constant value without asking, and list all of them old -> new in the report. Ask only for a failure with a different cause. Question: "After updating the two splay rows the ribbon test stopped at pack move in departure/1/0, f 0.40625 expected loss 0.19140625 got 0.20000000298. This is the same splay repeated with a third line that ends earlier. Can I also change just width loss in pack move in departure/1/0 and /2/0 from the 0.2-to-0 ramp to 0.2, leaving slots, metres and line 3 untouched, then continue?"

## Calls before building (orch 10, 12-20, from the Neon plan check notes/T-7258-check.md)
- Step 4: `runWidths` groups consecutive pieces by `sameWalk` (walk >= 0), not `same` (`same` breaks at every `packMove`). It runs before the `pinFor` anchors are added to `pcs[0].ms` / `pcs[P-1].ms` (right after ribbonSlots.ts line 654), so merged pinned ends keep their anchor's width.
- Step 2: `railRanks` ranks a stroke by where it is drawn. An edge with no `read.rails` entry counts as one rail at `base`; a `drawnOff` stroke whose `x.tracks` is a single track ranks at its drawn position (the pair's middle), not that track's.
- The two "Not asked for" points (orch 10's call, she is told): keep T-7174's one slide at the fold (unchanged from today); T-7254 stays P2.
- Also a reader of the width ramp: oneWayMarks.ts line 455 (`a_ramp` from `contact`); keep it reading the stretch's width.

Written against master 08c05d819 (her 8800 build). App paths are under `trainworld/app/src/map/`. Nothing was run: the
cause is read from the code; step 1 confirms it on her save before any edit. It does what she asked: bundles keep
today's widths (T-7254's landing B stays declined). One look difference (9c): along a stretch whose tracks spread
apart, a line keeps its bundled width the whole stretch, a little thinner than it would be alone at the wide end.
No goal is made less true (GOALS "Lines and trains on the map" 1 becomes truer: width follows the lines beside, not metres).

## Why it came back, and why the earlier fixes didn't hold
- **Live (0.4.7.4) never packs.** `PACK_LINES` (`localExtras`, T-6163, 12-11) is on in dev and 8800 only, off in every
  published build (0.4.7.4 and the 0.5 betas). Live draws each ribbon in network order (lineBands `networkOrder`), one
  fixed order per ribbon, with ribbons steadied by `steadyBeside` (no ribbon under 200 m, CORRIDOR_MIN_M; 70 m hold,
  T-6079/T-6181). That steadying, T-6147's one middle per ribbon and T-2058's S-curve are the earlier "too frequent"
  fixes, and they still run. They don't reach the two decisions below, which pack-on makes per sample, from metres.
- **Order swaps: T-7174/T-7204** (fa17e6057, landed 12-20 00:26, about ten hours before her pictures). It replaced
  network order with ground order, measured in metres, twice: `context#members` sorts units by position rounded to 1 cm,
  and `context#placeAt`, when a line's own two strokes fold into one band, ranks the folded lines by the plain mean of
  their units' metres (`ranks.sort` on `b.mean - a.mean`, no rounding, network order only on an exact tie). Her red and
  yellow at Warsaw East: yellow on the two outer tracks of the four, red on the two inner. Both means are the middle of
  the four; which is larger is decided by centimetres of rail wobble, so it flips from one sample to the next. Each flip
  changes the ribbon record, `easeChain` starts a new piece and eases a full swap on the S-curve. T-7174's own claim,
  "two lines never swap unless their tracks cross", is false for nested lines: their tracks never cross, their means do.
  Before T-7174, 8800 used network order inside a ribbon, so parallel lines never swapped there.
- **Width wobble: the pack-on width ramp** (T-6238, f315026cd, 12-13; T-6176's pair rule, 978abde6e, 12-16), made
  more frequent by T-7174. A line's width reads its first contact (`placeAt` `contacts`, the pitch where its pool first
  meets another line's) and its line count (count bends, T-7179), both computed per sample from the ground gap. At a
  fixed zoom the width ramps from lone to band as the gap goes from 1.55 to 1 pitch (`rampStart`, `widthRamp`), so any
  stretch where the gap to a neighbour wanders inside that window changes width back and forth. T-7174 measures gaps
  track to track instead of line mean to line mean, so gaps now wander with each track (partings, crossovers). The
  earlier width fixes (T-5265, T-6066, T-6176, T-6998) each made one stroke form the same width as another; none made
  the width independent of the local gap.
- **Shape:** both are a discrete choice (which line is left; is this line in a band) read per sample from a continuous
  metre value. A threshold on a value that wobbles flips as often as it wobbles. Earlier fixes steadied the inputs
  (beside pairs, middles) or eased the outputs; neither stops a decision being remade at every sample.

## Simplest model and invariant
**Invariant: order and width are decided per stretch, never per sample. A stretch is a run of samples with one walk
key (the same lines on the same tracks, in ground order). Inside a stretch two lines keep one order and each line one
width at every zoom; either can change only where the walk key changes, which is where some line's tracks change.**
- **Order from rail ranks, not metres.** At each place every rail of the cross-section gets its rank by ground offset
  (rails are metres apart, so ranks only change where rails really cross). A unit's rank is the mean of its rails'
  ranks; units sort by rank, ties by network order then track. In a fold, lines rank by the mean of their units' indices
  in that sorted list, ties by network order. Nested lines tie, so they take network order everywhere: one order, no
  flips. Separated lines keep ground order, so T-7174's zigzag fix holds. Metres still place the units (pushes unchanged).
- **Width from the stretch's tightest sample.** In `easeChain`, over each run of samples with one walk key, every sample
  takes its width inputs (first contact, base line count and the counts on its bends) from the run's sample with the
  smallest contact. Positions (slot, metres, bend deltas) stay per sample. The bundle width rule itself is unchanged.
- **Why nothing simpler:** a tolerance on the metre comparison (round to 10 cm, a hysteresis band) still flips where
  the difference sits at the tolerance; an order is only stable if it comes from something discrete. Width per whole
  walk key across the network (not per run) would tie distant stretches together and need all places before any, which
  breaks incremental edits. Per sample is today's fault. Per run is the least that is stable and stays local.
- **Track rules:** rows added 0, removed 0. R39 ("in ground order") already implies ties go to network order where
  ground order doesn't exist (nested lines); R38's "one width per view, zoom and kind" and precedence 4 ("uniform
  width") are the per-stretch width. R39's code column drops `bandWidth` only if the builder touches it; no wording change.

## Steps (one landing, about 60 min)
1. **Before coding** (stop and report if not so): on her save, at the swap spot east of Warsaw East (Warszawa
   Wschodnia) by Zupnicza street, about [21.06, 52.25], z14-15, print along red and yellow per sample: walk key, units,
   and the fold's two means. Expect means within centimetres whose order flips where the drawing swaps. At her green
   spot (green on a single beside red's double that parts; T-7254's spot), print green's contact and count per sample
   at her medium zoom: expect them to vary inside one walk key.
2. `ribbonSlots.ts#context#members`: each pack unit carries its rail rank (mean over its rails, ranked across the
   place); the unit sort reads it, then network order, then track. One helper ranks a place's rails once per walk group.
3. `ribbonSlots.ts#context#placeAt`: the fold's line ranks read mean unit index, then network order. No float compare
   of metres decides an order anywhere in the file.
4. `ribbonSlots.ts#lineSlots#easeChain` (pack only): before `sweepKnots`, one helper `runWidths` walks the pieces;
   over each run of samples with one walk (the same test `same`/`sameWalk` already use), copies the tightest sample's
   contact, base count and bend counts onto every sample of the run (copies, never the cached place values); the
   others' bends keep their deltas with count 0, the tightest's counts added as delta-0 bends (`finish` already writes
   such bends). Pinned ends (`pinFor`) take their anchor's value as now.
5. Docs: ui-map.md "Lines sharing track side by side" / "Tracks side by side": order line ("in ground order; lines on
   the same or nested tracks keep the network's order") and one width line ("a line's width is set per stretch of the
   same lines and tracks, by its tightest place"). DECISIONS.md, map look: the lie (a stretch that widens keeps its
   tightest place's width) and why (her 12-20 words).

## Readers, from a search (owner of each)
- Unit order (owner `members`): ribbonSlots.ts:365 sort; :366-368 walk key `mem`; :370 `unitOf`; :388 pools; :395
  ribbon records; :438-441 fold ranks (owner `placeAt`). Walk readers: :643 `same`, :646, :716 `sameWalk`, :717.
- Contact (owner `placeAt` :389, :446, :455-457): ribbonSlots.ts:472, :827, :841, :880, :962, :1115;
  bandConstants.ts:58 `rampStart`, :183-185 `bandAt`, :249-254 `bendWriter`, :318-319 `bandEnd` GLSL, :445-447;
  networkLines.ts:554 (ease flag); strokeWidth.test.ts:134.
- Line count n and bend counts (owner `placeAt` `bend`, :405-408, :448): bandConstants.ts:184, :187-188, :197
  `addHinge`, :235, :248, :320; rendererShaders.ts:321 `pairExtra`; drawnJoins.ts:79-84; pick.ts:219-220, :242, :252;
  oneWayMarks.ts:86. All read per knot; none changes.

## Deletes
- The metre sort key of units (`Math.round(b.y * 100)`), the fold's metre-mean rank, and per-sample contact and counts
  as width inputs. T-7174's ui-map sentence that lines rank "by the mean of their units".

## What the player will see
On 8800 and dev builds only (published builds don't pack, and look as today). Lines running side by side keep one order
for the whole stretch: her red and yellow by Warsaw East stay in one order at every zoom; lines swap only where a line
changes tracks, eased once. Each line keeps one width along a stretch of the same lines and tracks; where a neighbour's
track drifts nearer and farther, the line no longer thickens and thins with it. Width can still change once where a
line joins or leaves a bundle, or where a line beside it parts onto its own tracks. Bundles are as wide as today.
Lines on nested tracks (one line outside, one inside) fold in the network's order, which may differ from today's
8800 at some spots. No changelog item (packing isn't in published builds).

## Not asked for
- Close in, nested lines are drawn on their own tracks (yellow outside, red inside), and at the fold yellow slides
  across red once while zooming out (T-7174's slide). Keep that, or fold nested lines without the slide?
- T-7254 landing A (rotate stroke quads at sideways moves) is still worth doing, see below. Keep it at P2?

## Edit time and derived state
- `ribbonSlots` runs per edit for redone lines, never per frame. Added: a rail rank per place (a sort of the place's
  rails, cached per walk group like `members`) and one linear pass over each chain's pieces. No whole-world scan, no
  cache skipped. Bends per knot can grow by the run's count bends; `bendWriter` throws past 127: a load that throws is a
  stop. No benchmark ("App logic" row). **Derived state: none** (run values are recomputed with the chain).

## Production files
- `app/src/map/ribbonSlots.ts#members#placeAt#easeChain#runWidths#railRanks`, `app/src/map/ribbonSlots.test.ts#*`,
  `docs/ui-map.md`, `DECISIONS.md`. Read only: bandConstants.ts, lineBands.ts, networkLines.ts, rendererShaders.ts.
- `app/src/map/ribbonSlots.z15.json` only if an entry moves (ask first, see stop rules).

## Done command and tests
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`, the
  same for `bandConstants.test.ts`, `strokeWidth.test.ts`, `drawnJoins.test.ts`, `strokePost.test.ts`;
  `node trainworld/checks/gates.mjs --change fix`.
- New property tests in ribbonSlots.test.ts, written after the fix (copy T-7174's zigzag and splay fixtures):
  (a) nested quad, line Y on the outer rails, R on the inner, rail offsets jittered a few cm per sample: one fold order
  (network order) at every sample and pitch, no ribbon or slot change along the stretch; (b) a single beside another
  line's double, gap wobbling between 1 and 1.5 pitches inside one walk: contact and count identical at every sample of
  the run; (c) the zigzag fixture still in ground order.
- Game run, own Vite, `wait.final()` before each shot, on `C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-378.save`
  (read only): both spots, every 0.2 from z14 to z18, one sheet, columns: published look (packing off, as live),
  master 08c05d819 packed (her 8800), fixed. Copy T-7174's sheet (`artifacts/trainworld/scratch/t7174/`). Output to
  `artifacts/trainworld/scratch/t7258/`.
- **Stop rules:** step 1 doesn't show the flipping means; an unchanged test fails (report test, expected, got); a load
  throws on bends; a frame of the fixed column shows two lines changing order more than once along a stretch where
  neither changes tracks, a width change along such a stretch, or two bands of one ribbon at different widths.

## Relation to other tasks
- **T-7254 (landing A, rotate quads) is still needed, less urgently.** T-7258 removes the spurious swaps, which were most
  of the shear thinning she saw, but real sideways moves remain (pushes eased along the track, walk-key changes on the
  S-curve, double to single), and each still thins the line by the shear. Different file (rendererShaders.ts
  `STROKE_VS`), no overlap; either order. T-7257 (landing B, one width per line): she declined it; close it.
- T-6495 (pushed apart, never pulled together): positions, untouched here.

## Estimate and builder
- Similar Astra runs on ribbonSlots.ts: T-7174 27 min, T-7188 20 min, plus the sweep. About 60 min (+90/-25).
  **Builder: Astra** (built T-7174 in these functions; app only). Neon also fits if Astra is busy.

VERDICT: simplest
