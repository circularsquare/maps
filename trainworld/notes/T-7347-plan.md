# T-7347 plan: lines thin gradually, and only near a real overlap

**Picked up again, 12-22 16:15 (orchestrator; these win over everything below).** Anita, 12-22: "im pretty sure i asked specifically for the sudden thickness to be fixed, and someone said that that would be easy and that theyd dothat." She was told that on 12-21, liked the Warsaw picture, and it was then set aside for the full redraw. It goes on 8800 now, in the drawing 8800 uses today, without waiting for the redraw. The work so far is in tree t7347, 686 commits behind master.
1. **Scope: width only.** Keep: a line narrows and widens evenly over 250 m around a real overlap, a line alone is full width, strokes, trains, chevrons, picking and join checks agree. **Take out the new slide length** (plan step 4: `easeChain` counting joining and leaving lines, ten times the move): it made a purple line slide across the bundle at Woodside and left a white wedge at zoom 15.6 to 16.2 (review/t7347-visual-review.md). Sideways places stay exactly as master draws them, byte for byte; a test says so. Its expected-result changes go back to master's.
2. **Bring it to master first:** `node trainworld/checks/agent-tree.mjs rebase t7347`. Master wins wherever both changed something that isn't line width.
3. **Speed: the layout (`lines.slots`) made 5 times the work.** Fix it in this order, from review/t7347-neon-review.md "Smallest changes": skip stale queue entries and drop dominated hits once in `from(root)`; skip strokes whose own overlap already covers them end to end; drop dominated reaches before they make cuts; no cuts in a stretch that is already fully thinned; skip `envelope` with nothing rising; reuse the last knot's bends when equal. The tree has some of this uncommitted: check it and keep what is right.
   Done when, on New York (T-007-real-nyc.save), the layout takes at most 1.25 times master's, both sides run in turns three times in the same process (the probe files in the tree do this), and the knot count is at most 1.25 times master's. If it is still over 1.5 times after these six, stop and report the split of the time; don't start a new model.
4. **Pictures:** Warszawa Zachodnia at 15 before and after (Anita's Warsaw save of day 382), and Woodside at 15, 15.6 and 16. Woodside may not look worse than master anywhere.
5. **Before the report:** the probe files and checks/t7347-probe.mjs are deleted, notes/T-7347.md is rewritten to what is true now, docs/ui-map.md says the width rule only.
6. Packing off (`?published=1`, every published build) stays as it is on master.

**Call made mid-build, 12-21 10:19 (orchestrator, to t7347):** Your reading was right: 441 is the tight end and the model holds. notes/T-7347-plan.md on master is corrected (commit 67440d005): step 0 is now your findings plus a table of the expected green widths, and there is no stop rule left in it. Bring that plan into your tree with node trainworld/checks/agent-tree.mjs rebase t7347, then build steps 1 to 7 and the tests as written. Compare your Zachodnia pictures with the plan's width table; a mismatch means find and fix it, not stop. The expected-result changes and the full picture list are approved as told before, both zoom sweeps included, and look for loose or broken lines in the Woodside sweep. Keep your step 0 notes in notes/T-7347.md.

**Call made mid-build, 12-21 10:24 (orchestrator, answering t7347's question 1):** Yes to both, they follow from the plan's steps 1 and 2: a bend is a move or a thinning, and a lone line touches at its own full width. For the zig, check the one move and the one thinning separately and that together they give the same place and drawn width as the old combined bend at zooms 14, 15 and 16. For the third line 18 m from a pair, keep a real check: no thinning on the far side of the touch distance, partial at 11, full where the plan says, so the test still fails if thinning starts too early or never starts. For the uniform zoom 15 cases, the stored width loss may change only because it is now split in two parts: the width drawn there must equal the old one within rounding. If a uniform case draws a different width, that is a finding, not an update: say which and why. Slot and metres values stay as they are. List old and new values in the report. Question: "Two more expectations in ribbonSlots.test.ts conflict with the approved representation. Uniform zig currently expects one combined bend, now it must have one move and one thinning. Third line 18 m from a pair expects count(10) > count(7) but full-width touch is now 36/(2+1.24/0.8) = 10.14 m so count(10) equals count(7) and count(11) is partial. May I update those and the corresponding uniform z15 width-loss cases, still preserving all slot and metres values?"

**Call made mid-build, 12-21 10:36 (orchestrator, answering t7347's question 2):** Yes to both. 1) A split where the same lines go on and one only takes a second track: no line leaves or joins, so step 7 does not apply there and the old length stays; slot and metres stay as the oracle. Put it as one rule in easeChain ('the length comes from the distinct lines that leave or join; with none, it is unchanged'), not as a special case beside it, and say so in the docs line for the slide. 2) Fit 1's empty zoom 15 rows at the 18 m gap: the new stored loss equals the width that was already drawn there, so filling them in is right. Drawn width must be the same as before; list old and new in the report. You don't need to ask again about a stored width loss whose drawn width is unchanged at zoom 15: change it and list it. Still ask if a slot, a metres value or a drawn width of a uniform case changes. Question: "T-7347 first ribbonSlots test finds Bastioni/1/1 at f=.48958334 expected metres -0.12756348 got 0. This is a same-lines split, lists 1,2,4 and 1,2,4,4 where one line uses a second track. Step 7 reduces the old 350 m slide to 250 even though no line leaves. No JSON edited. To keep the settled slot and metres oracle I propose applying step 7 only when the set of distinct lines changes, leaving the existing length when no line joins or leaves. Is this right? Also fit 1 at zoom 15 in the JSON has empty rows at 18 m gap on equator. New loss should equal the old drawn partial width instead of zero. "

**Call made mid-build, 12-21 10:39 (orchestrator, answering t7347's question 3):** 1) Yes: the stop mid-piece losses are the approved width-loss column (a line really stops alongside there, so the 250 m fade applies). List them. 2) Yes: add knots only where thinning itself changes, and read the third line's count at those and at the existing position knots, so the W 4 St checks stay as they are. One condition: the drawn width must still change gradually where that third line joins (at most a tenth over 25 m, the plan's invariant). Add that spot to test (b) if it isn't covered. If reading the count only there would leave a step in width, keep the extra knot and give it the exact place from the old curve instead of an interpolated one, so position doesn't move. Question: "Two findings. Stop mid-piece/1/1 at f=.546875 loss .19505616 -> .185 as the 200 m remaining ease becomes a 250 m fade, also stop moved along the piece. I understand these nonuniform losses are covered by the approved width-loss column. W 4 St splay now gets an extra knot at x=300 for a third-line count change between two already thin pairs. Old interpolation gives 3.092 m, test expected 3 at any knot (the master nearest knots are on either side). I propose inserting extra knots for actual thinning only, reading third-line count at those and existing position knots. This keeps the W 4 St checks"

**Call made mid-build, 12-21 10:48 (orchestrator, answering t7347's question 4):** Yes, repeat the two New York sweeps, one load per side. Answer the dialog the same way on both sides, and check one frame of each side first that nothing covers Woodside before running the sweep. Temporary copies of master's drawing modules are fine for the baseline as long as they stay out of the diff and are deleted after. No other checks or timings. If you have the Zachodnia before and after shot already, finish its best-shot picture first: Anita leaves around 11:30 and wants to see it. Question: "Woodside baseline sweep came back with the Keep legacy migration dialog hiding the station. The after probe is already queued. May I repeat just the two obscured NYC sweeps with Keep legacy clicked, loading the unchanged HEAD drawing modules as temporary Vite copies for the baseline? This adds a load per side to the picture budget, no other checks or timings."

**Call made mid-build, 12-21 10:53 (orchestrator, answering t7347's question 5):** Copied, thank you. Leave both sweeps in scratch with a contact sheet for each (before above after); I'll copy them. Carry on with Woodside and the closing checks. Question: "Zachodnia best shot is ready now at C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7347/t7347-lone-green-before-after-z15.png and looks good. All 18 widths within 0.16 px of the plan. As review is outside my write scope, can you copy that picture for Anita now? I will leave both full sweeps in scratch for copy as well."

**Call made mid-build, 12-21 11:32 (orchestrator, to t7347):** Good work: Warsaw is clearly better and the code review passed. Two things before it lands.  1. The first load. lines.slots went about 5 times slower on both cities, and the review found it in the code: artifacts/trainworld/review/t7347-neon-review.md, 'Before it is turned on'. All of it is in lineThinning. Do its changes 1 and 2 (stale queue entries skipped, dominated hits pruned once inside from(root), covered strokes and flat stretches skipped, equal bends reused), and 3 only if those aren't enough. The picture must not change: keep the fixtures' figures as they are now. Aim for master's lines.slots in the same run, both cities, with the count of hits and knots before and after in the report. If it stays above twice master's, stop and say what is left.  2. A purple line at Woodside. The picture review (artifacts/trainworld/review/t7347-visual-review.md, Woodside item 3) found something new and worse: below the station purple drops, bends and slides across the bundle, and leaves a white wedge, clearest at zoom 15.6 to 16.2. Find which part of the new slide does it (the shorter length, or the lines counted as joining and leaving), and fix the rule if the fault is there. If Warsaw's gentle slide and this can't both hold, don't special-case Woodside: stop and say so with a picture of each choice.  Leave alone: the blue hook and loose ends below Roosevelt Avenue and the kinks at Queens Boulevard (same as before; Anita says loose ends don't matter for now). Rebase first: node trainworld/checks/agent-tree.mjs rebase t7347. Retake Woodside and Warsaw at 14, 15, 15.6, 15.8, 16 and 16.2 only. Then typecheck, the map suites, and report.

**Call made mid-build, 12-21 11:33 (orchestrator, to t7347):** Drop part 2 of the last note (the purple line at Woodside). Anita has just changed what she wants there: a busy corridor like Woodside should be one neat bundle when zoomed in too, so the slide will be redesigned separately. Do part 1 only, the speed of lineThinning with the picture unchanged, then report.

**Step 0 is answered, 12-21 (planner, from notes/T-7347.md in the t7347 tree). The model holds and is unchanged. Start at step 1; don't measure again.** This replaces "Step 0 stays
mandatory" in the call below. Changed here: step 0, the first line for Anita, why 250 m, the Zachodnia numbers, the "lone line thin" fault and the stop rules.

**Call made mid-build, 12-21 09:58 (orchestrator, answering t7347's question 1):** Yes to all the expected-result changes the plan names under 'Changed on purpose': parting, touching, shared, tied, the lone fold, the straight trunk's 300 to 250, and strokePost's move count 6 to 0, with the z15 json's width-loss column. Its slot and metres columns must not change. List each old and new value with one line why in the report. Any other expected value still asks first. Pictures: take the plan's whole list in its one game run, not Woodside z14 only. The plan wins over the brief's one screenshot line: Anita wants a zoom sweep for a change to how lines are drawn, and before and after pictures. So both sweeps (Warszawa Zachodnia and Woodside, zoom 14 to 18 every 0.2, master beside the tree), the best shot, and the builder-only spots. Claim cores as usual. Step 0, the plan's unit tests and the packing-off comparison stay mandatory. No benchmarks. Question: "T-7347 plan also names changed test expectations for parting, touching, shared, tied, lone fold, straight trunk 300 to 250 and move count 6 to 0. May I update those as planned along with the approved JSON losses? Brief limits pictures to one and no extra measuring so I propose Woodside z14 only, plus mandatory step 0 and plan unit tests and packing off parity. OK?"

**Call made mid-build, 12-21 10:05 (orchestrator, to t7347):** One more thing to look for in your Woodside pictures, both sides: a line in loose pieces. Anita saw a blue line with loose ends under the station in the old round G mock-up at zoom 16.3 (left of the Roosevelt Avenue crossing) and doesn't want that at any zoom. Say in the report whether master or your tree shows a line that stops short, has a gap or sticks out anywhere in the sweep, with the zoom. If your change causes one, fix it; if master already has it, just report it.

Planner, 12-21, against master 1e8ab4886 (T-7295, T-7254 and T-7060 are in). Nothing here was run; angles are worked out from the constants. Replaces
notes/T-7302-thin-lines.md. Basis: notes/T-7302-diagnosis.md, notes/T-7347-check.md. App paths are under `trainworld/app/src/map/`. "Packing" is the drawing on in dev
builds and on 8800, off in every published build (`localExtras()`); this lands there only.

## For Anita first
- **"Only thin when bundled" and "more gradual" meet here.** A line is fully thin where even thinned lines would touch, partly thin where only full-width ones
  would overlap, and then widens over 250 m of track. So it is still a little thin for a while after the lines have parted.
- **Sideways slide: 250 m for most changes, longer when many lines part at once.** At a flat 250 m the outer line of a 13-line New York bundle would turn 38 degrees at
  zoom 14 (14 today). So the length follows how far lines can move: 250 m when up to 4 lines leave or join, 745 m when 12 do (800 today). Past 4 lines (New York)
  or 5 (Warsaw) the slide still starts before the narrowing does; T-7347's Goal should say so.
- **Island platforms (step 6) stay as they are**: on 12-19 (a-2026-12-19-29) she okayed the widening there. Nothing waits on it.

## Simplest model and invariant
**Invariant: at any zoom, how thin a line is at a place = the largest, over places on the same line within 250 m along its track, of (how far full-width strokes would
overlap there) x (1 - distance / 250 m). With packing on, nothing else in the bundle code thins a line.**
- One owner: a new `lineThinning` in ribbonSlots.ts reads the overlaps `placeAt` already finds and writes each knot's thinning. The whole-walk rule goes.
- **Gradual at every zoom:** 25 m of track changes at most a tenth. **No flicker:** Budki's gaps (14.2, 9.8, 19.3 m over 50 m) give one shallow dip.
- **Why it was sudden:** the knot stores the distance at which lines touch, and easing runs it from 5 m to a stand-in of 242 m, so the part that matters passes in 25 m.
- **Nothing simpler works:** local overlap alone brings the wobble back; one touch distance per knot can't hold a loose neighbour here and a tight one 100 m on.
- **Why 250 m:** it is the length lines already ease over (`SMOOTH_M`), and the slide's own length for small bundles. The mock-up she liked allowed 5 px of width per 100 px of line
  (T-7302-mockup.md, rule 2). In Warsaw 250 m gives 4.9 at zoom 14, 2.8 at 15 and 1.4 at 16; New York at 14 gives about 6. Anything shorter goes over that limit in Warsaw too.
- **Slide:** its length comes from the lines that leave or join, not from the size of the bundle. One owner, `easeChain`.
- Track rules: 0 rows added, 0 removed, 0 reworded. The rules go in docs/ui-map.md.

## The five gaps in the check, against the code
1. **Real:** trains add `curveShift` to two numbers (`laneSample` in `TRAIN_VS`), so returning three won't compile. rendererShaders.ts joins the files; trains take the first two.
2. **Real:** `curveRefs` doesn't carry a chevron's stored width loss; only `a_ramp` does. It shrinks to one number, it doesn't go (step 1).
3. **Real:** the table has four numbers per bend, but the profile, both shader reads and the test's stand-in use three. `bandBounds`, `offset` and `turned` must skip thinning.
4. **Dropped:** the knot stays 9 numbers. Its touch-distance field is reused (step 1), so the count doesn't move and drawnJoins.test.ts needs no edit.
5. **Real:** step 3 walks T-7295's `joints` and `jointAt`; strokePost.test.ts's 6 goes with the count on a move; the table below is fresh.
- **Two more, found here.** (a) A thinning bend can be half done at zoom 15, so it can't be added to the zoom 15 value as counts are today: step 1 stores both parts.
  (b) The old plan said ribbonSlots.test.ts mostly runs with packing off. It runs with it **on** (vite-node is a dev build), so ribbonSlots.z15.json will change.

## Changes, by file and function
0. **Measured, nothing left to do.** Green runs west to east through 441 (315 m), 442 (162), 467 (117), 472 (11), 477 (57). Its neighbor is Line 6, light blue: a different line, on its own
   track and drawn beside green, so it counts. The next line is over 80 m away, and a line's own other track never sets its touch distance (`placeAt` needs two different lines).
   At zoom 15 in Warsaw thinned lines touch at 10.1 m and full-width ones at 15.7 m. So 441 (5.2-9.8 m) is a real overlap, 442 (11.5-19.9 m) is where it ends, and on 467 and 472
   (20-43 m) nothing touches. Today `runWidths` carries 441's 5.17 m through 472, and green snaps wide on 477. That stretch, 442 to 477, is what she complained about.
   Green's width in px, worked out from the measured distances and the invariant (0 m = east end of 441):

   | Zoom | Full / thin | Today, 441 to 472 | 441 end, 0 m | 442 middle, 81 m | 442-467 joint, 162 m | 467 middle, 220 m | 472, 283 m | 477 middle, 317 m |
   |---|---|---|---|---|---|---|---|---|
   | 14 | 9.2 / 5.0 | 5.0 | 5.0 | 5.0 | 5.5 | 6.4 | 7.4 | 7.9 |
   | 15 | 10.6 / 5.9 | 5.9 | 5.9 | 7.3 | 8.9 | 9.8 | 10.2 | 10.4 |
   | 16 | 10.6 / 5.9 | 6.2 | 8.9 | 9.8 | 10.5 | 10.6 | 10.6 | 10.6 |

   Full-width lines last overlap at about 210 m (zoom 14), 135 m (15) and 50 m before the end of 441 (16). Compare the Zachodnia pictures with this table. If a width is off by over
   half a pixel, look for the fault in `lineThinning` or its bends and fix it; it is no reason to stop.
1. **Thinning is carried by the zoom bends** (bandConstants.ts). A `Bend` is a *move* (pitch, slope change) or a *thinning* (pitch where full widths touch, pitch where bands
   touch, weight for a second line, weight for a third), told apart by the weights. Four numbers everywhere a bend is read; reversing a stroke turns moves, never thinnings.
   - Each knot and band end keeps its loss at zoom 15 (Traffic reads this) and, in the old touch-distance field, the part no zoom changes: lines sharing a track, and everything
     with packing off. At a real zoom, loss = that part + the thinnings. The knot's count is likewise the part no zoom changes.
   - `curveShift` also returns thinning. A chevron gets one stored number, its unchanging loss, in place of `a_ramp`'s four, so packing off keeps its chevron width.
2. **`placeAt`** records per line where a second and a third line join its pool, each with both pitches from real half-widths: a lone line's own (train 1.24, tram 0.93 of the base
   width), a pool of two or more its bands. `ribbonSlots` takes each line's lone width share from its caller.
3. **`lineThinning`** replaces `runWidths` and `widthOrder`. Per line, before pins and chains: gather joins within 250 m along each stroke, from the edge of the overlapping stretch
   (not its middle), through `joints` with the distance travelled. Tightest first; a looser one counts only where nearer, and adds only its extra. Pitches are compared
   in steps of a tenth of a zoom level, so an even corridor keeps one entry. All ends at a joint read the same places, so they meet at one width.
4. **`easeChain`, `sweepKnots`, `sampleAt`:** with packing on they move lines only; each knot takes its thinning from `lineThinning`, and places where it changes slope become knots.
5. **`WIDTH_CHANGES`** (strokeWidth.ts): `plannedDouble` becomes `planned` (single and double), and the width test compares planned with built. `parting` and `stationBox` stay.
6. **Held:** the island widening (`lineSpreadPx`'s `g - W`).
7. **The slide** (`easeChain`, where the ease's length is chosen; packing on only). Length = 10 m of track per metre the furthest line can move at zoom 15, between 250 m and today's
   length. That move is half a bundled line's spacing (zoom 15, at that latitude) per line that leaves or joins, counted from the two walks' line lists, so all lines of a bundle get
   one length and stay parallel. Bends and nearby changes still cut it short (`straight`, never under 30 m). `context` keeps each walk's line list by its number.

## The slide: what the code does today, and the numbers
- **Confirmed:** an ease is 250 m + 50 m per line past two, at most 800 m, all on the side with fewer lines. So a line that has left a 13-line walk is still off its own track 800 m out,
  and the 12 that stay also take 800 m to shift half a place. **Not a plain one-line change:** published builds use the same line, so it must ask for packing.
- Steepest angle to the track, outer line, New York (at S-curve's middle, 1.5 x move / length). One bundled line is 12.4 m wide on the ground at z15, 21.5 at z14:

| Bundle, lines leaving | Today: length, z14 / 15 / 16 | Flat 250 m | This plan: length, z14 / 15 / 16 |
|---|---|---|---|
| 2, 1 leaves | 250 m, 3.7 / 2.1 / 1.1 | 3.7 / 2.1 / 1.1 | 250 m, 3.7 / 2.1 / 1.1 |
| 5, 4 leave | 400 m, 9.1 / 5.3 / 2.7 | 14.5 / 8.5 / 4.3 | 250 m, 14.5 / 8.5 / 4.3 |
| 8, 7 leave | 550 m, 11.6 / 6.8 / 3.4 | 24.3 / 14.6 / 7.4 | 435 m, 14.5 / 8.5 / 4.3 |
| 13, 1 leaves | 800 m, 1.2 / 0.7 / 0.3 | 3.7 / 2.1 / 1.1 | 250 m, 3.7 / 2.1 / 1.1 |
| 13, 12 leave | 800 m, 13.6 / 8.0 / 4.0 | 37.7 / 24.1 / 12.6 | 745 m, 14.6 / 8.5 / 4.3 |

- **Why 10 to 1:** it is 8.5 degrees at zoom 15, the turn limit in the mock-up she liked (T-7302-mockup.md, C and D). Zoom 14 gets up to 14.6, about a degree over today's worst here, but 5
  over today for a 5-line split. If the z14 pictures look sharp, 17 to 1 gives 8.5 degrees there and nearly today's lengths. Report that; don't tune it.
- Warsaw's spacing is smaller (10.0 m): 250 m up to 5 lines, 600 m for 12. On the equator (16.4 m) today's length is the cap from about 7 lines.

## Readers, from a search (master)
| Thing | Owner | Readers |
|---|---|---|
| touch distance (`contact`, `SOLO_CONTACT`) | `placeAt` ribbonSlots.ts:416, 478, 489, 504 | ribbonSlots.ts:550, 579, 916, 930, 970, 1052, 1101, 1206; networkLines.ts:555; bandConstants.ts:63, 249-254, 445-447 |
| `widthRamp`, `rampStart` | bandConstants.ts:58, 64, 302 | bandConstants.ts:183, 196, 254, 308, 319, 446; oneWayMarks.ts:457; strokeWidth.test.ts:129-136 |
| width loss | `bandAt` :185, `knotBand` :446 | networkLines.ts:529, 555; drawnJoins.ts:78; pick.ts:242, 252; rendererShaders.ts:300, 302, 324, 469 |
| bends, three numbers | `profileWithBends` :406, `bendWriter` :235 | bandConstants.ts:174, 187-188, 211, 315, 335, 343, 441; ribbonSlots.ts:943, 980, 1053; bandConstants.test.ts:59 |
| bends, whole entries copied | `BEND_FLOATS` :152 | strokePost.ts:79-86, 233; lineAhead.ts:233-239; rendererTrains.ts:173-180; rendererStrokes.ts:122 |
| `curveRefs`, `curveShift`, `a_ramp` | bandConstants.ts:285, 328 | oneWayMarks.ts:415, 457, 474, 611-613; rendererTrains.ts:166; rendererShaders.ts:1530 |
| `runWidths`, `widthOrder` | ribbonSlots.ts:549, 564 | ribbonSlots.ts:571, 576, 743 |
| ease length | `easeChain` ribbonSlots.ts:841 | ribbonSlots.ts:728, 835-836 (published, untouched); ribbonSlots.test.ts:366, 379, 678 |
| `WIDTH_CHANGES` | strokeWidth.ts:131 | strokeWidth.test.ts:829-835; docs/ui-map.md:122 |

## Deletes
- `runWidths`, `widthOrder`, `SOLO_CONTACT`, the constant `rampStart` share, the signed low/high touch pair on a band end, the count on a move, three of `a_ramp`'s four numbers.
- ui-map.md: the tightest place setting a whole stretch's width, and the slide's old length for packing on.
- **Kept, with its follow-up:** the packing-off path and its 250 to 800 m slide, since players still see them. T-7302 deletes both when her new drawing replaces them.

## What the player will see
Published builds: nothing. On 8800, a line on its own is full width, and stays so past tracks it doesn't touch. Coming up to a place where lines would overlap at that zoom, it narrows evenly over
250 m (about 170 px at zoom 15 in Warsaw) and widens the same way after. Lines stay on their own track until about 250 m before a small bundle; big splits start sooner, so the angle stays gentle. When
one line leaves a big bundle, the rest settle in 250 m instead of 800. Her green line at Warszawa Zachodnia starts widening where light blue moves away and is within half a pixel of full width where it snaps today (zoom 15); it is full wherever it is over 250 m from a real overlap. The Traffic view on 8800 gets
the same slide, and the 1 px gap between lines fades instead of switching. Nothing unasked is built. No player text, no changelog item (packing is off for players).

## Edit time, derived state, other trees
- Per edited line, over its own strokes: a 250 m window each way per 25 m sample, and one comparison of two short line lists per ease. No scan over stops, pairs or other lines, no cache skipped, nothing
  per frame. The shader reads a few more bends inside a fade; `bendWriter` throws past 127 per knot.
- Derived state: none kept. Thinning is worked out with the line's slots and dropped with them.
- Other trees: t7341 is open in networkLines.ts and lineAhead.ts, in other functions: rebase. No open tree touches ribbonSlots.ts, bandConstants.ts, oneWayMarks.ts or rendererShaders.ts.

## Production files
- `trainworld/app/src/map/bandConstants.ts#Bend#widthRamp#rampStart#SOLO_CONTACT#bandAt#addHinge#visitBends#bandBounds#bendWriter#writeBandEnd#curveRefs#bandGLSL#BAND_GLSL#trainBandGLSL#KNOT#profileWithBends#knotBends#knotBand#SMOOTH_M`
- `trainworld/app/src/map/ribbonSlots.ts#ribbonSlots#context#members#placeAt#valAt#runWidths#widthOrder#lineThinning#lineSlots#easeChain#turned#sampleAt#offset#sweepKnots`
- `trainworld/app/src/map/oneWayMarks.ts#*`, `trainworld/app/src/map/rendererShaders.ts#TRAIN_VS`, `trainworld/app/src/map/networkLines.ts#bandPoints#buildLines`
- `trainworld/app/src/map/strokeWidth.ts#WIDTH_CHANGES#WidthCase`
- `trainworld/app/src/map/ribbonSlots.test.ts#*`, `trainworld/app/src/map/bandConstants.test.ts#*`, `trainworld/app/src/map/strokeWidth.test.ts#*`, `trainworld/app/src/map/strokePost.test.ts#*`
- `trainworld/app/src/map/ribbonSlots.z15.json`, `trainworld/docs/ui-map.md`, `trainworld/DECISIONS.md` (thinning belongs to the overlap and fades over 250 m, replacing T-7258's one width per walk; the slide's 10 to 1)

## Tests and done command
- **New, packing on:** (a) no overlap within 250 m means no thinning, train and tram; (b) full where bands touch, at most a tenth of change over 25 m, every pitch; (c) every end at a three-way joint has the same
  thinning, also with a tight place 100 m up one branch; (d) a wobbling gap gives one dip; (e) forward and reversed agree; (f) the slide is 250 m when one line leaves a 13-line trunk, and
  no steeper than 10 to 1 at zoom 15 when 12 do (cap aside); (g) two lines leaving together stay parallel.
- **Changed on purpose, one question.py at launch:** `parting`, `touching`, `shared`, `tied` and the lone fold (T-7258's one width per walk); the straight trunk's 300 m slide becomes 250; the width loss
  column of ribbonSlots.z15.json where tracks part inside one walk (expected: "splay in one walk" and "pack move in departure"). Its slot and metres columns must not change.
- **Packing off comes out the same:** the cases that pass `pack: false` go unedited. One scratch script runs every scene with packing off on master and the tree: equal slot, loss, metres, count, bends and Traffic table.
- bandConstants.test.ts and strokeWidth.test.ts: CPU and shader agree on thinning, half done at zoom 15 included; planned is compared with built. strokePost.test.ts: a move's third number is 0.
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/<each of the four>.test.ts`, plus drawnJoins.test.ts; `node trainworld/checks/gates.mjs --change fix`.
- **Pictures, one game run,** own Vite, master beside the tree, `wait.final()`, Line view, zoom 14 to 18 every 0.2. Folder `C:\Users\anita\projects\maps\artifacts\trainworld\review\`:
  - Warszawa Zachodnia [20.9604, 52.2193], `C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-382.save`: `t7347-warszawa-zachodnia-z14-18.png`.
  - Woodside [-73.9012, 40.7450], about 17 lines, `trainworld/T-007-real-nyc.save`: `t7347-woodside-z14-18.png`.
  - **Best shot, the one to show her:** `C:\Users\anita\projects\maps\artifacts\trainworld\review\t7347-lone-green-before-after-z15.png` (Zachodnia, zoom 15, before and after).
  - For the builder only: Budki [20.9317, 52.21162] and Warsaw East [21.05795, 52.25264] at 14, 15, 16; Woodside in Traffic at 15; Zachodnia with `?published=1` at 15, the same picture on both sides.
  - Look for: a lone line thin over 250 m from any overlap (partly thin nearer than that is the plan), a step in width, a sharp angle at z14, wide lines covering each other, the wobble or order swaps back. Print the most bends at one knot and `lines.slots` beside master's.
- **Stop rules:** anything differs with packing off; a slot or metres value in the z15 file changes; a load throws; an I5 banner master doesn't have; one of the faults above.

## Estimate and builder
About 100 min, +40/-40, one run. Astra's runs in this code were shorter (T-7174 27 min, T-7188 20, T-7258 12), but this is about twice T-7174's change plus 84 pictures. Builder: Astra, which built all three.
If it runs long, steps 1-5 are a safe place to stop; step 7 stands alone.

VERDICT: simplest
