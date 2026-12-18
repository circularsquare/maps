# T-6900 plan: high speed lines look the same in every view

**Call made mid-build, 12-17 22:30 (orchestrator, to t6900):** Sheet change (her rule, 12-17): show a zoom sweep, every 0.2 zoom from 14.0 to 18.0, for the single, the ordinary double and the high speed double (master vs after), plus the island stretch at 15.0, 16.0, 16.5, 17.0. A compact strip per line kind is fine.

**Call made mid-build, 12-17 22:42 (orchestrator, answering t6900's question 1):** Yes. The aim is no visible jump between frames, and track spacing growing smoothly with zoom is expected. Check each sample's spans against the analytic geometry, and allow at most 0.5 px of change between neighbouring samples beyond what that smooth rail and width motion explains. Name the bound and how it is computed in your report. The sheet she sees stays the 14-18 sweep every 0.2, plus the island stretch. Question: "T-6900: At zoom 18 to 20 the real island spacing grows several pixels per 0.05 zoom step. A literal 0.5 px bound on white width is incompatible with g - W. I recommend checking exact spans against the analytic geometry at each sample and bounding discontinuities beyond continuous rail and width motion by 0.5 px. OK?"

**Call made mid-build, 12-17 22:44 (orchestrator, answering t6900's question 2):** OK, with one condition. Her words on E19: where a platform pushes the tracks apart it is still one stroke ('that should be assumed'). So two windows are fine only if together they cover the whole piece, meet end to end with no width or position jump, and the pushed-apart stretch itself is drawn as one stroke following both tracks. Make the test assert that too: no stretch of the piece drawn as two per-track strokes. If the pushed-apart stretch falls between windows and draws per track, that is a real failure: stop and report it with a screenshot, don't adjust the test around it. Question: "T-6900 stop rule: new t6004_pushed_apart_double_is_one_stroke_on_the_middle expected (1,1) pair on the whole piece, got (2,2). E19 groups matching ends only. I recommend correcting my new test to check one pair per matching window and distances to its two routed members, then continuing. OK or stop?"

**Call made mid-build, 12-17 22:56 (orchestrator, answering t6900's question 3):** Don't build master WASM from a temporary copy of your sim edits. Your tree's game json matches master; Toronto's data is mid-rebuild in world data's run, so the comparison save is unreliable for now. Use a fresh Berlin game (?new=1, never writes a slot) instead, with a built double track and an island platform laid the player's way through checks/lib/play.mjs. After shots: your tree. Baseline shots: the same layout on 8800 (http://localhost:8800/, master's drawing), one pass of the 14-18 sweep every 0.2 plus the island stretch, nothing more against 8800. Say in your report that the baseline came from 8800 and which commit it serves (a075294d). Question: "T-6900 screenshot blocker: comparison.save contains Bunsenstrasse etc and 3 lines in TWT7, but the tree master Wasm imports it as lastLoad file converted false, 0 lines Toronto and play reload times out. Is the seeded WASM stale or is there a known save loading fix? I recommend building master Wasm using a temporary copy of the sim edits and restoring those edits after baseline shots."

**Call made mid-build, 12-17 22:57 (orchestrator, answering t6900's question 4):** Yes, use your HEAD-renderer master sweep and the same comparison.save for the after sweep; that beats 8800 since the layout is identical. Keep the in-memory key fix in your scratch check only, no game code change for it, and name it in your report. Also say in one line whether isThisWorld comparing against registry.cities[0] could hit a player (a real save loading as another world), so I can file it if so. Question: "Update T-6900: identified exact error isThisWorld compares save tor against registry.cities[0].id nyc. Correcting that key only in memory for the fixture made the original Berlin comparison.save load successfully with all 3 lines and no I5. I have captured the master sweep using HEAD renderer files on 6154 before rebuilding Wasm. Can we use these and same original fixture after instead of 8800, to guarantee identical layout?"

**Call made mid-build, 12-17 23:05 (orchestrator, answering t6900's question 5):** Keep the approved model. Report the Leeds four-track slivers and the Berlin terminal's striped single rail and crossover as remaining issues, each with its screenshot copied to artifacts/trainworld/review/ and a follow-up written out (line, title, context, goal) for me to file. Say plainly whether the four-track approach still shows a visible width jump where it meets the double, since that is what she called jarring. Question: "T-6900: sheet.png shows clean continuous white on paired HSR. At Berlin terminal the line uses one rail and a crossover, each still striped. Leeds curve-17.png still shows thin slivers on the four-track approach then 2 clean rails on the double, as predicted by the plan for 3+ tracks. I recommend retaining the approved model and reporting this as a remaining issue for another task. OK or change?"

**Call made mid-build, 12-17 23:06 (orchestrator, answering t6900's question 6):** OK: leave them in your scratch folder and name each path in your report; I copy them to review at landing. Question: "T-6900: artifacts/trainworld/review is outside writable roots; please copy scratch/t6900/sheet.png, curve-17.png, after-island-16.5.png and dark.png to review at landing as in landing 1. OK?"

**Call made mid-build, 12-17 23:24 (orchestrator, answering t6900's question 7):** Keep 'built double track'. Instead change 'down the middle that follows the tracks' to 'down the middle, following the tracks' (30 words, same meaning). Quote the final row wording in your report. Question: "Source gate refuses the exact approved E19 at 31 words, max 30. May I remove the second track in built double track, leaving built double, to reach 30 with the same meaning? Otherwise the exact wording requires your override."

**Call made mid-build, 12-17 23:30 (orchestrator, to t6900):** Opus visual review: trainworld/notes/T-6900-visual-ob.md (main tree). PASS for built doubles across the 14-18 sweep, the through island, trains, stations and dark map. One FIX: at Bunsenstrasse (zoom 16.5-17) the terminal crossover is worse than master: thin per-track strands each with their own white stripe step up to a visibly thicker band where they join the double (review/t6900-ob-after-island-16.5.png around x 640); master was one even width. Fold it in: draw a high speed line's single-track strokes the same width and stripe as one side of the double, so the join has no width step; that should also fix the Leeds four-track join (curve-17.png, her first picture's spot). Also take one closer shot at Friedrichstrasse zoom 17 where the upper yellow track left of the platform may look thinner than the lower one; fix it if real. Same rules as before: ask before changing a test's expected result, loosening a check or changing a rule; E19's approved wording stays. Then rerun the zoom sweep sheet (14-18 every 0.2 plus the island stretch and the Leeds curve), your tests and gates, and report with the new screenshot paths.

**Call made mid-build, 12-17 23:31 (orchestrator, answering t6900's question 1):** Don't change the assertions yet: making every high speed single thinner with no stripe is a visible change she didn't ask for, so it goes to her first. Instead make one comparison sheet, no test changes: rows (a) your tree as reported, (b) side-ink parity for high speed singles as you propose; columns: Bunsenstrasse terminal at 16.0, 16.5, 17.0, the Leeds four-track join at 17, and an isolated high speed single far from any double at 14, 16, 18. Leave it in your scratch folder, revert the parity code so the tree is as it was at your last report, and report with the sheet path, a one-line description of each row, and which you'd pick. I'll put it to her. Question: "T-6900 resumed: propose a built high-speed single row in Line view has no own stripe and gets the coloured width of one side of a double, min(W,(W+G-S)/2), with 1px floor. This includes true singles and crossovers, unlike bare track, shared ribbon slots, Traffic or blueprints. It changes strokeWidth.test.ts single width, pair vs single outside width and stripe equality expectations in Line only. OK to update those assertions to exact side-ink parity? Far out this makes isolated HSR singles thinner. Alternative keep W and fade their stripe when parting, but that still steps at zoom 16.5."

**Call made mid-build, 12-17 23:36 (orchestrator, to t6900):** New input from her, which may replace the approach (her words): 'in general i want the look of a high speed to look kinda like a tram, i thik the simplest way to do this is just a stripe of the line color with a white stripe running along its center. which i think we already do with trams with 2 white stripes. so i thik we can just reuse the exact same code? not sure why this is hard.' After the comparison sheet, before any more building: read how trams are drawn now (the code path, singles and doubles), and write in your notes and report (a) exactly how tram track is drawn, (b) whether high speed can reuse that exact path with one centre stripe, for singles, doubles, the island stretch, the Bunsenstrasse terminal and the Leeds four-track join, (c) what that would look like at each and whether any width step remains, (d) which parts of your current diff it would make unnecessary (pairing in compile.rs/polylines.rs, the spacing encoding, the width rules) and what it would still need. Add a row (c) to the comparison sheet with the tram path applied to high speed if you can do it in under 30 minutes without changing tests; otherwise describe it. Then stop and report; don't land-prepare either version.

**Call made mid-build, 12-17 23:42 (orchestrator, to t6900):** Decision (orchestrator, on her 'pick by urself' and her tram wish): row C. High speed strokes reuse the tram shader with one centred wire (offset zero), replacing the built high-speed stripe calculation; keep E19 pairing, spacing encoding, continuous widths and picking. Build it, keep R38 and E19's approved wording, update the tests that the stripe change touches only where their expected result is about the stripe being replaced (list each with why), and rerun the zoom sweep sheet (14-18 every 0.2 plus the island stretch, Bunsenstrasse 16-17 and the Leeds curve) with master beside it, your tests and gates. Same rule as before: ask before changing any other expected result or loosening a check. Report with the screenshot paths.

**Call made mid-build, 12-18 00:10 (orchestrator, answering t6900's question 1):** Yes: keep '... down the middle, following the tracks.' (30 words). She approved that shortened wording 12-17 night. Gate unchanged. Question: "The original E19 quote ending down the middle that follows the tracks has 31 words and the gate refuses it. The tree on resume ended down the middle, following the tracks. I would restore that previously passing 30-word wording and leave the gate unchanged. Is that the approved wording to keep?"

**Call made mid-build, 12-18 00:14 (orchestrator, to t6900):** Opus visual review of round C (notes/T-6900-visual-c.md, main tree): PASS for doubles, Leeds join, Bunsenstrasse 16.5/17, singles and Friedrichstrasse. Two checks, each needing one close shot (map size, not a thumbnail), master beside tree: (1) Bunsenstrasse terminal at zoom 16.0 around the join: thin wired strands step up to a heavier band with a round knob where master merges evenly; if real, fix the knob/step at the join (no new visible feature, keep E19). (2) Leeds platform at zoom 16.5-17: train carriages look hatched in round C; make sure the wire is drawn under trains, never over them; fix if it is over. Then rerun only those two shots plus your tests and gates, and report with the close-shot paths. Neon code review is running in parallel; I'll pass findings if any.

**Call made mid-build, 12-18 00:17 (orchestrator, to t6900):** Neon code review finding too (notes/T-6900-review.md, main tree): pick.ts (around 249-261 and 447-536) and trackHover.ts (231-242) pass laneReachPx as best when testing n.lines after topSeg already offsets lines to their drawn rails, double-counting the half-pitch and hitting lines far outside their rails and inside islands at zoom 18-20. Use SLOP_PX plus the drawn rail half-width for n.lines, and add an off-centre-inside-the-island check to crossoverPick.test.ts. Fold it into this round with the two close shots.

**Call made mid-build, 12-18 00:27 (orchestrator, answering t6900's question 1):** Agreed: keep unshared ends on their actual rails and keep the middle pin only for shared ribbons; the pin is left over from the old model where the double drew at the middle. Update the ribbonSlots.test.ts:1016 expectation (it asserts the pin rule being replaced; say so in your notes) and check drawnJoins.ts banded I5 against the matching drawn rail with the tolerance unchanged. No taper. Question: "The 16.0 knob is real. ribbonSlots.ts pinFor pulls two unshared crossover strokes onto the middle of the double even though E19 now draws the double at true spacing. At the join the pull is 4.37 m per side times bandOn 0.28 while the paired stroke still spans all 8.78 m. I propose keeping unshared ends on their actual rails, retaining the middle pin for shared ribbons. This needs changing the pair joint expectation at ribbonSlots.test.ts:1016 and checking drawnJoins.ts banded I5 against the matching drawn rail for these joins with unchanged tolerance. Alternative taper the double to meet the p"

## Step 4, one band (design round 2, 12-17)
Read only: master plus the tree's diff. Her ask (12-17): "i thought it was already like a wide thing with a white stroke
on top of it. can we do that?" Replaces the Step 4 redo's parting (`parted`, modes 2/3 for Line-view lines), the
21:05 call's "per-track rows drop their stripe", T-6908's stripe-only middle row and the old Landing 2.
**Cause of s4b's slivers:** `compile.rs#shares_line_stroke` refuses the whole piece when platforms push a track aside
anywhere on it, so each track is its own row with its own stripe; and `polylines.rs#stroke_groups` refuses a pair
whose rails are over one pitch apart (`PAIR_LIMIT_M`) anywhere.

**Invariant (I-B).** A Line-view line on any built double is one stroke on the middle of its two tracks, W + g wide
(W the tree's `lineWidthPx`, g the tracks' true spacing on screen at that point). Across it: see-through for
|x| < (g - W)/2 (when positive), the stripe colour (`u_casing_rgb`, as today) out to max(S, g - W)/2, the line colour
beyond; its casing pass is see-through for |x| < (g - W - cas)/2. S = 2 x STRIPE_SHARE x W (36%) on high speed, faded
by `u_hsr.w` as now, 0 on every other line. A single is the same with g = 0. Checked: the colour and see-through
pixels are exactly those of two strokes W at +-g/2 with their casings (when they overlap, their union W + g); the
only addition is white paint over the tracks' inner edges while g - W < S. Every edge is a max of continuous terms
in zoom, so nothing switches: zoomed out a band with a stripe, zoomed in the white is exactly the space between.

**Pushed pieces: the pair follows its spacing.** The data is already there: a pair row's points lie midway at
every point (`sample_mid`) and carry the spacing per point (`a_lane`, per vertex, read as `lfm`), but it is clamped
to one pitch twice (sim `.clamp(0, 1)`; app byte 255 = 4 m). Island spread is 10 m (2.5 pitches), the widest double
26 m (`TRACK_PITCH_MAX_M` + `PLATFORM_STRIP_M`). So the sim sends the pair, the app widens the byte:
- **sim compile.rs `shares_line_stroke`:** drop `!spread_all().pieces.contains(&e)` (planned track stays excluded).
  **polylines.rs:** `PAIR_LIMIT_M` = `TRACK_PITCH_MAX_M + PLATFORM_STRIP_M + SAME_S`; `sample_mid` lane = gap /
  `TRACK_PITCH_M`, clamped only at 0. `drawn_by_track` (trains per track) unchanged. Previews keep 0-255.
- **app lane byte:** one constant `LANE_ONE = 36` (one pitch; 7.08 pitches max, 11 cm steps, a plain double exact)
  replacing literal 255-as-one-pitch: railPolylines.ts `lineRailsOf` (encode, clamp 255), networkEdges.ts :196,
  :233, :273, trackStrokes.ts defaults (:89, :267, :286) and preview intake (:303, sim's 0-255 x LANE_ONE / 255),
  networkLines.ts `laneAlong`, :733-734, drawnJoins.ts `drawnEnd`, pick.ts :214; STROKE_VS `lfm`, `lv`, `lv2`
  read `a_lane * (255 / LANE_ONE)`. Trains, picks and I5 joins then follow the true spacing.
- **STROKE_VS (on the tree):** keep `lineWidth` (W, box `min(W, u_cap)` before g), `lineStripe` (from W), `lineK`
  without `u_hsr.x`, `closed`, the cap rule. Built Line-view lines draw only lane mode 0; delete `parted`, the
  `lineView && (... == parted)` discard and the `builtLine` mode 2/3 width. Pass the see-through half width (w/2
  minus the pass's track width W + extra + cas) per vertex, packed with `v_stripe` under a new flag (T-6829's eight
  varyings). Tram wires: offset max(WIRE_OFF x w, lfm x G/2), so they reach each track's middle before it parts.
  **STROKE_FS:** the three zones above (see-through by alpha, as `ROAD`'s middle). Ribbons are mode 0 already.
- **rendererDraw/Parts:** `laneModes(.., "line")` returns [0]; `linesApart` stops picking line modes (keep it for
  T-5198's order). Keep `lineWidthPx`, `bandFold`/`bandStrength`, bandViews, `ghostPass`. Traffic, blueprint
  lines and bare track unchanged.

**Ordinary doubles: same shape, S = 0** (one rule, her Lines 1 goal). Pixels equal the tree's redo (white opens from
0 where g = W); new is only one stroke instead of two on pushed pieces, and no seam where the pair met per-track rows.

**Track rules.** E19 old: "Rows with matching ends on each track share a middle stroke on built doubles within one
pitch without separating platforms." New: "Rows with matching ends on each track of a built double share one middle
stroke, which follows the tracks' spacing, also where platforms push them apart." Test column: the renamed test.
R38 adds: "; on a high speed line the white between two tracks is never narrower than its centre line." 0 added, 0 removed.

**What the player will see** (Berlin; px; white = high speed centre or the gap)
| Zoom | Single | Ordinary double | High speed double | High speed beside an island |
|---|---|---|---|---|
| 12 / 14 | 6.3 / 9.2 | band 6.6 / 10.6 | same band, white 2.3 / 3.3 | band 7.2 / 12.7, white 2.3 / 3.3 |
| 15 to 16 | 10.6 | band 13.4 to 16.2 | band, white 3.8 | band 17.6 to 24.6, white 3.8 |
| 16.05 to 16.5 | 10.6 to 8.8 | band to 17.7, then 16.8 | white 3.8 to 3.2 | two lines from 16.05, white 3.8 to 11 |
| 16.56 to 16.75 | 8.8 to 6.6 | white opens from 0 at 16.56, 2.8 at 16.75 | white 3.2 to 2.5, two lines from 16.72 | white 11 to 17 |
| 17 / 18 | 6.4 / 10.8 | white 4.8 / 11.7 | same as ordinary | white 21.5 / 45 |
Along the island's approach the white widens smoothly with the real spacing; nowhere three slivers or a band with no white.

**Tests.** polylines_tests.rs `t6004_pushed_apart_double_keeps_a_stroke_per_track` becomes
`..._is_one_stroke_on_the_middle`: was no pair and a stroke per track; now one `LINE_PAIR` stroke, points midway
(0.01 m), lane = the rails' gap in pitches (2.5 at the platform, 1 at the ends); its "pitch/2 from a rail" check
(:358) becomes half the gap there. strokeWidth.test.ts: the tree's Line-view `laneModes` [0, 2, 3] becomes [0]; the
tree's per-track width and parting checks are replaced by one test, spacing 1 and 2.5 pitches, zoom 9-20 in 0.05
steps: colour and see-through spans equal two tracks at +-g/2 (0.25 px), white max(S, g - W), no step over 0.5 px
between samples, S = 0 for ordinary. Lane tests reading 255 (railHit, crossoverPick, ghostLocal, lineAhead,
bandConstants) read `LANE_ONE`, same meaning. `t6431_boblovespi_joins_meet` or any other changed expectation: ask.
**Sheet:** same Berlin spot, Line view, master vs after, zooms 15.0, 15.4, 15.6, 16.0, 16.5, 16.7, 16.8, 16.9, 17.0;
rows single, ordinary double, high speed double, high speed beside the island (the stretch that was per track), plus
one curve at 17.0, one dark theme frame at 16.7 and a train at the island at 17.0. No I5 banner on the save.

**Estimate:** about 150 min (sim 25 with tests and WASM, lane byte 35, shader 40, tests 25, sheet 25). It belongs in
this tree's landing: it rewrites the same shader lines the tree changed, and the tree without it fails s4b (worse than
master at 16.7). Not asked for: two lines sharing a pushed double now ribbon there as elsewhere (check one shot); tram
wires move to each track's middle from g = 0.5 W; at a crossing, what is under shows between a high speed line's
tracks once they part (as with two tracks today). Left: 3+ track pieces stay per track, each with its own stripe.
Weighed: drawing the pair as two tracks (modes 2/3 at `lv` offsets) plus painted inner edges gives the same pixels
with exact bends, but ribbons, `pairExtra` and the Direction split live only in mode 0. Watch bends: a joint's round
cap can narrow the see-through by about a pixel on a sharp curve.
VERDICT: simplest

**Call made mid-build, 12-17 20:36 (orchestrator, to t6900):** Your build failed its Opus visual review (trainworld/notes/T-6900-visual-s4.md): the 4 px switch is a 4x width jump at about zoom 15.5, just past your sheet. A design round wrote the simpler model: read '## Step 4 redo (design round, 12-17)' at the top of trainworld/notes/T-6900-plan.md (on master; it says what to keep and what to undo in your tree), and fix every gap its Neon check lists (trainworld/notes/T-6900-s4redo-check.md, item 5). Both 'Not asked for' items there are decided: build them (station-box tracks at the one line width; the high speed white centre line at 36% of one line's width). Update the tests whose expected values the design changes and list each with old and new value. A failing test otherwise: fix your code and keep going; ask before changing any other test's expected result. New sheet: the same Berlin spot at zooms 15.0, 15.4, 15.6, 16.0, 16.5 and 17.0, before (master) and after, with a single track, an ordinary double and a high speed double; judge it yourself for any width jump between neighbouring zooms before you report.

**Call made mid-build, 12-17 20:55 (orchestrator, answering t6900's question 1):** Yes: have bandViews sample each scale's real last full shift from the same fold function the drawing uses (one source for where a ribbon folds), keeping the 1 px gap limit and the parted-rails check unchanged. Say in your report which sample points moved, from what to what, and confirm the I5 banner is gone on the Berlin save without any limit loosened. Question: "Redo Berlin comparison.save produced an I5 drawn gap banner, 2.00 px banded on pieces 14 to 13. drawnJoins.bandViews samples G=4 as last full shift, but narrowest tram width at scale 0.5 is 3.22 so the ribbon is already folded then. It compares a pair centre with a single rail while the strokes actually cover both rails. I propose sampling the actual last full shift for each scale using the same fold function, keeping the 1px check and parted-rails check unchanged. OK to change these sample points per the plan reader fix?"

**Call made mid-build, 12-17 21:05 (orchestrator, to t6900):** Second visual review FAILED (trainworld/notes/T-6900-visual-s4b.md): the orange high speed double shows three or four thin slivers along the whole stretch at 16.0, 16.5 and 16.7, not only at the island crossover (her picture 1), and at 16.7 that is worse than master. Mid-build call: bring into this landing the part of T-6908 the design already named: a high speed per-track row that has a partner track draws no centre line of its own, so a parted pair reads as two clean lines with their natural white gap (her picture 3). The middle row that draws one shared centre line on one-band pieces near platforms stays T-6908's; don't add it here. Before coding, name from the code why this whole stretch is drawn as per-track rows, and say whether that is right; if dropping the rows' own stripe can't make every zoom read as one band with one centre line or as two clean lines, stop and report. Same tests rules as before. New sheet: the same frames plus 16.8 and 16.9, and judge the orange line at each zoom against her three pictures before you report.

## Step 4 redo (design round, 12-17)
Read only, master 88047da42 plus the tree's diff. Replaces step 4's "fully parted lane width once 4 m is 4 CSS px"
(notes/T-6900-visual-s4.md: a 4x jump at zoom 15.5). Cause: master parts lines at `t > 0` (4 m = 7 px) while a line is
still 10.6 px, so from 7 to 8.3 px two overlapping strokes draw her solid band, and pushed per-track rows each draw a
stripe (three slivers); the tree moved the switch to 4 px and dropped the ease, so the width jumps there instead.

**Invariant (I-W).** A Line-view line has one width W by zoom, the same on single track, on each track of a double and
on a double's middle stroke: the line ramp (`linePx`, 10.6 px from zoom 15) easing to the 2.4 m lane as 4 m goes 7 to
10 px (`mix(core, lt, t)`, then `LANE_NARROW`). These are master's numbers for a single line and each parted track
today; only the middle stroke and the parting change. A double is one stroke W + G (G = 4 m on screen) until its two
tracks' strokes would leave at least as much white as the one stroke shows, G - W >= S (S the centre line: 36% of W on
a high speed line, faded as now; 0 on others), then two strokes W at +-G/2. At that moment both forms paint the same
pixels (blue (W+G-S)/2 a side, white S), so nothing jumps and no two strokes overlap. With S = 0 this is bare track's
rule, `rendererDraw.ts#strokeUniforms` `bareApart = G > singlePx`, with the line's W for the track's width. Lines keep
no high speed multiplier (tree, her 12-17).

| Zoom (Berlin) | 4 m | Single | Double | High speed double |
|---|---|---|---|---|
| 12 / 13 / 14 | 0.3 / 0.7 / 1.4 px | 6.3 / 7.7 / 9.2 | one band 6.6 / 8.4 / 10.6 | same band, white 2.3 / 2.8 / 3.3 (master: 1.125x wider at 12) |
| 15 to 16.35 | 2.8 to 7 | 10.6 | band 13.4 to 17.6 | same band, white 3.8 |
| 16.35 to 16.59 | 7 to 8.3 | thins 10.6 to 8.3 | band 17.6 to 16.5 | band, white 3.8 to 3.0 |
| 16.59 to 16.75 | 8.3 to 9.3 | 8.3 to 6.8 | two lines, white opens 0 to 2.5 | still one band, blue 6.8 a side of 2.5 white |
| 16.75 to 17 | 9.3 to 11 | 6.8 to 6.0 to 6.4 | white 2.5 to 4.6 | two lines from 16.75, white 2.5 to 4.6 |
| 18 | 22 | 10.6 | white 11.4 | same |

Station box (from zoom 14): every track through it is min(W, box cap) in both forms, a one-stroke double that plus G,
parting by the same test with that width. Line thickness setting k scales W; below k = 0.66 lines part before shared
ribbons finish folding (4 m = 7 px): the worker reads whether slot shifts reach per-track strokes and, if so, ends the
fold at the parting test instead of 7 px (one number, no branch).

**Changes against the tree's diff.** Keep: `lineK` without `u_hsr.x`; `closed` not collapsing built lines by `t`;
`laneModes(apart, look)`; `ghostPass`; bandConstants.test.ts; the ui-map.md high speed bullet. Undo: `wl = builtLine ?
lt : ...` (the ease is W); `linesApart = lanes.grow > 0`; Traffic lines' `apart` and the pale band's `0.6` (back to
`lanes.t > 0` and `0.6 * t`: Traffic close in is landing 3); ui-map.md's "4 CSS px" and "as soon as this fold starts"
sentences and notes/T-6900.md's Leeds paragraph (rewritten to this). Add:
- strokeWidth.ts: `lineWidthPx` (W from zoom, dpr, k and laneState), the one owner; strokeDraws and tests read it.
- rendererShaders.ts#STROKE_VS `main`: W once per line stroke (kind, wmul, mute, ease), used by mode 0 (W + lfm G and
  the band terms as now) and modes 2, 3; per stroke `parted = G - W >= S`, mode 0 drawn only unparted, 2 and 3 only
  parted. Centre line half width STRIPE_SHARE x W, the line's width, not the stroke's W + G. Box cap: each track
  min(W, `u_cap`) in every form, `u_cap` applied before G is added; drop modes 2, 3's `0.5 * u_cap` (master halves a
  single through a box at 16.35). Grey stripe half width (her 12-17): key on lm == 1 on built track in Line view,
  dropping the `t` / `u_lanes.z` condition.
- rendererDraw.ts#strokeDraws: Line-view lines `[0]` while G <= W, else `[0, 2, 3]`, the shader picking per stroke;
  T-5198's under/over order keys on G > W.

**Tests.** strokeWidth.test.ts: the middle-vs-two-tracks loop runs every zoom 9-20 (the tree's dropped `t > 0` skip
stays), per-track width expected `lineWidthPx` (10.64 to 4 m = 7 px, 9.09 at 16.5, 6.0 at 10 px), not the tree's
`share * G` (2.4 at 4 px); new: at each kind's parting zoom (ordinary, high speed, tram, muted) one and two strokes give
the same blue and white to 0.5 px, and parted strokes never overlap (W < G); the centre line is the same on a single and
a middle stroke (was 18% of each stroke); laneModes samplers pass G > W for Line view (tree: `z > 0 || t > 0`,
`lanes.grow > 0`), `t > 0` for Traffic; box: min(W, cap), one stroke plus G. bandConstants.test.ts: as in the tree.

**Sheet.** scratch/t6900/comparison.save, the spot east of Bunsenstrasse, Line view, zooms 15.0, 15.4, 15.6, 16.0,
16.5, 17.0 and 16.7 (between the two partings), master vs after; rows single, double, high speed double, plus the
station box. One sheet, scratch/t6900/sheet.png; name any cell with three slivers or a band with no white.

**Not asked for**
- Station boxes: each track of a parted double is drawn up to the box's cap, twice today's width there, and singles no
  longer halve at zoom 16.35. OK?
- A high speed double's white centre line is 36% of a line's width (3.8 px from zoom 15), not of the whole band (5.8 px
  at zoom 16 today): a little thinner. OK?
- Left for T-6908: high speed per-track rows beside island platforms still show two stripes (three slivers) from about
  15.5 to 16.75; T-6908 must drop those rows' own stripes as well as add the middle row.

Weighed: W flat at 10.6 (no ease) deletes one mix but makes her picture-3 zoom a 20 px band until 16.95; a stripe
fading to nothing at G = W gives one parting zoom for all lines but a band with no white at 16.59 (her picture 2).
VERDICT: simplest

**Call made mid-build, 12-17 18:59 (orchestrator, answering t6900's question 1):** Yes: keep the sheet in scratch/t6900/sheet.png and name it in your report; I'll copy it to review at landing. Carry on. Question: "T-6900: review/t6900 is outside the writable roots and worker_copy only accepts tree/scratch/temp. Can the orchestrator copy scratch/t6900/sheet.png to review/t6900/sheet.png at landing? I recommend that handoff to respect the shared artifacts rule."

**Call made mid-build, 12-17 19:12 (orchestrator, to t6900):** Review findings: trainworld/notes/T-6900-review.md on master (Neon, FAIL). Its PLAN CHANGE is settled by her 12-15 call (no light fill between a line's two tracks): in Line view, the bare high speed track's grey stripe must not show in the parted gap under a line on plain doubles either; fix that. Also remove the dead lm==1 shader conditions. Rerun the strokeWidth/bandConstants tests, typecheck and gates, refresh the sheet in scratch/t6900/sheet.png, and report.

**Call made mid-build, 12-17 19:13 (orchestrator, answering t6900's question 1):** No: unused high speed track keeps its grey stripe, unchanged from today (it's how a player sees the track is high speed). Don't add coverage data in this landing. Leave the stripe as it is under served track too, remove only the dead lm==1 shader conditions, and say in your report that the stripe under a line's gap moves to T-6908 (which adds the sim's middle row and so knows where lines run). Then finish as asked. Question: "T-6900 review: built track has no per-stroke line coverage flag. I recommend omitting mode 1 on all built track in parted Line view (including unused track), preserving Traffic, overlays, blueprint and ghost. Limiting this to served track alone needs new coverage data. Is the all-built Line-view rule OK?"

**Call made mid-build, 12-17 19:15 (orchestrator, to t6900):** Anita on your Berlin sheet (12-17): 'it still occasionally goes solid when i dont think it should'. In your report, name each place on the refreshed sheet where a line reads as one solid band instead of two tracks (view, zoom, between stations or at the island), and why. Fix the ones that are Line view and in this landing's scope; list the rest for T-6908/T-6909.

**Call made mid-build, 12-17 19:16 (orchestrator, to t6900):** Change to my last answer, from Anita (12-17): 'lets also remove the grey stripe. i think its confusing cuz it looks like a track.' So do your proposal: omit the grey stripe (mode 1) on all built high speed track in parted Line view, unused track included; Traffic, overlays, blueprint and ghost stay as they are. No coverage data needed.

**Call made mid-build, 12-17 19:22 (orchestrator, to t6900):** Anita changed her mind (12-17): 'lets not have the grey stripe come off. rather lets make it half width.' So keep the grey stripe (mode 1) on built high speed track in parted Line view, unused track included, at half its current width. Traffic, overlays, blueprint and ghost unchanged. Refresh the sheet and report.

**Call made mid-build, 12-17 19:58 (orchestrator, to t6900):** Anita, 12-17, on 8800 at 5cfe45175 (Leeds, near Edward St and New York Road; her save artifacts/trainworld/scratch/t6900/fetched/leeds-day-2.save, pictures in that folder): 'i also think it's not just the extra width thats an issue. first screenshot: 3 thin blue lines, then 2 thick blue lines, then 2 thin blue lines. second screenshot: 2 thin blue lines, then 2 thick (so thick they touch and dont show any white between them), then 2 thin blue lines. third screenshot: just 2 lines. this looks good. these 3 screenshots are taken of the same spot at pretty similar zoom levels. it just is quite jarring.' Picture 3 is the target everywhere. This is inside T-6900's Goal (one width rule, the gap never vanishing), so it is part of this run. Before fixing, read from the code which forms a high speed line on a double can be drawn in between those two stations (one stroke for both tracks vs one per track, the centre stripe, the zoom-dependent width) and what switches between them at nearby zooms; name the cause in your report, then make every zoom draw it as picture 3 by one rule, not a new branch. Show the same spot at the three zooms before and after on one sheet. If it needs files outside your launch, go ahead and list them.

**Call made mid-build, 12-17 20:01 (orchestrator, answering t6900's question 1):** Approved: the shared rule for all lines (the fully parted lane width once the ribbon folds, G > 4; mode 0 only farther out; Traffic rider band as the plan says). One rule for every line is what her goal asks ('A line's width depends only on how many lines run beside it') and her 'siplify this yes'; no high-speed-only branch and no threshold nudge. Update the tests that expected the old easing to the new rule, and list each one in your report with its old and new expected value. Your sheet shows the Leeds spot at her three zooms before and after, plus one ordinary double-track line and one single-track line at the same zooms, so the change to other lines is visible. Name any place that still goes solid or shows three slivers. Question: "Leeds: at spacing G <= 7px mode 0 puts a stripe inside each per-track row (three blue slivers), at G just over 7px modes 2/3 lose the stripe but still blend from 10.64px down to 0.6G (overlap), and stations cap separately. I propose using the existing fully parted lane width directly for both views once the ribbon starts folding (G > 4), keeping mode 0 farther out and Traffic rider band per plan. This changes all lines and tests that expect the old easing. Alternative is limiting to high speed via another branch, or moving the threshold. Do you approve the shared rule and updating test expecta"

**Call made mid-build, 12-17 20:05 (orchestrator, answering t6900's question 2):** No probe in checks/: one-off scripts go in your scratch folder (artifacts/trainworld/scratch/t6900/), run by full path with node, deleted or left there, never landed. The slow loads are likely the machine: a 40-save check is holding cores for about 10 more minutes. You don't need her save to show the cause: build the sheet on a fresh Berlin game with a high speed line laid on double track the game's way (the three looks at nearby zooms, plus an ordinary double and a single track), and add her Leeds spot only if it loads on one more try once cores free up. Name the zooms you used. Question: "Leeds reload via play.mjs timed out twice (60 and 165 seconds), first left the page closed. Can I use a temporary checks/t6900-probe.mjs via lib/play.mjs with saveVia post on hosted :6131 to capture her save if it is still closed? I recommend this to see the actual load error, and will delete it after."

Written against master 106373aba. Read only; nothing run. Cause and pixel samples: notes/hs-drawing-2026-12-17.md (the
survey); earlier: notes/line-width-changes-2026-12-14.md. Her pictures: artifacts/trainworld/review/hs-drawing-2026-12-17/her-2..6.png.
**Over 150 minutes in all (about 205), so three landings, each its own task:** T-6900 is landing 1; the orchestrator
files landings 2 and 3 (titles and goals below). Builder: Astra for all three.

## Simplest model and invariant
- **Invariant (I-HS):** a high speed line on double track looks one way whichever form the sim sends it in (one middle
  stroke, or one stroke per track) and in Line and Traffic alike:
  - while its two tracks touch (lane mode 0): one band, the line's own width plus the tracks' spacing, with one white
    centre line on the middle of the two tracks, its width one share of the line's width, shown from the same zoom in
    both views;
  - once they part (lane modes 1-3): its two tracks, each its own stroke and casing, nothing of the line's colour
    between them (her 12-14/12-15 yes, DECISIONS.md 2026-12-14).
  - Only the line's own width may differ between views: riders in Traffic, by design.
- **Why not one form from the sim** (the store-once answer): dropping the middle stroke would change every line on every
  double (4 strokes where two lines share a double, against the widths T-6176 tuned on pair strokes; trains, picking,
  chevrons and joins read strokes), and two per-track strokes still have no owner for a centre line between them.
  Keeping both forms and giving the centre line one owner, the middle of the two tracks, is smaller. Landing 2 sends that
  middle as a stripe-only row where the sim sends per-track rows; on a plain double the middle stroke already is it.
- **Widths of the two forms already match** on a plain double while the tracks touch: both are 1.24 W x high speed
  factor + G (survey table). Landing 1's first test proves it; if it fails, stop and report (that is T-6592's ground).
- **Near stations** per-track strokes follow tracks the platforms push apart, so the band widens and parts there. That
  is R38 ("drawn exactly as n single tracks at their true offsets"); with the centre line between them it reads as the
  tracks parting. Not changed.
- **Track rules:** 0 rows added, 0 removed. E19 is reworded in landing 2 (the middle row on a pushed double draws only
  a high speed line's centre line), same count; R38 already states the parted look.

## Landing 1, T-6900: "High speed lines: one look in Line and Traffic" (app only, about 75 min)
Fixes her-3 (bulge), her-4 and her-6 (pale patch), and the Line/Traffic differences.
1. **Test first** (strokeWidth.test.ts): Line and Traffic view, high speed, zoom 9 to 20 in 0.1 steps while the tracks
   touch: the middle stroke's outer width equals the outer edge of two per-track strokes at +-G/2. Stop rule: this test
   on master's shader slice; any miss over 0.5 px goes back as a report with the table, nothing else built.
2. **Line view, parted: lines drawn as tracks** (12-14 plan A.2). STROKE_VS `main`: a Line-view line stroke (not
   Traffic, not blueprint) in lane modes 1-3 takes the branch bare track uses (`bareOpen`'s parted branch: each track
   its own width and casing; mode 1 draws only a high speed centre line, `STRIPE_ONLY`). Lane mode 0 is unchanged for
   lines, and lines keep their own parting zoom (`t > 0`) and lane offset (`0.5 * G`); only the widths and casings
   come from that branch. The pale mix at the end of `main` (`lm == 1 ... 0.6 * t`) then applies only to the Traffic band.
   Any strokeWidth.test.ts check that expects a Line-view line's mode 1 band changes with it: this plan makes that call
   (her 12-15 yes), so the builder updates it and names it in the report.
   `rendererParts.ts#laneModes`: Line-view lines take the rails' order once parted (so casings draw first); its
   readers `rendererDraw.ts#strokeDraws` (lines' "under" phase) follow.
3. **One centre line rule**: at lane mode 0 a line stroke's centre line is `STRIPE_SHARE` (today's 0.18) of its drawn
   width, at least 1 px, faded in by the zoom's Line-view line width (today's 3 -> 5 px, `HSR_STRIPE_PX`), not by the
   stroke's own width, so a thin Traffic line gets it at the same zoom as Line view. `strokeUniforms` passes the fade
   as one number (a fourth `u_hsr` component); tram wires keep `u_hsr.yz`. The ribbon rule stays: a band side by side
   with another line has none (T-6176, `v_aa > 0`).
4. **High speed factor, one rule for both views:** lines drop `u_hsr.x` (`lineK`), as Traffic already does. Bare high
   speed track keeps it (track, not a line; `rampEndSizes` unchanged). See Questions: this undoes T-1097 for lines.
5. Docs: docs/ui-map.md "High-speed track and lines sharing track" (first bullet) and the parted sentence near
   "close up onto the centre line as double track grows" say what is true after. Changelog: one item, area map.

## Landing 2, new task: "A high speed line's centre line on every piece" (sim and app, about 90 min) {after: T-6900}
Fixes her-2 and her-5 (the white gap gone where a line comes as two per-track strokes).
- Goal: where a line of high speed trains is sent as a stroke per track over both tracks of a built double, a centre
  line is drawn on the middle of the two, as on a plain double.
- **sim/src/track/wasm/polylines.rs `stroke_groups`, `line_polylines_in`:** where two rows of one line lie on the two
  tracks of a built two-track piece over the same window (`SAME_S`) and are not made a pair (the piece pushed apart, or
  `PAIR_LIMIT_M` missed), and the line's trains are high speed (`line_fast`), emit one extra stroke row on their middle
  (`sample_mid` on `mid_chainages`, as the pair does), flag `LINE_STRIPE` (512). The two rows still draw themselves
  (`drawn_by` stays -1); nothing names the stripe row.
- **app/src/workers/railPolylines.ts:** `LINE_STRIPE`; `i5Breaks` skips stripe rows. **app/src/map/drawnJoins.ts**
  `drawnJoinBreaks` skips them. **app/src/map/networkLines.ts `planOf`:** stripe rows go to the stroke builder with a
  stripe-only stroke flag, never into the ribbon plan, picking or Traffic widths; dropped where the line's strokes on
  that piece sit in a ribbon (`prof` set), as landing 1's ribbon rule. **STROKE_VS:** a stripe-only stroke at lane mode 0
  is sized as a middle stroke (lfm 1) and draws only its centre line (`STRIPE_ONLY`); at modes 1-3 nothing.
- **Tests (polylines_tests.rs):** extend `t6004_pushed_apart_double_keeps_a_stroke_per_track`: with a line of high
  speed trains there is one stripe row on the pushed piece whose points lie midway between the two rows' points
  (0.01 m); none for ordinary trains; `t6004_two_way_plain_double_is_one_stroke_on_the_middle` has none (the pair).
  `check_i5` and `join_gaps` skip stripe rows. docs/track-rules.md E19 reworded, test column names the extended test.

## Landing 3, new task: "Traffic view close in draws riders the same on every piece" (about 40 min) {after: her answer}
Today, once the tracks part, Traffic draws a middle stroke's riders as one pale band under both tracks but a per-track
pair as a pale fringe round each track. Which one look waits on Questions 2; then `STROKE_VS` parted branch for
Traffic lines only.

## What the player will see
- Line view, close in: a high speed line is two blue tracks with their casings and nothing between them, on every
  piece. The pale band and the blue line down its middle are gone, and so is the thicker knot where one short piece
  differed (her-3, her-4, her-6).
- Zoomed out, both views: the white centre line shows at the same zooms in Line and Traffic, on lines with few riders
  too, and (after landing 2) also beside stations, where it was a faint blue seam (her-2, her-5).
- Zoom 9-13: high speed lines are as wide as other lines in Line view, as they already are in Traffic.
- Traffic width still follows riders, so a busy high speed line is thicker there than in Line view, a quiet one thinner.
- Near island platforms the band still widens a little and parts where the real tracks part.
- Two high speed lines side by side keep today's width (T-6176's 102-106% of one line).

## Questions (for Anita, through the orchestrator)
1. Zoomed out (zoom 9-13) high speed lines are drawn 1.4x-1.25x wider, in Line view only (her 10-23 ask, T-1097). Goal
   L1 says a line's width depends only on how many lines run beside it. Landing 1 drops it for lines (my pick); the
   other way is adding it to Traffic too. One number either way.
2. Traffic view close in: keep the pale riders band under both tracks for every piece (riders still show close in), or
   drop it so close in Traffic looks like Line view? I'd keep the band, since riders are the point of that view.

## Not asked for
- None of the steps adds a control. Step 2 gives ordinary lines (rail, tram) the same parted look, since it is one
  branch for every Line-view line; her 12-14 decision already removed the light fill for every line (DECISIONS.md),
  so this is that decision built, not an extra. It also covers T-6592's zoomed-in step at island platforms; tell her after.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `u_hsr` | rendererDraw.ts:202; rendererShaders.ts:373, :423, :593, :603 (tram wires); strokeWidth.test.ts:50, :68; bandConstants.test.ts:193 | rendererDraw.ts `strokeUniforms` |
| `HSR_WIDTH`, `HSR_STRIPE_PX` | rendererParts.ts:32-33; rendererDraw.ts:202, :353; strokeWidth.test.ts:104, :118; bandConstants.test.ts:14, :122 | rendererParts.ts |
| `laneModes` | rendererParts.ts:110; rendererDraw.ts:266, :438; strokeWidth.test.ts:137, :139, :152 | rendererParts.ts |
| `STRIPE_ONLY`, `v_stripe` | rendererShaders.ts:149, :309, :596-598, :630, :681-685 | STROKE_VS / STROKE_FS |
| `LINE_PAIR` (landing 2 adds `LINE_STRIPE` beside it) | sim polylines.rs:30, :651; polylines_tests.rs:205, :332, :351; railPolylines.ts:15; drawnJoins.ts:2, :45; networkLines.ts:8, :550, :1083 | polylines.rs |
| `stroke_groups` | polylines.rs:382 (owner), :630 | polylines.rs |

## Deletes
- Landing 1: lines' own parted branch for Line view (its mode 1 pale band and line-coloured centre line); the stroke
  width input of the centre line's fade; `u_hsr.x` in `lineK`.
- Landing 2: nothing.

## Edit time and derived state
- Landing 1: shader and uniforms only. Landing 2: one more row per pushed double piece per high speed line, built in
  the same linear pass as pair rows. No whole-world scan, no per-edit work.
- Derived state: none. Stripe rows are worked out on each read like pair rows.

## Tests, done command, sheet
- Landing 1: `npm run test:ts --prefix trainworld/app src/map/strokeWidth.test.ts` (step 1's test, plus: Line view parted,
  no line stroke draws its colour between the tracks in either form; the centre line's width is the same in both views
  at one zoom); `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- Landing 2: the above, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `agent_cargo.py wasm` for the shots.
- **Sheet (budget: UI, typecheck plus screenshots):** a fresh Berlin game on the builder's own Vite, laid the player's
  way with `checks/play.mjs`: a high speed double through three stations with island platforms, about 4 km apart, a
  line of high speed trains on it, and a second one side by side for about 3 km; days run until Traffic has riders.
  Save it to artifacts/trainworld/scratch/t6900/ for landings 2 and 3. Shots at zoom 13, 15 and 17, Line and Traffic,
  on master's build and after, one place mid-way and one at a station: one sheet,
  artifacts/trainworld/review/t6900/sheet.png.

## Production files
- Landing 1: trainworld/app/src/map/rendererShaders.ts#STROKE_VS; trainworld/app/src/map/rendererDraw.ts#strokeUniforms#strokeDraws;
  trainworld/app/src/map/rendererParts.ts#laneModes#HSR_STRIPE_PX; trainworld/app/src/map/strokeWidth.test.ts#*;
  trainworld/app/src/map/bandConstants.test.ts (only if its kinds list reads the line factor); trainworld/docs/ui-map.md
- Landing 2: trainworld/sim/src/track/wasm/polylines.rs#stroke_groups#line_polylines_in#LINE_STRIPE;
  trainworld/sim/src/track/wasm/polylines_tests.rs#t6004_pushed_apart_double_keeps_a_stroke_per_track#check_i5#join_gaps;
  trainworld/app/src/workers/railPolylines.ts#LINE_STRIPE#i5Breaks; trainworld/app/src/map/drawnJoins.ts#drawnJoinBreaks;
  trainworld/app/src/map/networkLines.ts#planOf; trainworld/app/src/map/rendererShaders.ts#STROKE_VS; trainworld/docs/track-rules.md

## Goals
None made less true. Lines L1 is made more true (step 4); L2 and L4 untouched (stripe rows draw nothing a join or a
train reads); L3 unchanged.

## Estimate
- Landing 1 about 75 min: shader branch and uniform (about 60 lines), tests, the sheet's scene built once (about 20 min
  of it). Similar: T-6176b (+72/-35, shader and ribbon widths) took 49 min (Opus).
- Landing 2 about 90 min: about 120 lines sim and app plus the test; the scene is reused.
- Landing 3 about 40 min once she answers.

VERDICT: simplest
