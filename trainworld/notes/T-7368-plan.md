# T-7368 and T-7379 plan: redraw 1a, neighbours and bundles in Rust

**Call made mid-build, 12-21 12:31 (orchestrator, to t7368):** Opus review of your diff: artifacts/trainworld/review/t7368-opus-review.md. Check each finding against the code, fix the real ones (1 to 9) and name in your report any you do not fix and why. Finding 1 is a plan change and it is accepted: the forecast is tracks, strands and grid building as measured, plus the question count (350,000 New York, 370,000 Asia) at the price of the questions alone, so return grid_ms on its own. The stop rule stays: if that sum is over half of what the line drawing takes today on either save, write it in notes/T-7368.md and report before anything else. For finding 2 extend the reversed rows test to a curve and compare hits and strands, not only chains. Then do the steps you listed as remaining.

**Call made mid-build, 12-21 13:18 (orchestrator, answering t7368's question 1):** Option 1. Track rules say what track can be laid and how trains use it; where a line is drawn beside its neighbours is not one of them, and that list already holds the areas whose rules live elsewhere. Add only wasm/places_tests to UNKEYED, nothing wider, and give each of the four tests the comment the gate asks for: a pointer to the existing doc heading that owns how lines are drawn beside each other (find it under docs/, do not write a new rule). Name the one-line change in your report. Question: "gates.mjs fails on our 4 new tests in sim/src/track/wasm/places_tests.rs because unnamedNewTests requires every new test under sim/src/track/ to be named in docs/track-rules.md unless matched by UNKEYED in checks/track-rules.mjs. The plan says Track rules: none added or removed, and t7227 and t7360 are editing docs/track-rules.md. Options: (1) add places_tests to UNKEYED in checks/track-rules.mjs so line-drawing tests are exempt from track-rules.md (and add doc pointer comments if needed), or (2) leave gates.mjs failing for the orchestrator to override at landing. I would pick (1) so gates.mjs"

**Call made mid-build, 12-21 13:28 (orchestrator, to t7368):** The close check found one gap: artifacts/trainworld/review/close-check-T-7368-2026-12-21.md. Two different chains of one line with the same endpoints and the same length (the two sides of a symmetric loop) keep the order their rows came in, so reversing the rows changes their numbers. Finish the canonical order with a last comparison of the chains' own points in their canonical direction, so only truly identical chains can tie, and add that shape to the reversed rows test. Nothing else. Then agent_cargo.py check, the places tests, the full suite once, gates, and report Fate: done.

**Call made mid-build, 12-21 14:07 (orchestrator, to t7368):** The close check found input order in one more place (artifacts/trainworld/review/close-check-T-7368-2026-12-21.md: which branch joins an incoming stroke at a symmetric loop). This is the third place, so stop breaking ties one at a time and make the input itself canonical, once. At the top of from_polylines: turn each row's points to a canonical direction (the smaller of the two point lists, compared point by point), then sort the rows by line, kind flags and that whole point list, and keep each stroke's original row number and whether it was turned as fields for whoever needs them. After that every index follows from the tracks alone, only rows that are the same line, kind and points can tie, and those are interchangeable. Then delete the later tie-breaking this makes pointless (the stroke key, the chain point comparison, any canonical chain direction that now follows) so the change leaves less code than before. Test it as one property: reverse the row list and turn every second row, on the symmetric loop with a straight incoming stroke and on the curve, and compare joints, chains, ties, strands and hits. Check that the forecast's sort cost is small with one run of time.mjs. Then check, full suite, gates, Fate: done.

**Call made mid-build, 12-21 15:26 (orchestrator, to t7379):** Before the review, run the plan timing stop, since it can change the code: the release WASM build and time.mjs on New York and Asia, 3 rounds in the core hold, and the bundle count against the mock-up. Then places_wider_steps_within_one_px_on_curve_split_merge and places_nyc_px_steps_and_single_owner. If New York or Asia is over 50 percent of today, try the three things the plan lists, one at a time in its order, and say what each gave; if it is still over, stop and report with the split by stage (tracks, strands, grid, search, bundles). Keep the scrambled and turned row test covering bundles, places and strays, not only chains. Leave the full suite for after the review. Report Code written with the figures.

**Call made mid-build, 12-21 16:06 (orchestrator, to t7379):** The watch saw places_nyc_px_steps_and_single_owner fail three runs in a row. Before the next run, write in notes/T-7379.md a few lines: which assertion fails on New York, the values, and the rule you think the code breaks (a step wider than 1 px, or a place with two owners), with the place in New York where it happens. Also note the time.mjs figures for New York and Asia against today. Then one more run is fine if it tests that one reading. If it still fails, stop and report with those lines and the stage split, instead of trying further variants. Do not loosen the test.

**Call made mid-build, 12-21 16:11 (orchestrator, to t7379):** Two things, in this order, then report. (1) Re-time once after the ChainArenas and ClusterScratch change: release WASM build and time.mjs on New York and Asia, 3 rounds in the core hold, with the stage split. Those were the two tries plan line 89 allows (no question asked twice, no arrays grown in loops). If Asia is still at or over 50 percent, stop there as the plan says: change no constant, drop no zoom, loosen no test, write the ratios and ms per stage in notes/T-7379.md. Name in the report the one change you think would cut strands most (for example a bounding box skip) with its expected saving, but do not build it: that decision goes to Anita. (2) For the z14 mem_diff failure (1,259 against the yardstick 591), do not change the test or the code to pass it. For the three worst places (chain 44 at s 13970 m, chain 60 at 21990 m, chain 25 at 21100 m), write which line each place goes to in your code and in the yardstick, and which is right by the plan rules, so it is clear whether it is a fault in find_bundles or in the yardstick. Report Code written with Fate left if either is still open.

**Call made mid-build, 12-21 16:33 (orchestrator, to t7379):** Decision by the orchestrator: build the strands pre-filter you named, since it gives exactly the same result. Prove that: the strands, chains, bundles and places for New York and Asia are identical before and after (compare them in full, not only counts). Then re-time once, New York and Asia, same way. If Asia is still at or over 50 percent, stop and report. Do not change the z14 mem_diff test or its limit: the three junction cases you explained go to the code review to judge. Then the full suite and gates, and report Code written with both timings and the identity check.

**Call made mid-build, 12-21 17:04 (orchestrator, to t7379):** Review findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t7379-T-7379-code-written-20261221165959689494-opus.md. Check each against the code, fix the real ones and name the others.

**Call made mid-build, 12-21 17:30 (orchestrator, to t7379):** places_nyc_px_steps_and_single_owner failed three runs in a row. Don't run it again yet: write 5-10 lines in notes/T-7379.md saying which assertion fails, with which values, what you assumed that the values disprove, and what in the code writes the wrong value. Then one fix and one run. If the test and the review's fix 2 (ownership link limit not growing with the zoom step) want different things, send me a question with both numbers instead of changing the test.

**Call made mid-build, 12-21 18:02 (orchestrator, to t7379):** Plan change approved by the orchestrator. Read C:/Users/anita/projects/maps/artifacts/trainworld/review/t7379-T-7379-final-20261221175843690016-opus.md and build its findings 1 to 4 as written there. The rule: a change of membership is located to 10 m at every zoom, and the steps between changes stay coarse. So fine_step_m goes back to 10, 20 and 40 m; where two neighbouring fine places differ in members (or a member moved sideways past the tolerance) ask halfway until they are 10 m apart; ownership slots and grid thinning are 10 m at every zoom; the curve itself stays coarse. Keep the 1 px limit and the yardstick in places_nyc_px_steps_and_single_owner as they are. Finding 2: keep neighbour reads at least 120 px past an end, as a named constant in px. Finding 4: check every 10 m and drop the excuse. Take the smaller note (SameLineGrid clearing) only if it is a few lines. Write the premise of this run in notes/T-7379.md first. Then: the small-network test, one run of the New York test, one timing run on both saves (3 rounds), the full suite, gates. Stop and ask if New York or Asia is over 50% or the test fails twice.

**Call made mid-build, 12-21 18:01 and 19:20 (orchestrator, to t7379):** plan change approved from artifacts/trainworld/review/t7379-T-7379-final-20261221175843690016-opus.md, findings 1 to 4: a change of membership is located to 10 m at every zoom (`JOIN_STEP_M`), and the steps between changes are 10, 20 and 40 m. It follows that a bundle's least length counts one end sample of `JOIN_STEP_M` instead of the zoom's step, since both its ends are now located that closely: the same bundles as in the 10 m layout.

Planned 12-21 against master b7ad42684, rewritten the same day after Neon's check (notes/T-7368-check.md); from reading only, nothing here was run. Design: notes/T-7302-build-plan.md ("Speed", "The model", landing 1a). Anita 12-21: "we should just start on the rust rebuilt for line drawing, and taht whole chain. lets try it."
Rust paths are under `trainworld/sim/src/track/`. The mock-up to port is `artifacts/trainworld/scratch/t7302-landing0/` (called L0 below): `fast/f.mjs`, `fast/rule.mjs`, `rust/near.rs`.

**Two landings, one after the other**, since both together are over one worker run. Builder of both: Gemini Neon.
| | Holds | Minutes (guess) |
|---|---|---|
| **A** (T-7368) | tracks from the sim's rows, the search, which of a line's two tracks count apart, the timing script, a forecast for the whole | 80 |
| **B** (T-7379, after A, before T-7370) | places by need, bundles, strays, the timing stop | 95 |

T-7368's goal becomes: Rust finds which lines run beside each other, and a count says whether the whole can fit in half of today's time. T-7379 keeps its goal.

## Model
**Invariant: for one zoom, every place on a line's track is in one bundle or none, and that follows only from the tracks, their widths and the zoom.** Nothing simpler works: today's drawing decides it pair by pair along pieces, and repairs it afterwards.
**Each question about what lies beside a place is asked once:**
- **Once per save, in metres:** chains (`chainsOf`), which track leads (`wander`), and which of a line's two tracks count apart (`strands`, which looks only 45 m either way). All their limits are ground distances, so the answer is the same at every zoom. The mock-up worked them out again at each zoom.
- **Once per zoom, only along the tracks that lead a bundle:** who is in it. No pass over all tracks first.

**Input: rows and numbers, no network.** One function takes `line_polylines` as the sim packs it (strides: `wasm/polylines.rs`), the zooms, and per zoom the line's px width and the gap. So it can be tested on rows alone.
- Used: rows with `drawn_by` -1, and stroke rows. A crossover folded into a pair (a routed row with `drawn_by` set) is not a track, as the mock-up's `skip`. No edit to polylines.rs. Rows are in travel order; nothing may depend on that.
- **Work in the sim's plane.** One plane unit is the same px everywhere at a zoom (512 x 2^zoom px round the world). Limits in metres go through the network's `k_at` rule (a function of y alone). "Zoom" is the map's own zoom.
- Zooms 15, 14, 13. The bundles at 15 serve every closer key.
- Widths, passed in by the caller: rail 1.24, tram 0.93 of a line (`app/src/map/strokeWidth.ts` `LINE_K`, `TRAM_WIDTH`), at most 0.8 in a bundle (`bandConstants.ts` `BAND_SHARE`). So in Line view a tram takes the same room in a bundle as a train line; its own width matters in Traffic (landing 4) and alone (1b). Planned track is a row like any other.
- Constants kept from `f.mjs` `P`: `reach` 200, `cos` 0.85, `spine` 45, `spineM` 45, `fill` 90, `short` 70, `ONE_M` 40.
- **The rule for when bundles open** (notes/line-bundles-2026-12-21.md) changes nothing here: its test and numbers are 1b's.

## Landing A
1. **Tracks** (`places/near.rs`): rows into strokes, strokes into chains. Port `rule.mjs` `joints` (ends within 3 m, going on in line) and `f.mjs` `chainsOf` with its loose ends (`tie`). A single that meets a double eases to the double's middle first (`rule.mjs` `build`, the `DD` part).
2. **The search** (`places/near.rs`), in place of `L0/rust/near.rs`, which looks in 14 x 9 = 126 squares for every wide question:
   - The grid holds pieces of track in every square they cross, not only the one their middle is in. A piece is the track's own points, passing over points nearer than the zoom's fine step.
   - A question walks square by square along the line straight across the place, both ways out to `reach`: about 8 to 14 squares. The answer is the same as before, nearest crossing per stroke.
   - **It always goes the whole way out.** Neon's "near first, stop early" is turned down: 1b's order reads tracks leaving a bundle out to 200 px (`R.far` in `f.mjs` `orders`), and a wide group beyond a gap can still reach back into the bundle, so stopping early would change answers and make 1b ask again.
3. **`strands` and `wander`** (`places/bundle.rs`), once per save.
4. **Export for timing** (`wasm/bundles.rs`): takes the packed rows, returns counts (km, chains, questions, squares looked in, hits). Landing 3 replaces it. Keep the function that answers one question a call of its own, not folded into the loop: a new WASM starts in a slow form and swaps per call, and L0's first reading was 2.97 s against 1.75 s for that reason.
5. **The timing script and the forecast** (below).

## Landing B
1. **Places by need** (`places/bundle.rs`), along each leading track, spaced by px so every zoom does the same work for the same picture:
   | | 15 | 14 | 13 |
   |---|---|---|---|
   | Fine step | 10 m | 20 m | 40 m (5.5 px at each) |
   | Far step | 100 m | 200 m | 400 m (55 px at each) |
   - Ask at the far places. Where two in a row differ in who is in the bundle, or a member moved sideways by over 1.5, 3 or 6 m, or a chain ends or joins there, ask at the fine step between them and for 200 m either side. A far place's answer is used again, not asked again.
   - What fits between two far places is under 55 px, less than the bundle rules skip over anyway (`short` 70, `fill` 90).
   - Between far places the middle is read from the track's own points plus the distance from it, never as a straight line. Smoothing weighs by length along the track, since steps are uneven.
2. `cluster`, `slotW`, `curveOf`, `smooth`, `bundles`, `addRun`, `strays`. Take the mock-up's `PURE` way: what lies beside a bundle is read whichever other bundle holds it.
3. Left out: `bridges` (1b's joint rule replaces it), order, places, widths, edits (all 1b). Write whole-save loops as functions over a list of chains, so 1b can hand them only what an edit touched. `strays` looks only along the bundle just made.
4. The export also returns bundles, km of bundle and lines per bundle. Then the timing stop.

## What it should take (from L0's figures; the parts marked guess are guesses)
| | New York | Asia day 568 |
|---|---|---|
| Half of today's drawing, packing off | 2.35 s | 3.85 s |
| Wide questions at 15, 14, 13 | about 350,000 (mock-up: about 720,000) | about 370,000 |
| Those, at the old 3 us each | 1.05 s | 1.1 s |
| Those, walking the grid (guess: twice as fast) | 0.5 s | 0.55 s |
| `strands`, once instead of three times | 0.2 s | 0.25 s |
| Everything else: 4 s in JavaScript at every place, half the places, 4 times faster (guess) | 0.5 s | 0.8 s |
| **Together** | **1.2 to 1.8 s** | **1.6 to 2.2 s** |

## Timing
Seconds alone are not judged (Anita 12-21). This is Rust's ms over today's ms, in one process, on the same held cores.
- `<tree>` below is the tree's own name: `t7368` for A, `t7379` for B. The allowlist refuses another tree's label or scratch folder; B copies A's script into its own.
- **Build at full strength first.** `agent_cargo.py wasm` compiles at level 1 and must never be timed; run after this, it undoes it.
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Timeout 3600 -Run "node trainworld/tools/perf_bench.mjs build . --label <tree>"`
- **Script** `artifacts/trainworld/scratch/<tree>/time.mjs`, from `L0/game.mjs`, which runs today's `lines.bands` and `lines.slots` in Node:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Timeout 3600 -Run "node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/<tree>/time.mjs nyc"` (then `asia`).
  - Loads the app and WASM from this tree. Sets `location.port` to something other than 8800 before loading: that is packing off, what players have (`app/src/game/localExtras.ts`). Stops if `app/src/wasm/full.json` is missing.
  - **Every round is a new process**, started one after another by the script. `forget(true)`, which `game.mjs` calls, doesn't clear `netCache` (`clockMain.ts:833`), where today's drawing keeps its work, so a second round in one process may be too fast. It also gives both sides the cold start a load has.
  - **`line_polylines` is read before the clock starts.** Today's 4.7 s leaves it out too (it is `sLineRails`, 0.76 s in New York and 2.2 s in Asia), and landing 3 reads it once for both. Copying the rows into Rust is counted.
  - Rust is called twice; the first call counts, the second is printed.
- **Rounds:** 3, the order of the two swapped each time. About 1 minute for New York, 2 for Asia. All three ratios on one side of a half: that is the answer. Split: 4 more, and the middle of the 7 decides.
- Write the counts for both saves too. They don't vary, and later landings compare with them.

**A's forecast, in place of a stop.** A alone can't pass or fail against the whole. A's script asks the wide question at the fine step on every track at 15, 14 and 13, takes the ms per question, and works out: `strands` as measured, plus 350,000 (New York) or 370,000 (Asia) questions at that price. If that alone is over half of today's time on either save, B can't fit: write it in notes/T-7368.md and report before B starts. Else A lands.
**B's stop:** Rust over half of today's time, on either save. First, once each, only where the bundles come out identical: a question asked twice (print questions against places); arrays grown inside loops. Still over: stop. Change no constant, drop no zoom, loosen no test. Write the ratios, counts and ms per step in notes/T-7379.md and report. The orchestrator decides with Anita whether T-7370's stop (the whole layout) is still worth reaching; T-7347 is the fallback.

## Tests
In `wasm/places_tests.rs`. Lay track the game's way (`wasm/tests/util.rs`, `wasm/polylines_tests.rs` helpers) or copy a shape from a real save. What each must show:
- A: a line's chains are the same whichever way its rows run. The search gives the same answers as comparing with every piece of track, on one small network with a piece longer than a square and one on a square's edge. `strands`: two pairs side by side count apart, a line round the outside of others counts once.
- B: tracks too close to fit are one bundle, and the same tracks at a closer zoom are not. A hook or gap inside a bundle stays in it. A line crossing at a right angle never joins. A tram beside a train line, and planned beside built, bundle like two built lines. Prymasa (Warsaw): the two pairs give two groups. The order of lines in the input changes nothing.
- **B, wider steps move nothing by over a pixel:** on a small network with a curve, a split and a merge, lay out 14 and 13 at their own steps and at 10 m everywhere. At each fine place inside a bundle in both, the members are the same and the middle is under 1 px away. A line's place is the middle plus its slot, so the line moves by the same. At a bundle's ends, the end may slide along the track by up to one fine step.
- **B, the same on New York** (`#[ignore]`, `trainworld/T-007-real-nyc.save` through `mend_tests.rs#load_real`): the yardstick is 10 m against 10 m started half a step along, which shows how far the method differs from itself. At 14 and 13 the px steps may have no more places over 1 px, or with other members, than that. If they have, halve that zoom's fine step and time again. Print the worst ten places. 1b repeats this on the drawn places.
- B, same save: every place is in at most one bundle.
- **Against the mock-up, once, in the scratch folder:** New York is 4,494 km of line, within 1%. With px steps the mock-up had 187, 113 and 113 bundles at 15, 14 and 13 (`L0/out/sp-nyc.log`), without `PURE`. Print ours and explain a gap.

**Existing tests that change: none.** If one fails, the new code is wrong.

Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `... agent_cargo.py test places`, and for the real save `... agent_cargo.py test <name> --save trainworld/T-007-real-nyc.save --ignored --nocapture`. Last: `node trainworld/checks/gates.mjs --change feature`.

## Fixtures
- New York and Asia, timed: `T-007-real-nyc-converted.save` and `asianita-day568-converted.save` in `C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/`.
- Warsaw (Prymasa): `C:/Users/anita/Downloads/trainsworld-trainsworld-warsaw-day-356-day-382.save`.

## Readers, deletes, state
- **Readers:** none in the game; `wasm/bundles.rs` is called only by the timing script. Next: 1b, then landing 3 (table in the build plan).
- **Deletes:** none here; landing 6 deletes the old drawing. **Edit time:** nothing runs on an edit or a load. **Derived state:** none kept between calls.
- **Track rules:** none added or removed. **Goals:** none made less true. Lines 3 is being reworded by Anita and is not a stop.
- **Beside T-7369:** both can run at once. Shared: one `mod` line each in `wasm.rs`, and docs/code-map.md; whoever lands second rebases. T-7369 owns `wasm/places.rs`; `places/mod.rs` is this task's.

## Production files
- A landed 12-21 (002002242), so its files are not listed here.
- B: `trainworld/sim/src/track/places/near.rs`, `trainworld/sim/src/track/places/bundle.rs#*`, `trainworld/sim/src/track/wasm/bundles.rs`, `trainworld/sim/src/track/wasm/places_tests.rs`

**What the player will see:** nothing. No text, no changelog item. **Not asked for:** nothing.

VERDICT: simplest
