# T-7950 and T-7951: a crossover beside a ramp breaks the whole line

Track lead, 12-26, from Anita's report. Her save: `C:\Users\anita\Downloads\trainsworld-north-america-day-875.save`, line 258 ("Line 8"), The Shore 11893, Lorne 11891, Broomhill 11825. Counted with 8800's build, on her save, by calling the same functions as the clicks.

## What she sees

- The Shore and Lorne, Auto-build off: trains go 137 km between stops 1.6 km apart. The game offers 2 crossovers that save 54 min. She accepts: "The platform would be on a ramp", nothing is built, the detour stays.
- The Shore and Broomhill: no route, "Trains can't turn back near Broomhill". She knows Broomhill has room.

## Why

1. **A cut on a curve moves a ramp near it.** Piece 9492 is double, 1,057 m, ramp from 619 to 819 m, The Shore's platform from 854 m. A branch drawn from it and constructed alone: at 554 m it builds; at 570, 580, 590, 600 and 612 m Construct is refused with `PlatformNotLevel`. **At 554 m the ramp moves too** (measured with one `add_point`: its foot goes from 619 to 652 m, its top from 819 to 852 m); it only stops short of the platform. `cut_vertices` keeps the slid ramp when `bridge::hold_ramps` (T-4112) finds nothing. The arithmetic under T-7950 gives both numbers.
2. **The offer is made without asking whether it can be built.** The placer puts The Shore's crossover at about 563 to 619 m, against the ramp's foot. `lay_plan` sketches it unchecked, so nobody notices. `price_laid`'s dry run is refused, and the refusal becomes a price of 0 (`unwrap_or(0.0)`): the offer in her save says 2 crossovers, price 0.
3. **One refused crossover takes the others with it.** For Broomhill the plan has a crossover 105 to 191 m from Broomhill, which is fine as far as the plan goes, and the same bad one at The Shore. Nothing is laid, so the fault names Broomhill, where the turn is missing.
4. The Shore doesn't need the second one. Her own crossover past the platform (9496) is used by the line that runs; with it deleted the line has no route at all. The game wants one before the platform because it is quicker.

## T-7950: cutting track never moves a ramp (Opus, 60 min; can start now)

Its check is taken in (`T-7950-check.md`). Keeps goal Track 1, R3 and R7. **No new refusal**, no rule change, no new text.

**The cause, by reading and by the numbers above.** `hold_ramps` puts a corner at each end of the ramp. On a curve a corner is the middle of a stretch of one arc (`slice`), with no other corner between the ramp's two ends. The piece's own bridge left short arcs around its ramp: 424 to 814 m (corner at 619) and 814 to 824 m (corner at 819), then the rest of the curve. A cut at 600 m leaves 600 to 814 m of the first. A corner at 619 m would now have to be the middle of 600 to 638 m, and the arc's remainder up to 814 m would need a corner inside the ramp. So `slice` answers no, for every span tried, and the ramp ends up between the middles of what is left. Every cut within about 195 m of a ramp on a curve does this. The arcs are all one circle (radius 1,045 m), only stored in pieces.

**The fix, in `hold_ramps` alone.** Where today's search holds every ramp, its answer stays. Where it finds nothing, make neighbouring corners whose arcs touch and are one circle into one corner, then run the same search again. "One circle": same direction, radii within what the stored millimetre and the map's scale give, joined turn under 90 degrees. `slice` can then cut the curve afresh around the ramp: for the cut at 600 m, corners for 600 to 638 m and 638 to 1,000 m. `settle` already refuses a result that leaves the old rails.

- First print what `hold_ramps` meets for the cut at 600 m. If it isn't the above, stop and tell me.
- **A cut just past the ramp's end** is the mirror case in the other part (`cut_vertices` holds both parts), and joining the arcs covers it: the corner at the ramp's foot takes the wide stretch, the one at its top the narrow one.
- **`build` and `slice` don't change.** `bridge`, `ramp_over` and `bridge_long` call `build` with corners as they are and never go through `hold_ramps`, so their ramps stay where they are today. `bridge_tests.rs` and `ramp_tests.rs` pass unchanged.
- **Two cuts of one crossover** are checked apart on the whole piece and applied one after the other. Both on one side of the ramp: the second cut meets the same rule on the part that is left, and only the nearer cut limits the room. One on each side: the corners need about a ramp's length (200 m) of curve beyond the ramp's two ends together, so two cuts that are close on both sides can each hold alone and not both. That stays as today, and is counted below.
- **What can't be held keeps today's result**: `cut_vertices` keeps the slid ramp, no error and no assert.

**Test.** R3 and R7 have their 5 tests each, so extend `t6145_a_point_on_a_ramped_curve_moves_no_rail`, no new `#[test]`: a second scene with piece 9492's corners copied from her save. Cuts at 554, 570, 600 and 612 m, and at 826, 840 and 880 m (past the ramp's end); then 563 and 612 m one after the other, in both orders. Every time: height within 0.05 m and rail within `RAIL_KEPT_M`, as the test asks now. On master the cuts at 554 and 600 m must fail; if not, stop. If the station is in the way of the cuts past the ramp, copy the piece without it.

**Count on two saves**, a one-off `#[ignore]` test `t7950_scan` in `wasm/t4112_tests.rs`, deleted before the report. It reads the save named by `T6179_SAVE` (`mend_tests::save_net`, `decode_at`, derive), and for each piece with a ramp on a curve calls `split_plan_at` every 10 m up to 250 m from the ramp, both sides. It prints progress, cuts tried, cuts where the ramp moved over 1 m, and the first three of those (piece, metre). Run it once before the fix and once after:

```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --lib t7950_scan --ignored --nocapture --save C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7950/fetched/player-typical.save
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --lib t7950_scan --ignored --nocapture --save C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7950/fetched/player-big.save
```

Both counts go in the report. Any left after the fix: name what they have in common and go on; they behave as today, and I decide with the orchestrator whether they need more. Stop only if a cut that held before the fix doesn't after it.

**Her save** (under two minutes; it prints ok or FAIL three times, then PASS; on 8800's build today it fails all three):

```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node artifacts/trainworld/scratch/t7950/line8.mjs <the tree>/trainworld/app/src/wasm/track
```

Done when it says PASS: Lorne's offered crossovers build and the detour is gone, and Broomhill runs with Auto-build on. If the ramp holds and one of the three still fails, report which and the reason it prints; that part is T-7951's, not a reason to widen this one.

Then `agent_cargo.py test --full` once (cuts change geometry) and `node trainworld/checks/gates.mjs`.

What a player sees: drawing a branch, a crossover or a station on a curve near a ramp leaves the ramp where it is. Changelog, `--area track --fix`: "cutting into a curve near a ramp could move the ramp". Saves: nothing changes on load; ramps that already slid stay where they are.

## Production files

- `trainworld/sim/src/track/bridge.rs#hold_ramps`
- `trainworld/sim/src/track/wasm/t4112_tests.rs#t6145_a_point_on_a_ramped_curve_moves_no_rail`
- `trainworld/changelog/next.json`

`net/paths.rs#cut_vertices` only if its comment needs a word; its behaviour stays.

## T-7951: a crossover plan is one the game can build (Opus, 75 min; after T-7727 landing 2 and T-7935 landing 3, same functions)

Rules it keeps: R36 (a preview and its edit agree), R80 (else the nearest fitting spot). No rule changes, no new text.

What a player sees: an offered crossover always builds when accepted. Where one spot doesn't work, the game uses the next one. Where a crossover is only there to save time and can't be built, the line gets the others and runs.

- The placer judges each crossover by the checks the build runs. A refused spot is out for the rest of that edit, and the search goes on with the next spot, then without that candidate. T-7935 landing 3 already carries refused candidates through one edit: use that list, don't add a second.
- `price_laid`: a refused dry run means no offer, never a price of 0.
- Cost: the check runs per laid crossover. Count the edits with `edit-work.mjs` as the brief's row says; over 5% on any click, tell me before landing.
- Files: `sim/src/track/wasm/turns.rs`, `wasm/crossovers.rs`, `wasm/detour.rs`.
- Test: a scene where the quickest spot is refused for a reason other than a ramp, with a second spot that fits, and one where no spot fits at the end that already has a crossover: the line runs, with the other end's crossover laid. Offers off and on (Auto-build).
- **Two gaps left by T-7727, both only with Auto-build off** (measured there, `T-7727.md`): a clicked platform takes a crossover where a trip on existing track would do (the fix cost 13 to 17% more search on connor 245:4961 and changed no answer), and `quickest_runs` doesn't try a slower stop order on existing track when the clicked order needs a crossover. After T-7935 has made the search cheaper, try each once with `edit-work.mjs`. Under 5% on every step: take it in. Over: leave it and write the figure in `T-7727.md`; the player sees the crossover and is asked before it is built, so nothing is lost or charged wrongly. No task of their own.
- The hover (`click_path`) and the click give the same answer in both scenes.
- Waypoints use the same placer (`PendingLineEdit::Via`), so they get this too; one of the scenes is run with a waypoint.
