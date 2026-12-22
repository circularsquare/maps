# T-7370 plan: the order in each bundle, and when each bundle opens

**Call A, made mid-build 12-21 (orchestrator, to t7370):** an order that only the tie rule made carries no weight at the next zoom out. What it costs on New York: at most 15 of 378 pair-stretches with opposite orders between zooms come from ties (notes/T-7370.md). Not checked in this landing: her Warsaw save (the lone green line stays out of bundles at 15); T-7398 checks it with its pictures.

Planned 12-21 from master 2ac8a05c4 and t7379's uncommitted files; nothing was run. Design: notes/T-7302-build-plan.md, landing 1b. Opening rule: notes/line-bundles-2026-12-21.md. Rust paths in the text are under `trainworld/sim/src/track/`. The mock-up is `artifacts/trainworld/scratch/`: `t7302-landing0/fast/f.mjs` and `g.mjs`, plus `line-mockup-h/g.mjs` for the opening test.

**For the orchestrator first**
- **It doesn't fit one run.** Landing 1b was guessed at 160 min plus 15 for the opening test, and 1a ran well over its guess. Three tasks:

| Task | Holds | Minutes (guess) |
|---|---|---|
| **T-7370, this plan** | the order in each bundle, both looks (bundled, on own track), the zoom each bundle opens at, first timing stop | 110 |
| **New X**, after T-7370 | easing, joints, widths, the seven keys, added points, the table, pictures, the full timing stop | 120 |
| **New Y**, after X | an edit makes again only the bundles it reached | 110 |

- T-7373 then waits for Y. T-7370's Goal becomes "Every bundle has one steady order and one zoom where it opens, and the layout so far takes no longer than today's drawing". Its old Goal is shared by X (time) and Y (edits).
- **Goals:** none made less true, since nothing here is drawn. Lines 4 ("Trains are always drawn on the track they run on") gets less true when the switch goes on. The build plan already puts that to Anita, and T-7302 holds it.
- **Different from what she asked:** nothing.
- **Builder:** Opus, as your brief says. TASKS.md and the build plan say Neon. If Opus builds it, tell her: an earlier note records "Neon builds all track rework".

## Simplest model
**Invariant: two lines that share a stretch of bundle have one stored answer to which lies left, and it changes only at a stored place. Slots, both looks and the opening zoom are all read from it.**
- **Why nothing simpler works:** ordering by track at each place is what 8800 does now, and it weaves Woodside (T-7174). One fixed order per bundle forces crossings where lines join and leave a long trunk.
- **Simpler than the mock-up:** `solve` in `f.mjs` is a smallest-cut solver because it ties one pair's sides together across bundles. The build plan chose "own lines only", which removes those ties. Each shared stretch is then a plain chain of places with two choices each. One pass along it and back gives the least cost, with no solver.
- **Not ported:** `elsewhere`, `parting`, `runs`, `bridges`, and the lean to the order before an edit. All are off under "own lines only", or replaced in X.
- **Track rules:** 0 rows added, 0 removed. R39 is reworded in landing 6.

## What this relies on from T-7379 (tree t7379, not landed)
- `Tracks`, `strands`, `chain_order`, `Grid`, `find_bundles`, `Run`, `OwnerMap` (position stored in metres), `smooth_weighted`.
- **Start only after it lands, and re-read these names then.** It was still changing its fine steps when I read it.
- **Its 23% and 33% are out of date.** They were timed with fine steps of 20 m at zoom 14 and 40 m at 13. The tree now uses 10 m at every zoom, so it asks more questions. Use the fresh figure from this task's own run.

**Two things in it fall short for the order; fix them here, in `add_run`:**
1. **Reads past a bundle's ends stop too soon.** It keeps 200 m (`REFINE_MARGIN_M`). The order reads up to 120 px past an end to see which way a line leaves. In New York that is about 220 m at zoom 15, 430 m at 14 and 870 m at 13. Keep reads out to 120 px, as a named constant in px.
2. **The member hits at each place are worked out, then dropped.** Both looks need them. Keep them on `Run` instead of filtering `far` again.

## Changes
1. **`places/bundle.rs`**: `Run` gains the member hits. `add_run` stores them and uses the px margin.
2. **`places/order.rs` (new)**, from `orders` and `solve`:
   - **Leaving tracks:** for each bundle, where each track joins or leaves, and where it lies further on.
   - **Votes:** for each pair and shared stretch, the votes for a side. Weights and distances as in `f.mjs` `P`.
   - **Sides:** the least-cost pass described above. Ties go to the north-west end, then line number.
   - **Changes of side:** moved to where the tracks cross on the ground. Changes within 135 px happen together.
   - **Result:** stored on the layout as cuts along the bundle and the order between them.
   - **Zoom 15 is ordered first.** 14 leans on 15's order, and 13 on 14's.
   - **Distances:** places are unevenly spaced, so every "n steps" in the mock-up becomes metres or px along the track. Every sum over places is weighted by length.
3. **`places/slots.rs` (new)**, from `places`, `inLook`, `spread`, `bareZoom` and `pieces`:
   - **Bundled look at any zoom:** the smoothed middle (`smooth_weighted`) plus each line's slot.
   - **Own-track look at any zoom:** each line on its track, pushed only as far as its neighbours need.
   - **Opening zoom, on the zoom 15 layout only:** the first zoom at which a track's middle is outside the bundle's drawn edge. A piece opens once a tenth of its **length** has reached that, held to 15.5-17.
   - **Pieces:** cut where the two looks agree within one slot. Pieces that run on into each other open together.
   - Slot width comes from the caller, as `find_bundles` takes it now. From zoom 15 in it is constant, because `LINE_PX` ends at 15.
4. **`places/mod.rs`**: the two modules and their constants.
5. **`wasm/bundles.rs` `bundle_probe`**: also runs steps 2 and 3. Returns ms for order, looks and opening, plus counts of pairs, side changes and pieces.
6. **`docs/code-map.md`**: the two new files.

Write each step as a function over a list of bundles, not the whole layout, so Y can pass only the ones an edit touched.

## Readers, from a search (t7379's files; its line numbers will move)
| Thing | Readers | Owner |
|---|---|---|
| `bundle_probe` | wasm/bundles.rs:35; wasm/places_tests.rs:9, 199-204; docs/code-map.md:97; scratch t7379/time.mjs:51, 103 | `wasm/bundles.rs` |
| `find_bundles` | wasm/bundles.rs:6, 76; wasm/places_tests.rs:4, 344 | `places/bundle.rs` |
| `Run.far`, `far_s_m`, `far_j0` | places/bundle.rs:559-565, 1520-1540, 1651-1653 (written, never read yet) | `add_run`; first reader `order.rs` |
| `REFINE_MARGIN_M` | places/mod.rs:40; places/bundle.rs:11, 1162-1224 (stays), 1521-1522 (replaced) | `places/mod.rs` |
| `smooth_weighted` | places/bundle.rs:373, 495-496 | `places/bundle.rs` |

Nothing in `app/src` reads any of these. The app's table (`line_places_of`: wasm/places.rs:26, clockMain.ts:477) stays constant until T-7373.

## Deletes
- Here: the 200 m margin in `add_run`. Nothing else is replaced yet.
- `bundle_probe` goes in X, replaced by the real export.
- The old drawing and the `?places=1` switch go in landing 6 (T-7302). No fallback is kept.

## What the player will see
Nothing. No text and no changelog item.

## Not asked for
Nothing.

## Edit time and derived state
- **Edit time:** nothing runs on an edit or a load. Order work grows with the pairs inside each bundle, never with all pairs in the save.
- **Derived state:** none kept between calls.

## Tests
In `wasm/places_tests.rs`, already exempt from the track rule table. Head each with the docs heading its neighbours cite: docs/ui-map.md "High-speed track and lines sharing track". What each must show:
- **Sides:** a line leaving to the left is on the left. Two lines leaving on opposite sides at each end change sides once, where their tracks cross.
- **Least cost:** on short made-up vote lists, the pass costs the same as trying every combination.
- **Slots:** neighbours in a bundle are one slot apart in the bundled look, at zooms 13 to 17 by 0.2, away from the cuts.
- **Own-track look:** lines with room don't move. Lines on one track sit side by side, in the bundle's order.
- **Row order:** scrambled and turned rows give the same orders, cuts and opening zooms. Extend the existing scramble helper's comparison.
- **Reads past the ends:** at zoom 13, two lines that part 600 m beyond their bundle are ordered by that parting.
- **Woodside** (real New York save, `#[ignore]`): one bundle that is still closed at 16 and open at 17, with no two lines crossing within 1 km at 14, 15 and 16.
- **Warsaw** (real save, `#[ignore]`): the lone green line at Zachodnia is in no bundle at 15. Print the opening zooms beside the design note's 15.5-16.3.

**One existing expectation changes:** `places_chains_hits_and_strands_independent_of_row_direction_on_curve` checks the length of `bundle_probe`'s answer (18 + 3 x 4). It grows by the figures added. No other expected result may change.

**Against the mock-up, once, in scratch:** pairs that go on together from one bundle to the next, and how many cross. The mock-up had 262 of 1,092 in New York with own lines only. Explain a gap; it is not a pass mark.

**Fixtures**
- New York: `trainworld/T-007-real-nyc.save` through `mend_tests.rs` `load_real`. Woodside is at -73.9012, 40.745.
- Warsaw: `C:/Users/anita/Downloads/trainsworld-trainsworld-warsaw-day-356-day-382.save`.
- Small shapes: `pack_rows` and `lay_curved_corridor`, already in the test file.
- If a shape doesn't reproduce in 2 runs, stop and report the shape needed.

## Timing stop
- Copy t7379's `time.mjs` to `artifacts/trainworld/scratch/t7370/` and add the new steps. Today's drawing and Rust run in the same process, 3 rounds, New York and Asia.
- **Stop if Rust so far takes longer than today's drawing (packing off) on either save.** X still has to add easing and widths, so a total already over cannot come back under.
- First try once each, only where the answer stays identical: arrays grown inside loops, and a look worked out twice.
- Still over: change no constant, drop no zoom, loosen no test. Write ms per step in notes/T-7370.md and report. T-7347 is the fallback, and that choice goes to Anita.
- Under: write the share left for X.

## Commands
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `... agent_cargo.py test places`, then `... agent_cargo.py test` once.
- Real saves: `... agent_cargo.py test <name> --save <save> --ignored --nocapture`
- Release build, before timing: `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Timeout 3600 -Run "node trainworld/tools/perf_bench.mjs build . --label t7370"`
- Timing: the same hold, with `-Run "node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7370/time.mjs nyc"`, then `asia`.
- Done: `node trainworld/checks/gates.mjs --change feature`
- **Budget:** "Trip figures, sim", without `--full`, plus the timing above. No game run, so no game check needs a result from master. I did not run worker_allowlist.py; please check these before launch.

## Production files
- `trainworld/sim/src/track/places/order.rs#*` (new)
- `trainworld/sim/src/track/places/slots.rs#*` (new)
- `trainworld/sim/src/track/places/bundle.rs#Run#add_run`
- `trainworld/sim/src/track/places/mod.rs#*`
- `trainworld/sim/src/track/wasm/bundles.rs#bundle_probe`
- `trainworld/sim/src/track/wasm/places_tests.rs#*`
- `trainworld/docs/code-map.md`

## What X and Y must settle (found while reading; each needs its own plan)
**X, the table**
- **Points have to be added.** Straight track has a point only every 100 m, and the shader draws a straight line between places. Rust should return the rows it was given with points added where a place bends, plus one place per point. Every app reader then keeps today's contract.
- **Widths need their own question.** The build plan says the first search already has the answer. It only asks along leading tracks and keeps nothing for a line outside a bundle. Two lines 0.8 to 1.24 line widths apart are not bundled, yet overlap at full width.
- **One joint, one place.** All ends at a joint take the place and opening zoom of the first track in `chain_order`, and the rest ease to it. This replaces `bridges` and fixes the loose blue end at Woodside.
- **The ease from a single to a double's middle must fade as the double parts close in**, or the single ends in the gap between the two tracks. `near.rs` has to keep that ease apart from the track's own points.
- **The line size setting (0.5 to 2) changes which lines overlap.** Widths must come from the caller, and T-7373 must lay out again when it changes.

**Y, edits**
- **The whole layout should be an edit with every line new**, through one function.
- **Track numbers shift when a line is added,** because they come from sorted rows. Fixed bundles need track ids that survive an edit.
- **No search grid needs keeping.** Build one over the tracks near the bundles being made. That is less state than the build plan has.

## Estimate
- **T-7368:** 3 h 5 min from launch to landing with its reviews, +1,317 lines, against a guess of 80 min. **T-7379:** over 2 h 40 min and not landed, against 95.
- **This task:** about 450 lines of Rust and 250 of tests, porting code that already runs: **110 min** of building (guess), before review.

VERDICT: simplest
