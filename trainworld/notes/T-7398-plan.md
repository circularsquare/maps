# T-7398 plan: redraw 1c, every line's place stored once

**Call made mid-build, 12-22 01:59 (orchestrator, to t7398-time):** The code changed after your timing: the builder took waste out of the table (notes/T-7398.md in the tree has the step table and the output hashes). Repeat the whole measurement the same way: rebuild first (the tree's WASM still holds the builder's timers), then time.mjs nyc and asia, one repeat of a save only if its rounds differ by more than 20%. Then run C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7398/steps.mjs nyc and asia only if it works on a build without timers, and compare the printed hashes with the notes; if it can't, say so. Rewrite timing.md with the new figures on top and the old ones below as 'before'. Say plainly whether either median is over 100%.

**Plan check 12-21 (notes/T-7398-check.md): PASS.** Starts once T-7370 is on master. Widths are T-7421.

Written against tree t7370 as built. T-7370 was still uncommitted at 22:03, so launch after it lands and re-read its names first.

## Know first
- **Split.** T-7368 took 3 h 05 from launch to landing (+1,317 lines) and T-7379 took 4 h 16 (+1,879).
  - **T-7398, first:** the order rule, seven keys, easing, joints, added points, the table and its export, Woodside and Warsaw pictures, timing.
  - **New task, before T-7399:** widths, the other pictures, the full timing stop. Text at the end. Places go first because widths read them.
- **`notes/T-7372-plan.md` doesn't exist**, though TASKS.md names it. Stage 2's reads below come from `notes/T-7302-build-plan.md` and the code on master.
- **Goals:** none less true, since nobody is shown this drawing yet. The plan serves Lines 3.
- **Different from what she asked:** nothing.

## Simplest model
**Invariant: each point of a drawn line has one stored row (seven moves, seven shares, one swap zoom), and line ends that meet store the same drawn place. Nothing else moves a line.**
- **Joints need no repair.**
  - Chains are eased in `chain_order`. The first chain to reach a joint sets its place and swap zoom, and later chains ease with that end fixed.
  - This replaces the mock-up's `bridges`, which drew a link across each gap afterwards.
- **Easing keeps neighbours apart.** All lines at one place in a bundle share one easing window, so they stay a slot apart while they shift.
- **The swap zoom is eased along the line too.** On the mock-up's New York area at zoom 16, one zoom per piece gave 82 steps over 4 px (worst 40 px). Eased over 100 m it gave 9 (worst 5.9 px).
- **Why nothing simpler works:**
  - Places worked out per frame would put the layout back in the drawing.
  - One row per bundle would need every reader to know about bundles.
- **Track rules:** 0 rows added, 0 removed. R38 and R39 stay (R39 is reworded in landing 6).

## The two open results of 1b
- **Opposite orders between zooms (378 of about 3,168): lower them here.**
  - A player would see these. Between two keys the pair slides through each other, so near 14.5 or 13.5 one line covers the other. Lines 3 asks for "one steady order".
  - **Rule change in `order.rs#settle`:** where the next zoom in has an order with evidence, the pair takes it. Votes at 14 and 13 decide only pairs that have none.
  - Today that order is only a capped lean, which other votes can beat. `NEARER_PX`, `NEARER_MAX` and `NEARER_WEIGHT` go.
  - **Keep it only if**, in one run on New York against 1b's rule, opposite orders fall by more than side changes along tracks rise (404 at 14, 587 at 13 today), and Woodside's test passes. Otherwise put 1b's rule back and report both counts.
  - Some may remain, because nearby side changes are gathered at one place. Report them and add no second pass.
- **Pairs crossing between bundles (213 of 1,071 at zoom 15): do nothing here.**
  - A player would see a crossing in the short gap between two bundles.
  - The mock-up she approved had more (262 of 1,092), and solving all bundles together still left 167.
  - Solving each bundle alone is what lets T-7399 redraw only what an edit touched. T-7375 judges named places from pictures.

## Changes
- **`places/table.rs` (new)** owns the row's layout, scale and encoding, and the easing.
  - **Keys:**

| Key | Source |
|---|---|
| 13, 14 | that zoom's bundled look |
| 15, swap - 0.1 | layout 15, bundled |
| swap + 0.1, 17.2, 18.5 | layout 15, own-track look |

  - **Moves** are measured from the row's own point, in line widths, with south positive.
  - **Shares:** 1 where a line sits in a bundle slot or the own-track look laid it beside another, else 0. The widths task refines this.
  - **Added points:** only where a place bends at some key, with the row's other columns interpolated. Original points all stay.
  - **Rows another stroke draws** (`drawn_by` set) read that stroke's place at the nearest spot. The app needs one table row for every point.
- **`places/mod.rs`:** one function runs the pipeline from rows to table, for a given list of bundles (T-7399 needs the list). The export and the tests both call it.
- **`places/near.rs#ease_singles_to_doubles`:** keep each stroke's own points beside the eased ones. The ease is then part of the stored move, fading by key as the double's two rails are drawn apart, by the app's `lineGrowth` rule.
- **`places/order.rs#settle`:** the rule above.
- **`wasm/bundles.rs`:** the real export replaces `bundle_probe`. It takes the packed rows and the widths per zoom, and returns the rows with added points plus the table.
- **`wasm/places.rs`:** `line_place_layout` reads its numbers from `table.rs`.

**What stage 2 reads:** only `placeAt` on a stroke's row (east, south, share), for trains, clicks, hover, one-way arrows and edits shown ahead. Culling needs the largest move, which it can take from the table. So the export carries no bundles, orders, pieces or counts.

## Readers, from a search (sim lines from t7370, app lines from master)

| Thing | Readers | Owner after |
|---|---|---|
| `bundle_probe` | places_tests.rs:14, 209-215; code-map.md:99; scratch t7370/time.mjs:53, 98 | deleted |
| `LINE_LAYOUT` | bundles.rs:19; places_tests.rs:14 | wasm/bundles.rs |
| `order_bundles` | bundles.rs:10, 114; places_tests.rs:8, 747, 931 | order.rs |
| `NEARER_*` | mod.rs:66-68; order.rs:12, 405, 417 | deleted |
| `bundled_middles` | slots.rs:24, 332; bundles.rs:11, 121; places_tests.rs:9, 854 | slots.rs |
| `own_looks` | slots.rs:169; bundles.rs:11, 124; places_tests.rs:9, 752 | slots.rs |
| `places_px` | slots.rs:75, 338; bundles.rs:129; places_tests.rs:907 | slots.rs |
| `opening_zooms` | slots.rs:305; bundles.rs:11, 136; places_tests.rs:9, 753 | slots.rs |
| `ease_singles_to_doubles` | near.rs:275, 482 | near.rs |
| `line_place_layout` | wasm/places.rs:21; clock.worker.ts:293 | table.rs numbers |
| `line_places_of` | wasm/places.rs:26; line_places_tests.rs:6; clockMain.ts:477 | unchanged until T-7373 |
| row format in the app | linePlace.ts; railPolylines.ts:204-233 | unchanged |

## Deletes
- `bundle_probe`, its unused `_gap_px`, its `black_box` calls and its line in code-map.md.
- `NEARER_PX`, `NEARER_MAX`, `NEARER_WEIGHT`, if the order rule stays.
- The tests' own copy of the pipeline (`lay_out`).
- **Later landings:** T-7373 deletes the constant table (`constant_place`, `line_places_of` and its test). T-7302 deletes the old drawing and the `?places=1` switch. Saves hold none of this, so none convert.

## What the player will see
Nothing. No text and no changelog item.

## Not asked for
Nothing.

## Edit time and derived state
- **Edit time ok:** nothing here runs on an edit or a load yet. Easing goes once along each chain, with no whole-world scan inside a loop.
- **Derived state: none.** The table is returned and nothing is kept between calls. T-7373 decides who holds it.

## Tests (in `wasm/places_tests.rs`; what each must show)
- Bundle neighbours are one slot apart at every key and every 0.2 between, away from eases.
- At every joint on New York, mid-swap included, the drawn gap is never wider than the two ends' gap on the ground. Woodside's loose blue end is closed.
- A line with nothing beside it, away from joints and eases, stores zero moves and zero shares.
- No place turns by more than 1 in 2.5 (the build plan's figure).
- Shuffled and reversed rows give the same places.
- Original points all survive, with one table row per point, rows drawn by another stroke included.
- The single-to-double ease is there at 15 and gone at 18.5.
- A written table reads back the same through `line_place_layout`'s numbers.
- On New York, easing the swap zoom gives fewer steps over 4 px than leaving it uneased, in the same run.
- `places_nyc_woodside_is_one_bundle_until_it_opens` and `places_order_reads_past_the_bundle_to_where_two_lines_part` still pass unchanged.

**Changed expectation, approved here:** the `bundle_probe` length check at the end of `places_chains_hits_and_strands_independent_of_row_direction_on_curve` goes with the function.

**Fixtures:** `pack_rows`, `scramble_polylines`, `lay_curved_corridor`, `curve_with_a_line_joining` and `load_on_map_plane`, all in that file. If a shape doesn't reproduce in 2 runs, stop and report the shape needed.

## Pictures
- **Woodside:** 14 to 18, every 0.2 through the swap, beside the approved `artifacts/trainworld/review/woodside-bundle/woodside-warsaw-new-rule.png`.
- **Her Warsaw save at zoom 15, around 20.9604, 52.2193:** the lone green line must stay out of the bundle. If the test or picture shows it inside, stop and report.
- **How:** a script in the task's scratch folder loads the tree's WASM as `time.mjs` does and draws with `placeAt`'s rule. No game run, so no result from master is needed.

## Timing
- **Left for 1c:** the Rust so far takes 28.9% of today's drawing time on New York and 39.5% on Asia. That leaves about 71% (3.3 s) and 60% (4.7 s) for this task and the widths together.
- **Stop:** 3 rounds in one process, Rust against today's drawing, packing off. If the Rust median is longer than today's on either save, stop and report ms per step. Drop no key and change no constant to pass. The fallback is T-7347, which is Anita's call.
- **If it passes:** report the share left for the widths task.

## Commands
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `... test places`, then `... test` once
- Warsaw: `--save` accepts the task's own scratch folder, so the worker copies the save there. This assumes the tree is named t7398.
  - `venv/Scripts/python.exe trainworld/tools/worker_copy.py C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/her-warsaw-day382-2026-12-20.save C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7398/her-warsaw-day382-2026-12-20.save`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test places_warsaw_lone_line_stays_out_of_bundles --ignored --nocapture --save C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7398/her-warsaw-day382-2026-12-20.save`
- Build: `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Timeout 3600 -Run "node trainworld/tools/perf_bench.mjs build . --label t7398"`
- Timing: the same hold with `-Run "node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7398/time.mjs nyc"`, then `asia`. Copy the script from `scratch/t7370/` and point it at the new export.
- **Done:** `node trainworld/checks/gates.mjs --change feature`
- **Budget:** "Trip figures, sim" without `--full`, plus the timing her stage asks for.

## Production files
- `trainworld/sim/src/track/places/table.rs#*` (new)
- `trainworld/sim/src/track/places/mod.rs#*`
- `trainworld/sim/src/track/places/order.rs#settle`
- `trainworld/sim/src/track/places/near.rs#ease_singles_to_doubles#Stroke#from_polylines`
- `trainworld/sim/src/track/wasm/bundles.rs#*`
- `trainworld/sim/src/track/wasm/places.rs#line_place_layout`
- `trainworld/sim/src/track/wasm/places_tests.rs#*`
- `trainworld/docs/code-map.md`
- `trainworld/notes/T-7398.md` (new)

## The split-off task
- **Head:** [P1] {L:track-drawing} {after:T-7398} {goal:L3} "Redraw 1c2, line widths and the rest of the pictures". T-7399 then waits for it.
- **Context:** Lines 0.8 to 1.24 line widths apart are in no bundle, yet overlap at full width. Their share comes from the gaps the first search already found, with no second search. Pictures: Times Square, Prymasa, Warsaw East, Warszawa Zachodnia, trams, planned track.
- **Goal:** No two lines overlap where there is room to draw them thinner, and the whole layout takes no longer than the drawing players have now.
- **T-7398's Goal becomes:** every drawn line has one stored place at every zoom, with no gap where lines meet.

## Estimate
- **T-7398:** about 120 min, Opus. This is a guess, and the two similar landings took 3 to 4 hours of clock time. If it runs over, stop after the table and its tests, and hand the pictures to the widths task.
- **Widths task:** about 80-90 min, Opus. Also a guess.

VERDICT: simplest
