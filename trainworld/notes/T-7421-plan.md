# T-7421 plan: the redraw's line widths, the other pictures and the full timing

**Call made at landing, 12-22 06:05 (orchestrator):** in the overlap test, a crossing counts as one only where the two lines are half a slot clear of each other on both sides of it, and settled lines never count as crossing. It tightens the test, so two lines lying on each other can't pass as a crossing. The bar is 0.75 px with no length allowance; only the two Woodside pairs, within 50 m of that spot, are let through (T-7375's list). Timed 12-22: 52.5% of today's time on New York, 84.6% on Asia.

**Calls made mid-build, 12-22 03:30-04:50 (orchestrator, to t7421):**
- A place counts as agreeing, so a bundle may be cut there, only if both looks also have the lines in the same order.
- Memory: the first set of frees only, not the different shape (one layout at a time), which pulls against T-7399.
- `places_table_keeps_bundled_lines_a_slot_apart_and_turns_gently`: inside a swap the limit is the gap at the swap's far end (7.19 px there), since the lines are on their way to it. Up to the swap the limit stays.
- It lands with the overlap between layout zooms still there; that is T-7428, after this and before the pictures (T-7427).

**Plan check 12-21 (notes/T-7421-check.md): pass with two fixes, which win over the steps below:** run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` before the picture script; `worker_copy.py` needs the full new file name (`.../t7421/her-warsaw-day382-2026-12-20.save`), not a folder. Starts once T-7398 is on master; compare the points that depend on it with what it landed first.

Written 12-21 from master and tree t7398's files as they stand (uncommitted, still changing). I read the files directly and did not run `git diff`. Nothing here was run. This session has no write tool, so the plan is only in this message. Rust paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

## Know first
- **This differs from the text T-7398's plan hands over.** That text keeps lines 0.8 to 1.24 line widths apart out of bundles and thins them by distance, which needs a stored neighbour list. This plan bundles two lines exactly where their full-width strokes would overlap, so that range disappears.
  - It is her rule word for word (12-20): "lines should only be thin when they are bundled and bundling should only happen when they would overlap".
- **What it costs:** at zoom 15, two lines join a bundle at up to 19 m apart in New York instead of 12 m (Warsaw 15.6 m instead of 10). Two such lines each move at most 0.22 of a line width, about 2 px.
  - Three or more evenly spaced lines just inside that range draw as pairs with a gap between them.
- **Goals:** none less true. Lines 1, "A line's width depends only on how many lines run beside it", gets truer. Close in, lines on neighbouring tracks still thin by distance.
- **The switch:** the brief says T-7399 turns the drawing on. TASKS.md says otherwise: T-7399 is edits, T-7373 makes the game draw it behind the switch, and T-7302 turns it on for players.
- **One landing.** No split needed.

## Simplest model
**Invariant: two lines are in one bundle exactly where their full-width strokes would overlap. In a bundle a line has one slot and a slot's width; elsewhere it has its full width.**
- **Answer to T-7370's open question (line 133):** bundle membership decides the width. It is stored once, in the bundle's order, and written as the share in the place table. No second search, neighbour list or width pass.
- **On their own tracks** (zoomed in past the swap), a bundle's lines are placed by `OwnLook::places_px`. The share there comes from those same places: none at 1.24 line widths apart, full at 0.8, even in between. A pair's widths then never add up to more than its gap.
- **Between two stored zooms** the reader must go by map scale, not zoom. Today's straight line in zoom pulls bundled neighbours together between 15 and the swap: 1.34 px at 95%, 10.98 px at worst, of a 6.86 px slot (notes/T-7398.md). By scale over line width, the gap is exact without another key.
- **Why nothing simpler works:** leaving the bundling test at slot width needs a rule for the range between, which is the neighbour list. Reading by zoom needs an extra key.
- **Track rules:** 0 rows added, 0 removed, 0 reworded.

## Changes
1. **`places/bundle.rs`**
   - `BundleParams` gains the lone width.
   - `ClusterScratch::run`: a group holding one line is a lone line wide; a group of more is one slot a line. Two tracks of one line count as one line, as `by_line` already does.
   - `eval_place_at` passes the width on. `add_run` and `strays` keep the slot width.
2. **`places/mod.rs#Laid::find`** fills it from `Widths.lone_px`, which the caller already sends.
3. **`places/table.rs`**
   - `Look::push_at`: the yes/no "right beside" becomes the share by distance to the nearest group of another line on either side.
   - `Look::pushed` blends that share between two places, as it does the push.
   - `Look::moves`: on own tracks, a share change counts as a move of the same number of px, so an even change is not spread again as a jump.
4. **`map/linePlace.ts`**: `placeAt` and `PLACE_GLSL` blend by map scale over line width, from one helper built on `lineRampPx`. The keys, the row and what it returns stay as they are.
5. **Tests and pictures** below.

**Do 1 and 2 first, then run the Woodside and Warsaw tests before anything else.** They decide whether this model stands.

## What depends on T-7398, not settled yet
| Point | If it changes |
|---|---|
| `Widths { line_px, slot_px, lone_px }`, 15, 14, 13 in that order | step 2 and the timing script |
| The share as the third number of `Move`, set in `to_slot` and `push_at` | step 3 |
| `Jump` spreading move and share over one length | the claim that lines don't overlap while easing |
| Seven keys, swap plus and minus 0.1 | step 4 |
| The between-keys fault, which its notes leave to "outside this plan" | step 4 goes if T-7398 fixes it |
| Its `time.mjs` and picture script, neither in its scratch folder yet | copy them; else start from `scratch/t7370/time.mjs` and call `line_places` |
| Its timing result, not measured yet | the room left here; if it is already over, this task doesn't start |

## Readers, from a search (Rust lines from t7398, app lines from master)
| Thing | Readers | Owner |
|---|---|---|
| `BundleParams` | bundle.rs:547, 1051, 1130, 1162, 1627, 1847; mod.rs:16, 193; places_tests.rs:6, 338 | bundle.rs |
| slot width in the cluster | bundle.rs:853-856, 1104 | `ClusterScratch::run` |
| slot width elsewhere (unchanged) | bundle.rs:1770; slots.rs:20, 83, 312-355 | `Widths.slot_px` |
| `lone_px` | mod.rs:151; bundles.rs:46; table.rs:360-367, 484, 648; places_tests.rs:712 | `Widths` |
| `OwnLook::places_px` | slots.rs:75, 338; table.rs:456; places_tests.rs:869 | slots.rs |
| the share, written | table.rs:429, 461-462, 503-507, 614 | table.rs |
| the share, read | rendererShaders.ts:248-249, 478-482; drawnJoins.ts:87-88; strokeLod.ts:171 | `placeAt` |
| `placeAt`, `PLACE_GLSL` | rendererShaders.ts:247, 478-479; drawnJoins.ts:87; linePlace.test.ts:37-74; bandConstants.test.ts:52-53 | linePlace.ts |
| `u_place_zoom` (unchanged) | linePlace.ts:52; rendererDraw.ts:205; rendererShaders.ts:478-479; strokeWidth.test.ts:104 | rendererDraw.ts |
| the tests' copies of the reading rule | places_tests.rs:1097-1110, 1388-1395 | one test helper |

`placeKeys` and `placeLodError` don't change: a value between two keys still lies between its ends.

## Deletes
- The yes/no "beside" test in `push_at`, and the own-track rule in `moves` that treats any share change as a jump.
- In `places_tests.rs`: the "off a slot apart" sum and its printout in the New York table test, and the second copy of the reading rule.
- Nothing else is replaced here. The constant table goes in T-7373; the old drawing and `?places=1` go in T-7302. Saves hold none of this, so none convert.

## What the player will see
Nothing. The new drawing stays behind `?places=1` (`placesOn` in linePlace.ts), off everywhere including 8800, and the game doesn't call `line_places` yet. No text, no changelog item.

## Not asked for
Nothing.

## Edit time and derived state
- **Edit time ok:** nothing here runs on an edit, preview or load yet. The bundling test does the same work with another width. No scan is added.
- **Derived state: none.** The share is written with the row and kept nowhere else.
- **For T-7399:** a line's width changes only when its bundle does, so an edit has no separate widths to redo.

## Tests (in `wasm/places_tests.rs` unless named; what each must show)
- **Two lines side by side**, closer than a slot, between a slot and full width, and further than full width: half their widths together never exceed their gap, at every 0.2 from 13 to 18.5 outside the swap. The furthest pair stores no move and no share.
- **Four tracks 4 m apart, a line on each:** own tracks and partly thin at 17.2, full width at 18.5.
- **A line joining and leaving** (`curve_with_a_line_joining`): no overlap while it eases, at every 0.2 outside the swap.
- **One line's two tracks close together:** counts as one line and stays full width.
- **`linePlace.test.ts`:** the app and the shader agree at and between the keys, and two bundled neighbours stay one slot apart at every zoom from 13 to the swap.
- **New York and Warsaw (`#[ignore]`):** over every pair in one bundle, no overlap outside the swap. For pairs in different bundles, print the length that overlaps with at least a slot of room, and the ten worst places.
- **Unchanged and still passing:** `places_nyc_woodside_is_one_bundle_until_it_opens` (17 lines, opens between 16 and 17), `places_warsaw_lone_line_stays_out_of_bundles`, `places_nyc_table_closes_every_joint_and_eases_the_swap` apart from the deleted sum.

**Changed expectations, approved here:**
- `places_bundles_zoom_spacing_hook_crossing_tram_planned_prymasa_and_order`, case 1: its pair moves from 22 m to 30 m apart. At 22 m, full-width lines do overlap at zoom 15. What it asserts stays.
- `places_table_keeps_bundled_lines_a_slot_apart_and_turns_gently`: neighbours are one slot apart at every zoom up to the swap, where it now allows for the between-keys fault.
- Any other changed result: stop and ask.

**Fixtures:** `pack_rows`, `scramble_polylines`, `curve_with_a_line_joining`, `load_on_map_plane`, all in that file. If a shape doesn't reproduce in 2 runs, stop and report the shape needed.

## Stop rules
- Woodside's or the Warsaw line's test fails after step 2: stop and report the opening zoom or the distance. Move no constant. The other model is the handed-over one, thinning by distance on their own tracks, and needs a new plan.
- Different-bundle pairs still overlap with room: report the length and places. Add no repair pass. The orchestrator decides whether the Goal is met.

## Pictures (scratch script, no game run, so no master result needed)
- Times Square (-73.985, 40.758) and Woodside (-73.9012, 40.745); Warsaw East (21.053, 52.2513) and al. Prymasa with Zachodnia (20.9604, 52.2195). Zooms 14 to 18, every 0.2 through the swap, beside `artifacts/trainworld/review/woodside-bundle/woodside-warsaw-new-rule.png`.
- **Trams:** Berlin, `artifacts/trainworld/scratch/orchestrator/berlin/trainsworld-berlin-day-2.save`. I did not check that it has a tram beside a train line; if not, report it. A tram takes a train's share, so it can be slightly thinner than it needs to be.
- **Planned track:** any planned line in these saves; else a `pack_rows` pair with `LINE_BLUEPRINT`.
  - The table treats it as built, but the shader still gives it its own narrower width. "They should look the same as normal lines" (T-6725) belongs in T-7373, the first landing with real game pictures.

## Timing (a Helium worker on tree t7421, not the builder)
- **Compared:** the first `line_places` call plus taking both its arrays, against today's `lines.bands` + `lines.slots` with packing off, which is what players have. Same process, same build, same save.
- **Runs:** 3 rounds a save, each in a fresh process, swapping which goes first. New York is `T-007-real-nyc-converted.save`, Asia is `asianita-day568-converted.save`.
- **The number that stops the work:** the median of the three ratios is over 1.00 on either save. No rerun, and no key dropped or constant changed to pass. Report all three ratios and the ms. The fallback is T-7347, which is Anita's call.
- **Before this:** 28.9% on New York and 39.5% on Asia after T-7370, without T-7398's part.
- Commands, from the tree root, in order:
  - `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Timeout 3600 -Run "node trainworld/tools/perf_bench.mjs build . --label t7421"`
  - `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Timeout 3600 -Run "node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7421/time.mjs nyc"`
  - the same with `asia`

## Builder's commands
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `... test places`, then `... test` once
- `... agent_cargo.py test places_nyc_woodside_is_one_bundle_until_it_opens --ignored --nocapture`, and the same for the New York table test
- Copy the Warsaw save with `trainworld/tools/worker_copy.py` from `artifacts/trainworld/scratch/orchestrator/her-warsaw-day382-2026-12-20.save` to `artifacts/trainworld/scratch/t7421/`, full paths. Then `... test places_warsaw_lone_line_stays_out_of_bundles --ignored --nocapture --save <that copy>`
- `npm run test:ts --prefix trainworld/app -- src/map/linePlace.test.ts`, then `bandConstants.test.ts`, `drawnJoins.test.ts`, `strokeWidth.test.ts`
- `npm run check --prefix trainworld/app`
- **Done:** `node trainworld/checks/gates.mjs --change feature`
- **Budget:** "Trip figures, sim" without `--full`, plus the timing her Goal asks for. I read the allowlist but did not run `worker_allowlist.py` on these; check them before launch.

## Production files
- `trainworld/sim/src/track/places/bundle.rs#BundleParams#ClusterScratch#eval_place_at`
- `trainworld/sim/src/track/places/mod.rs#Laid`
- `trainworld/sim/src/track/places/table.rs#Look`
- `trainworld/sim/src/track/wasm/places_tests.rs#*`
- `trainworld/app/src/map/linePlace.ts#placeAt#PLACE_GLSL`
- `trainworld/app/src/map/linePlace.test.ts#*`
- `trainworld/notes/T-7421.md` (new)

## Estimate
- **About 90 min, Opus** (guess): under 100 lines of code, the rest tests and pictures. The Helium timing is extra.
- The three landings before it took far longer than their guesses: T-7368 3 h 05, T-7379 4 h 16, T-7370 2 h 42 from launch to landing, reviews included. If it runs long, stop after the tests and hand over the pictures.

VERDICT: simplest
