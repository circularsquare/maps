# Plan for T-7513, landing 3: lines keep their side when zoomed out

**Start with "Left for T-7513" in [T-7514.md](T-7514.md):** a double shift where a double parts by Warsaw Central, 41 overlaps at zoom 15.8, and what the overlap test should measure.

Written from reading only; nothing was run. This replaces landing 3 of notes/T-7513-plan.md.

**Settled (orchestrator, 12-22), over anything below:** Anita's rule: zoomed out, only the bundle counts: its middle path, each line in its slot, and a line slides from there to its own track as you zoom in. The three fixes of notes/T-7513b-check.md item 6 are part of this. Bundles that cover each other far out stay as they are; she sees pictures afterwards.

## Context
The stored move is "bundle's middle minus track, plus slot", in line widths. The first part should shrink as you zoom out. `placeAt` stops at zoom 13 (`linePlace.ts:65-73`), so further out lines overshoot the middle. That is what Anita saw in Warsaw.

## Pick: A's rule, stored as one extra pair of numbers
**Rule:** zoomed out, a line is drawn at its bundle's middle plus its slot, and its own track plays no part.

`placeAt` already reads places in a straight line by scale (how many line widths a stretch of ground is). Under zoom 13, model A is exactly such a line: `slot + ground part × scale`. Two points fix it: **scale 0 (the slot alone)** and **zoom 13 (today's value)**. So C's extra move is A's slot part, and nothing is repaired afterwards.

The older plan needs three corrections:
1. **Ease both parts together.** A line whose track already lies near its slot has almost no jump at zoom 13, but a full slot jump further out. `moves` would skip it (`len > SAME_PX`, `table.rs:452`). One jump must carry both parts, sized by the larger.
2. **Read by scale, never by a converted zoom.** Scale isn't steady below zoom 12 (0.32 of zoom 13's at zoom 10, 0.35 at zoom 9), so `placeZoom`'s search can't be extended down.
3. **Fix the zoomed-out copies.** `LOD_KEY_SCALE` assumes zoom 10 is the worst case. Lines stop thinning at zoom 9, so zoom 7 is 3.6 times worse. A dropped point could then be about 0.9 px off, over the half-pixel limit.

## The three models

| | A. Two parts at every layout | B. The bundle's own path | C, corrected (pick) |
|---|---|---|---|
| In its slot under 13? | Yes, by the formula | Yes, by the geometry | Yes, same formula as A |
| 13 to 15 | Blends three layouts, so lines can still cross. T-7509 is slightly easier, since each layout can be read at any zoom | Harder: needs a changeover where bundles differ | Same as today. T-7509 is no easier or harder |
| Numbers per point (12 now) | 16 (15, padded to even) | 12, plus paths and slot lists | 14 |
| Extra memory, New York / Asia, per view and copy | about 7 / 15 MB | not estimated | about 3.5 / 7.4 MB |
| Deleted | `placeZoom`, the 17.2 key, the shader's width ramp | Nothing: it still needs the right move at the changeover | `placeZoom`, the shader's width ramp, the floor at 13 |
| Clicks, arrows, trains, far copies | All read new numbers | All need a second geometry | Same `placeAt`, given a scale |
| Risk | Jumps from 15 to 17.2 get one fixed length, so New York needs a recount | Largest change | Smallest change |

- **A's extra cost buys nothing now.** It still needs layouts 13, 14 and 15, because their bundles differ. It also still needs a scale to blend them.
- **B's saving is mostly there already.** Far out, the simplified copies draw fewer points.

## What to build
**Rust, `table.rs`**
- Row: slot pair in words 0-1, the four keys' moves in 2-9, their shares in 10-13. `STRIDE` is 14. The slot pair uses zoom 13's share.
- `Move` becomes five numbers: move, share, slot part. The slot part is 0 for every key but 13.
- `ease` and `meet` shift all five with one weight. Jump length and `meet`'s reach use the larger of the move and the slot part.
- `row` adds no lift to the slot pair.

**App**
- `placeScale(zoom, size)` replaces `placeZoom`. The readers, `PlaceLook` and the uniform (`u_place_scale`) carry the scale.
- `placeAt` and its shader twin search five scales: 0, then those of 13, 14, 15 and 17.2. The shader gets them as constants.
- `placeReach` includes the slot pair.
- `placeLodError` adds the slot pair's error to zoom 13's, since both count between them. `LOD_KEY_SCALE` becomes zooms 7, 13, 14 and 15, with 7 for the slot pair and its share.
- `PLACE_COPY_ZOOM` becomes zoom 15's scale.
- `PLACE_KEYS` stays as zooms, for the gap banner's samples.

The place texture needs no change: it only needs an even row length.

## Production files
- `trainworld/sim/src/track/places/table.rs#STRIDE`, `#SHARES_AT`, `#Move`, `#meet`, `#ease`, `#to_slot`, `#moves`, `#view_places`, `#load`, `#store`, `#row`
- `trainworld/app/src/map/linePlace.ts#PLACE_STRIDE`, `#placeScale`, `#placeZoom` (deleted), `#PLACE_COPY_ZOOM`, `#keyBelow`, `#placeAt`, `#placeLodError`, `#placeReach`, `#PLACE_GLSL`
- `trainworld/app/src/map/strokeLod.ts#LOD_KEY_SCALE`
- `trainworld/app/src/map/rendererStrokes.ts#pickStrokes`
- `trainworld/app/src/map/renderer.ts#placeZoom`, `#place`, `#placeReach`
- `trainworld/app/src/map/rendererDraw.ts` (lines 206, 441 and 1093)
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS`, `#TRAIN_VS`
- `trainworld/app/src/map/oneWayMarks.ts` (uniform and draw option)
- `trainworld/app/src/map/networkEval.ts#PlaceLook`, `#placeOf`
- `trainworld/app/src/map/bandConstants.ts#placeAlong`
- `trainworld/app/src/map/pick.ts` (line 231)
- `trainworld/app/src/map/drawnJoins.ts#BandView`, `#bandView`, `#drawnEnd`
- `trainworld/docs/ui-map.md` (lines 392-396) and `trainworld/docs/code-map.md` (line 346)

`wasm/places.rs#line_place_layout` follows `STRIDE` by itself.

## Tests

| Test | Old result | New result |
|---|---|---|
| `places_tests.rs#Drawn::at` | layout `[12, 1024]`; held at 13 below it | `[14, 1024]`; reads down to scale 0 |
| `curve_faults`, `places_table_one_line_on_two_tracks_stays_full_width` | shares in words 8..12 | words 10..14 |
| `places_real_save_traffic_covers_less_in_its_own_slots` | moves in words ..8 | ..10 |
| `linePlace.test.ts` | place held below 13; `placeZoom` never under 13 | two lines stay one slot apart from zoom 7, at sizes 0.5 to 2 |
| `bandConstants.test.ts` | copies within 1 px, zooms 10-14 | within 0.5 px, zooms 7-14 |

- **Only setup changes, same expected results:** `crossoverPick`, `drawnJoins`, `oneWayMarks`, `networkEval` and `strokeWidth` tests, and `testPlaces.ts`.
- **Test widths:** `slot_w_px_for` stops at zoom 12 and must follow the app's ramp down to 9.
- **Leave `curve_faults` at 13 and up.** Its turn limit isn't promised further out, where a jump keeps its length on the ground, as today.

**New, ignored by default:** `places_real_save_zoomed_out_lines_keep_their_slots`, in `places_tests.rs`. At zooms 7 to 13 in steps of 0.25, clear of places where the bundle's lines change:
- each line is within 0.5 px of layout 13's middle plus its slot
- neighbors keep the bundle's order

Order at scale 0 and at 13 proves every zoom between, because each place moves in a straight line. It must fail on master for Warsaw at zoom 12 and pass on both saves after.

**New, small:** a line whose track lies on its slot at zoom 13 still eases into the bundle at zoom 10.

## Checks
1. Start after landings 1 and 2 are in. They change `JOINT_M`, which `table.rs` reads.
2. Copy `artifacts/trainworld/scratch/t7478/warsaw.save` into the worker's own scratch folder. New York is `trainworld/T-007-real-nyc.save`.
3. Run `agent_cargo.py test <name> --save <path> --ignored` on each save, then the Rust suite, `test:ts` and the typecheck.
4. On New York, run `places_real_save_settled_lines_dont_overlap` before and after. Counts at 14 and closer must not change. From 13 to 14, some jumps may be longer; report any difference.
5. Count points in the table, and segments in the copies for zooms 8, 10 and 13, against master. Report growth over 10%.
6. One game run on Warsaw with `?places=1`: pictures at zooms 9, 11, 12 and 13, plus a click on a line, an arrow and a train at 12.
7. If the fault doesn't show in 2 runs, stop and report.

## Limits
- **13 to 15 is not fixed.** Lines can still change sides there. T-7513 closes for under 13, and T-7509's goal should take over "no line changes sides from 13 to 15".
- **Separate bundles can cover each other far out, as today.** In Warsaw, five lines take about 145 m of ground at zoom 13 and 455 m at zoom 10. Have the new test print how much this happens.
- **Below zoom 7** the half-pixel limit isn't promised.
- **T-7461** also edits `table.rs` and must rebase. Its width takes the share's place, so the two fit together.

**Time:** about 130 minutes of one agent. Similar work: T-7461 56, T-7427 59, T-7375 126, and T-7374 222 (it also changed the row and its readers).

Ask Anita (with the pictures, not before building): far out, two bundles on nearby streets can cover each other. Should they join into one wide bundle, or is covering fine? I'd leave it unless it bothers her in the pictures.

VERDICT: PASS - simplest is one stored slot pair read at scale 0, which gives model A's exact rule under zoom 13 with the smallest table and change.
