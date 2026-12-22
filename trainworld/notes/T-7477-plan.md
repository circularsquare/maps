# T-7477 and T-7478: every line on its track zoomed in, drawn once zoomed out

**Settled after the plan check, 12-22 (orchestrator; these win).**
1. **All bundles open at one zoom**, her yes 12-22 ('ok, same zoom', ask a-2026-12-22-29), though goal Lines 3 gets a little less exact.
2. **Trams** stay three quarters of a line's width, her 12-18 call, unless she says otherwise.
3. **More tests read the second layout or the old stride, and change with it (approved):** in places_tests.rs `places_table_keeps_bundled_lines_a_slot_apart_and_turns_gently`, `curve_faults` with `places_traffic_lines_touch_in_a_bundle_whatever_their_riders`, `places_traffic_moves_neighbours_gently_where_a_line_gets_wider`, `places_table_draws_a_branch_from_where_its_line_is_drawn`, `no_overlap`, and the hard-coded 22 words a row: each keeps what it says about the bundled look and loses what it says past the swap. drawnJoins.test.ts loses "east/west mismatch inside the swap". strokeWidth.test.ts expects band 1 only while bundles are closed. workers/linePlaces.test.ts skips the last word of a row: fix its index.
4. **The new shader number is named `u_place_closed`** (STROKE_VS has a local `closed`). The train pass and both uniform lists in renderer.ts need it. `placeRests` checks every word of a row.
5. **Saves:** New York is T-007-real-nyc.save. Warsaw is artifacts/trainworld/scratch/t7428/her-warsaw-day382-2026-12-20.save; on master it shows 22 places in the gap banner, the worst 27.09 px.
6. **Budget, granted for T-7477:** one game run on each of the two saves with the numbers under "How it is checked", in Line and Traffic, plus the screenshots at her pictures' spots and New York at 16.6. T-7478 the same.
7. The whole suite with `?places=1` on is T-7376's, not this one's.
8. If a "fails first" test doesn't fail on master in two runs, stop and report the shape you need.

## Summary for Anita

- **Zoomed in, Line:** every line sits exactly on its track, and all lines have one width (trams stay thinner, as today). Where lines share a track they lie on top of each other and you see one, as in the published game.
- **Zoomed in, Traffic:** the same solid lines, with the faded ribbon behind as wide as the riders. This is what the published game draws, so it stays.
- **Zoomed out, Line:** lines that would overlap run side by side as one bundle, evenly spaced and in a steady order. Each line is drawn once, so green sits beside yellow instead of on both sides of it.
- **Zoomed out, alone:** a line with nothing beside it stays on its track at full width.
- **In between:** bundles open once and stay open. In New York that is zoom 15.9 to 16.7, in Warsaw 15.6 to 16.4. All bundles open together, at the zoom where the published game opens them.
- **Traffic zoomed out** keeps today's look until its own task lands.
- **Your pictures:** the drawing kept lines side by side at every zoom, even fully zoomed in. That moved red and yellow off their track and made one line thin.

## Context

With `?places=1`, a bundle that opens does not go back to its tracks. It switches to a second stored layout, "own tracks", which still pushes lines on one track a slot apart and holds that past zoom 18.5. Rules A and C make that layout unnecessary.

**Simplest model:** store only the bundled place. Multiply the move and the thinning by one number for the whole map, `closed`, which goes from 1 to 0. At 0 nothing is read.

### Cause of each picture

| Picture | Cause | Sure? |
|---|---|---|
| 1, 2: red and yellow beside their track | `push_at` (`table.rs`) and `side_by_side` (`slots.rs:209`) keep lines on one track apart at every zoom | Proven in code |
| 1: right-hand pair on no track | At share 1 a double's spread is multiplied by 0 (`rendererShaders.ts:310`), so it collapses between its rails while the singles it meets sit on them. The gap is half the rail spacing, which is T-7453's gap | Code proven; matched to the picture by eye |
| 2: fat red hooks | A double going from share 1 to 0 near such a joint | Guess |
| 3: one thin line | A lone line's width grows with the ground once doubles part, but share 1 switches that off (`rendererShaders.ts:311`), so a slot stays 6.9 px | Proven in code |
| 4: green on both sides of yellow | `strands` (`bundle.rs:191`) gives green's two tracks a slot each | Likely; not traced at that spot |

## Landing 1: T-7477, zoomed in

**Rule:** a line's stored move and thinning are multiplied by `closed`, which goes from 1 to 0 as 4 m on screen goes from 4 to 7 px; after that nothing is read.

**From which zoom nothing is stored or read:** 16.7 in New York, 16.4 in Warsaw, 17.1 at the equator (the latest anywhere).

### Changes

1. **One number.** `closed` is the near half of `bandStrength` (`rendererParts.ts:93`), without its zoom 9.5-10 fold. With places on, `bandOn = closed` in Line and stays 0 in Traffic until T-7433.
2. **Apply it everywhere a place is read.** `strokeEnd` already scales the share. Add it to:
   - `placeOffset` in the stroke shader (549-553)
   - the share in the train shader
   - the CPU readers: `pick.ts`, `drawnJoins.ts`, `oneWayMarks.ts`, `networkEval.ts`
3. **Doubles spread by the same number.** With places on, a double's growth is `1 - closed` in both views, instead of `lineGrowth`. A single's stored ease onto the double's middle fades at the same rate, so an ordinary double-to-single joint meets at every zoom. This needs `closed` as its own uniform, since Traffic's `bandOn` is 0.
4. **Smaller table.** Keys become 13, 14, 15 and 17.2, all bundled. A row is 12 numbers instead of 22, still even as the shader needs.
   - The 17.2 key is needed because a slot's distance from its track grows with the ground until the opening ends.
   - `placeAt` already interpolates by ground size per line width, so four keys are exact.
5. **Keep `u_places` on when `closed` is 0** and skip only the fetch. Otherwise planned lines change look at the opening (`rendererShaders.ts:431`).

### Which line shows, and what the pointer picks

- **Shown:** the last drawn, as with `?published=1` (`rendererDraw.ts:170`). By reading, that is the later one in the save's line list.
- **Hover:** picks that top line and lists the others under it.
- **Click:** picks the nearest. On a tie within 2 px it takes the larger line, and clicking again steps through the rest, then the track.
- No new code: `place` is null when `closed` is 0, so these run as published.

### Faded ribbons in Traffic

- The ribbon is the shader's `trafficBand` path. `trafficBands.ts`, which the brief points to, is the zoomed-out side-by-side packing.
- All ribbons are drawn before all solid lines.
- **Shared track:** ribbons are centred on each other. A wider one underneath shows at the edges; a narrower one is covered.
- **Close tracks:** they overlap and the later one covers.
- The solid line reaches Line view's width at 4 m = 10 px: New York 17.2, Warsaw 16.9.

### Fails first

- `linePlace.test.ts` / `strokeWidth.test.ts`: two lines on one track, 4 m at 7 px or more: move 0 and the lone width.
- `drawnJoins.test.ts`: a double and its singles meet at every zoom from 13 to 18.5.
- `strokeWidth.test.ts`: solid width is equal in Line and Traffic once 4 m is 10 px or more.

### Expected results that change (approve with this plan)

- **Deleted, they test the second layout:**
  - `places_own_look_moves_only_lines_without_room`
  - `places_own_look_keeps_the_bundles_order_on_a_shared_track`
  - `places_own_look_ignores_a_short_shallow_cross`
  - `places_table_pushes_lines_apart_where_they_are_drawn`
  - `places_table_four_tracks_get_their_full_width_when_there_is_room`
- **Cut to their bundled half:**
  - `places_nyc_woodside_is_one_bundle_until_it_opens`
  - `places_nyc_table_closes_every_joint_and_eases_the_swap`
  - `places_table_eases_a_single_onto_a_double_until_its_rails_part`
  - `places_real_save_settled_lines_dont_overlap`
  - `places_real_save_traffic_covers_less_in_its_own_slots`
- `strokeWidth.test.ts:161-171` expects band 1 with places on at every zoom.

## Landing 2: T-7478, zoomed out

**Rule:** a line has one slot in a bundle, however many of its tracks are in it.

### Changes

1. Delete `strands`. Lines are then keyed by their real number, so both of green's tracks go to one slot and draw as one.
2. In `add_run` (`bundle.rs:1722-1731`), keep every pass of a chain that lies in the bundle, not only those within 1.5 px of the nearest. This is T-7451's cause at Hoboken.
3. Keep T-7375's rule that a track between a bundle's outermost tracks belongs to it. It puts yellow in green's bundle.

### Fails first

- A line whose two single tracks run either side of another line gets one slot, beside it. Same for the shape with two such lines.
- A track that loops back beside itself has both legs in one slot.

### Expected results that change (approve with this plan)

- **Deleted:** `places_strands_pairs_apart_and_wrap_once`.
- **Cut to its chain and hit half:** `places_chains_hits_and_strands_independent_of_row_direction_on_curve`.
- **From two slots to one:** `places_warsaw_line_between_another_ones_tracks_is_beside_it`. The builder lists old and new.

### Watch

- T-7453's note warns that one slot for both tracks can make a line pass over its neighbour between the zoom 14 and 15 layouts: line 6 over line 5, 468 m at 20.93856, 52.20876. Look there and report it; don't add a special case.
- A width change is spread over at least 30 px each side, about 54 m at zoom 15 in New York. Anita liked about 250 m in T-7347. Judge it from a picture after this landing.

## Production files

**T-7477**
- `trainworld/sim/src/track/places/mod.rs#Laid`, `#settle`, constants
- `trainworld/sim/src/track/places/table.rs`
- `trainworld/sim/src/track/places/slots.rs`
- `trainworld/sim/src/track/wasm/places_tests.rs`
- `trainworld/app/src/map/linePlace.ts`
- `trainworld/app/src/map/rendererParts.ts#bandStrength`, `#viewStrokeSetup`
- `trainworld/app/src/map/rendererDraw.ts` (uniforms at 183-206, `placed` at 269, chevrons at 439)
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS`, `#TRAIN_VS`
- `trainworld/app/src/map/renderer.ts#place`, `#trainLook` and the uniform lists
- `trainworld/app/src/map/pick.ts#topSeg`
- `trainworld/app/src/map/drawnJoins.ts#bandViews`, `#drawnEnd`
- `trainworld/app/src/map/networkEval.ts#tripAt`
- `trainworld/app/src/map/testPlaces.ts`
- `trainworld/app/src/workers/linePlaces.test.ts`
- `trainworld/app/src/map/linePlace.test.ts`
- `trainworld/app/src/map/drawnJoins.test.ts`
- `trainworld/app/src/map/networkEval.test.ts`
- `trainworld/app/src/map/oneWayMarks.test.ts`
- `trainworld/app/src/map/crossoverPick.test.ts`
- `trainworld/docs/code-map.md`, `trainworld/docs/architecture.md` (the places paragraph)

Edited last, once T-7347 has landed (its tree holds them): oneWayMarks.ts, strokeWidth.test.ts and bandConstants.test.ts, beside the files above.

**T-7478**
- `trainworld/sim/src/track/places/bundle.rs#strands`, `#add_run`
- `trainworld/sim/src/track/places/near.rs#Stroke`, `#Chain`
- `trainworld/sim/src/track/places/mod.rs` (the `strands` call and constants)
- `trainworld/sim/src/track/places/order.rs`
- `trainworld/sim/src/track/places/slots.rs`
- `trainworld/sim/src/track/places/table.rs`
- `trainworld/sim/src/track/wasm/places_tests.rs`
- `trainworld/docs/code-map.md`

## Deletes

**T-7477**
- `slots.rs`: `OwnLook`, `OwnGroup`, `OwnTrack`, `own_looks`, `own_look`, `PairSides`, `side_by_side`, `widths_px`, `Piece`, `opening_zooms`, and the growth part of `ease_left`
- `table.rs`: `At::Swap`, `Key.own`, `HALF_SWAP`, `ALONE_SWAP`, `EASE_SWAP_M`, `BEND_SWAP`, `raw_swaps`, `Places.swap`, `joint_swap`, `Look::pushed`, `push_at`, `View.wide`
- `mod.rs`: `Laid.looks`, `Laid.opens`, `opens_at`, `OWN_SAME_M`, `OWN_OVER_M`, `OWN_BACK_M`, `SIDE_RAMP_PX`, all `OPEN_*`
- `linePlace.ts`: `halfSwap`, `relative`, `swapAt`, `swapZoom` and the shader's swap branch
- Stays: `cheapest_sides` and `place_len_m`, which `order.rs` also uses

**T-7478**
- `strands`, `SameLineGrid`, `StrandsStats`, all `STRAND_*`, `SAME_TRACK_D_PX`, and the `line` / `real_line` split

## How it is checked

**T-7477**, on `T-007-real-nyc.save` and Warsaw day 382, in Line and Traffic at zooms 17.5 and 18.5, over every line stroke:
- Farthest any line is off its track: **0**.
- Number of solid widths: **1**, with trams counted apart and nothing selected.
- Joints: no red gap banner on Warsaw with `?places=1&invariants=1`, also at 15.7, 16.0 and 16.3.
- No table number hits its limit; the count at `table.rs:908` stays 0. A 70 m wide bundle far north comes close at the 17.2 key.
- One `edit-work.mjs` count on New York. The layout only loses steps, so its work must not rise.
- Screenshots at the spots in pictures 1 to 3.

**T-7478**, same saves:
- Lines with two slots at one place of a bundle: **0**.
- Short crosses / hidden km at zooms 13.4, 14.4 and 15 must not grow much. Before: New York 14/56.5, 11/24.9, 11/10.2; Warsaw 0/2.6, 1/0.8, 1/0.1. Stop and report if New York's hidden km grows by more than a tenth.
- One `edit-work.mjs` count, and screenshots of picture 4 and Hoboken (-74.0302, 40.7357).

## Other tasks, and the order

| Task | After this plan |
|---|---|
| T-7453 | Drop both unlanded changes. Close it if Warsaw shows no banner in T-7477's check; otherwise reopen for the zoomed-out rest only (at most about 3 px). Its proposal to split a line is turned down |
| T-7451 | Folded into T-7478. New goal: Hoboken's return leg is in the bundle and drawn once |
| Key zooms past the swap | Not needed |
| T-7461 | **Keep holding it.** Still needed below the opening: width stored beside place, cuts at stations, joints that count width. Not needed: everything on own tracks (`push_at`, `widths_px`, `SIDE_RAMP_PX`, the 26 km past the opening). Rebase after T-7478 |
| T-7433 | Still needed below the opening, using the same `closed`. Close in, nothing |
| T-7450 | Done past the opening; still needed below it |
| T-7347 | Independent, no shared files |

**Order:** T-7477, T-7478, T-7461, T-7433, T-7450, T-7376.

**Minutes:** about 90 for T-7477 and 75 for T-7478, one Opus agent each. Similar tasks took 47 to 75; T-7477 touches more readers.

## Risks

- **One opening for the whole map.** Today each bundle opens somewhere from 15.5 to 17. Goal Lines 3 says lines stay bundled "until it can't cover all their tracks", so a wide bundle such as Woodside may now open a little later than that, and a narrow one earlier. Opening each bundle separately would need a stored zoom per point and a second number for doubles.
- **A line on double track widens during the opening.** Its two tracks part before they are fully clear of each other, so the pair reads as one wide stroke, up to about 17.6 px at 4 m = 7 px against 10.6 px for a lone line. The published game does this slightly later. Check a picture at New York 16.6.

Ask Anita: all bundles would open at the same zoom, as in the published game, instead of each when its own tracks have room. Is that fine? I'd do it: it is much simpler and is what players see now.

Ask Anita: trams are three quarters of a line's width in Line view, from your 12-18 call. Should they stay thinner fully zoomed in? I'd keep it.

VERDICT: PASS - simplest model: store only the bundled place and fade it out once for the whole map. T-7477 deletes more than it adds.
