# T-7302, landing 3: no line is pulled toward the middle of a double

Written 2026-12-28 by the track lead, read in tree t7302 (landing 2 as built, base bf61581c1; nothing run). The check's three fixes (`T-7302-L3-check.md`) are in. Takes over from "Changes, landing 3" and "Files, landing 3" in `T-7302-plan.md`; its Step 0 still holds and is named below. **Start after landing 2 is on master.** One landing, about 70 min, Claude Opus. Paths are under `trainworld/`.

## Accepted, waiting for Anita's word on R38 (track lead, 12-28 night)

Built as the next section says (`F_WAY_BACK`), seen in `artifacts/trainworld/scratch/t7302c/island-sheet.png`: one stroke at zoom 15 and 15.7, two from 16, nothing see-through, 16.5 and 17 as settled. At 16 the station's two tracks lie a little wider apart than settled: accepted, seconds only.
Neon's second look is done, one finding fixed: at a line's end the way back is hidden only where the way out on the same piece covers it. Seen in `line-end-island.png` (same folder), accepted: the wide part runs a little longer and there is the small step, seconds only.
**The question is a-2026-12-28-7** (R38, wording as in "Track rules" below). The landing waits only for her yes.

## Settled after the second pictures: the way back opens with the bundles (track lead, 12-28 night; read in tree t7302c, nothing run)

The rule in the next section stays. **Its "How" is replaced by this**, because at zoom 16.5 the approaches show two strokes and the island station one (`after2-first-island-z16_5.png`), and at 17 the second is see-through with darker beads (`after2-first-island-z17.png`).

**Why.** Two different things open them. A double, and every line with its places, opens as the map's bundles do: `placesClosed`, from 1 to 0 while 4 m on screen goes from about 5.3 to 7 px (about zoom 15.7 to 16.1 at Tallinn), the same moment for every piece. That is `growth` in the stroke shader.
`F_PAIR_XO` waits until there is room for a crossover's colour between two parted tracks, which is most of a zoom level later, and then fades it in. The version with the measured lane kept that test, so it moved with the island's width.

**So: the hidden way back shows when the bundles are half open, everywhere at once, and whole, never faded.** Hidden where `growth < 0.5`, drawn as any stroke from there on.

- A flag of its own on the row, in place of `F_PAIR_XO`, on a free bit of `a_flags` (check `F_HOLE`, `railFlags` and `LOOK_SHIFT` first). In the stroke's vertex shader, after `growth` is set: a row with it is culled while `growth < 0.5`, in every pass. No `v_alpha`.
- The row keeps its own lane (`q.lane`): the `LANE_ONE` swap goes, and with it the wider pick reach of a hidden stroke.
- `F_PAIR_XO` and real crossovers stay as they are.
- The approaches need no change: they already open by `growth`.
- About 10 lines in all, in place of the 10 there now. **Stop and tell me** if no bit is free, if `growth` isn't what opens the approaches before the places are in, or if it goes over about 25 lines.

**To show**, island station, first seconds beside settled, at zoom 15, 15.7, 16, 16.5 and 17, on one sheet; the new line at 16.5. Expected: one stroke along the whole line at 15 and 15.7, two at the station from 16, with the approaches one thick stroke or two as in the settled picture. The small step where the line goes from the middle of a double to its own track stays: accepted, it goes when the places are in.
The two times (9 s at opening, 8.5 s for a new line, big save, 3 cores) are enough, no new run. Then Neon's short second look, then the track lead asks Anita.

## Settled after the build: one stroke until the places are in (track lead, 12-28 night; by reading and from the builder's picture)

The picture (`artifacts/trainworld/scratch/t7302c/first-seconds-before-after.png`) shows what this plan missed: round an island station the line's two tracks are drawn apart, and it gets nearly twice as wide,
with round ends, until its places are in. **Not accepted**, however long it lasts: goal Lines 1 says one width. The double (about 2 px to the side) is fine.

**Rule: until a line has its places, its way back isn't drawn where it runs on the same piece of track as its way out, while the map is too far out to tell the two tracks apart.**

So it keeps one width and sits on the track of its way out: about 2 px to the side on a double and 4 px round an island at zoom 15. Then it slides to its place, as now. Closer in, where a double opens into two tracks,
both are drawn on their own tracks as built.

- Where: `rowStrokes` in `networkLines.ts`. For a row that draws itself (`drawnBy` < 0), of run 1, without places, on a piece where a row of run 0 draws itself too, neither of them faded.
- How: such a crossover already exists. `F_PAIR_XO` is hidden until the double's middle opens (`rendererShaders.ts`, `pairXo && lm < 2`). Give the row that flag and the lane value of a plain double, so it opens at the same zoom.
  **[guess]** that nothing else in the flag gets in the way: read its readers first (`drawnJoins.ts`, `rendererShaders.ts`).
- The stroke stays in the buffer, only hidden, so trains, picking and `rowSegs` keep theirs. Don't leave it out.
- Not a second way to move a line: nothing is moved.
- About 10 lines. **Stop and tell me** if it needs a new attribute or more than about 30 lines, or if a train of the way back is drawn elsewhere than now.

`drawnJoins.test.ts` without "lone member at a 7 m cut": right. The app reads joins only once the places are in (`placesFinal` in `clockInvariants.ts`), and that jog is the line on its own rail.

**To show**: the same picture again (double and island, zoom 15, first seconds and settled), one at the zoom where the double opens, and one of a line just made through an island station. Two times on the big save: from the first
drawn line to its places at opening, and the same for a line just made. An edit to a line that has places keeps them (`keepPlaces`), so this is only for opening and for new lines.

**Anita's question** (a-2026-12-28-2) said "about 1 px", which is wrong. It is withdrawn, and the track lead asks again with the new picture and the two times. **The landing waits for that answer; a yes to the old question doesn't count.**

## The rule

**A line stroke is drawn at its stored place, or on its own rail when it has none. No other code moves it sideways.**

Today one exception is left. For each point of a drawn line the sim works out how far the middle of its double is (`shared_mid`, the 7th number), eases it over 30 m at joints, and the app pulls the line that way while zoomed out. The app uses it only for a line that has no stored place (`networkLines.ts` `addAlong`: `places ? undefined : wp.mid`), so for the seconds until the places arrive.

Nothing simpler: the column, its easing and its shader term have no other reader (search below), and leaving any of them keeps a second way to move a line.

## What the player will see

For the seconds before a line's place arrives (a save just opened, a line just made, or places that couldn't be worked out), a line on one track of a double sits on its own track instead of nearer the double's middle: about 2 px at zoom 15, about 4 px beside an island platform, always one line wide (see the top). Then it moves to its place, as now. Settled (orchestrator, 12-27). Nothing else changes. No text, no changelog item.

**Not asked for:** nothing.

## Track rules

R38, one row reworded, none added. It drops the clause that stops being true and is again the wording it had until 12-18. R39 already says where a line on a double is drawn.
- Old (30 words): "Each track draws at its true offset, one width per view, zoom and kind; a line on or off a double shifts toward its middle, still covering its own track."
- New (14 words): "Each track draws at its true offset, one width per view, zoom and kind."

It is with Anita (asked by the track lead 12-28). **The build doesn't wait for it, the landing does.** The row's code cell loses `lineShiftPx`; its test cell loses the four tests it names that go (`t7025_...`, `t7087_...`, `t7147_station_single_...`, `t7156_...`); `t7147_off_centre_double_draws_on_its_middle` stays in it. Goals: none gets less true. Lines 3 ("A line leaves its track only to run beside lines it would otherwise overlap") gets truer.

## The change

**Sim**
1. `drawn.rs`: `SHARED_MID_FADE_M`, `SharedMidBase`, `SharedMid`, `shared_mid_ctx`, `shared_mid_with`, `base_shared_mid`, `has_end_fade`, `end_meets_multi`, `is_double_crossover`, `at_piece_end`, `end_double`, `double_mid_from` and `line_chainages` go: they call only each other. `tangent` and `stored_at` stay. The doc comment above `SHARED_MID_FADE_M` belongs to `Rail`: put it back there.
2. `wasm/polylines.rs`: `LINE_PT_STRIDE` is 6. `sample_into` loses `targets` and the 7th number; `chainages` serves lines too, also in `mid_chainages` and `frame_chainages`. `pair_end_mid`, `row_pair_targets` and `row_targets` go, and `sample_mid`'s last number. The comment that lists a point's numbers follows.

**App**
3. `railPolylines.ts`: `LINE_PT_STRIDE` is 6, in the same landing (the two are compared at start). `mid` goes from `DrawnLineRow` (`protocolState.ts`), the unpacking, the kept rows and the cut rows; from `networkLines.ts` `windowPoints` and `addAlong` and its callers; from `LanePoints` and `StrokeBuilder.add`.
4. `bandConstants.ts`: the record's two rail offsets go (10 words to 8, 20 bytes to 16), with `a_rail_off`, `RAIL_OFF_RANGE_M`, `writeRailOff`, `readRailOff`, `lineShiftPx` and `LINE_SHIFT_GLSL`. **`across` stays:** wide joints and picks use it, places or not.
5. Readers: `strokeEnd` in `rendererShaders.ts` (`shift` keeps only a drawn double's own two sides), the loop chevrons in `oneWayMarks.ts` (their `a_along`; the track marks use the same attribute for something else, so the attribute stays; `loneW`, `extra`, `u_sel_line`, `u_ease` and `u_place_closed` have no other use in that shader and go, with what sets them), `pick.ts` (`o0`, `o1` and their part of `maxShift`), `drawnJoins.ts` (its `shift`), `strokeLod.ts` `runBreak` (its last line).
   `runBreak`: with the offsets gone, a banded line without places needs no break of its own, so the function ends at the check of its places. That also merges more segments in those first seconds.
6. Dead since landings 1 and 2, no caller left: `railProfile`, `railProfiles`, `railOffAt`, `railFractions` (`networkEdges.ts`) and `railOffsetsM` (`trackStrokes.ts`).
7. `lineSpreadPx`'s fourth argument is 0 at every call: it goes, in the shader too. `lineGrowth` in `strokeWidth.ts` is called by tests only; the shader's own is live for bare track. If the tests can run the shader's text for it, as they do for other functions there, the TypeScript copy goes. If not, it stays, and the report says so.

## Readers of the 7th number (search in tree t7302)

Sim writes it at `wasm/polylines.rs:43-60` and in `sample_mid`; read by `wasm/polylines_tests.rs` and `wasm/tests/answer_tests.rs:341-350`. App unpacks it at `railPolylines.ts:260`; then `railPolylines.ts:327,328,369,376`, `networkLines.ts:426-445,888,890,949,952,983`, `trackStrokes.ts:132-135`, `strokeLod.ts:209`, `pick.ts:180,222,223`, `drawnJoins.ts:90`, `oneWayMarks.ts:85,477`, `rendererShaders.ts:364,531,532`. `LINE_PT_STRIDE` is also read by `bundles.rs`, `places_tests.rs`, `mend_tests.rs`, `clockQueries.ts` and `linePlaces.test.ts`, all by name; `linePlaces.test.ts:64` writes points by hand, so look at it.

## Deletes

All names in steps 1 to 7. Tests that check only the pull: `t7025_rows_send_shared_middle`, `t7087_crossover_row_sends_host_middle`, `t7147_station_single_pulls_to_the_double_it_meets`, `t7156_double_fades_to_zero_at_multi_track_joint`, the three `t7183_*`, the T-7025 block of `strokeWidth.test.ts` and in `bandConstants.test.ts` the rail offset lines and the block that looks for the `lineShiftPx` and `loneW` text in `oneWayMarks.ts` (121-136); its `BAND_STRIDE === 10` becomes 8. **Read each before it goes:** what it says about anything but the pull (where rows start and end, which rows make a pair) moves to the test that owns that. Kept, without their pull asserts: `t7147_off_centre_double_draws_on_its_middle`, `t7147_pushed_apart_double_pairs_only_where_one_stroke_covers` (only its `p[6]` assert goes), `t6565_blueprint_crossover_reads_as_its_split_twin`, `drawnJoins.test.ts`. No fallback stays.

About 900 lines out, 60 in.

## Edit time and worked-out state

Less work: each drawn line point loses a middle and an eased sum, and a message about lines is a seventh smaller. No new scan. State: none.

## Production files

- trainworld/sim/src/track/drawn.rs#SHARED_MID_FADE_M#SharedMidBase#SharedMid#Rail#at_piece_end#line_chainages#end_double#double_mid_from#is_double_crossover#end_meets_multi#has_end_fade#base_shared_mid#shared_mid_ctx#shared_mid_with
- trainworld/sim/src/track/wasm/polylines.rs#LINE_PT_STRIDE#sample_into#mid_chainages#sample_mid#frame_chainages#pair_end_mid#row_pair_targets#line_polylines_by
- trainworld/sim/src/track/wasm/polylines_tests.rs#t7025_rows_send_shared_middle#t7087_crossover_row_sends_host_middle#t7147_off_centre_double_draws_on_its_middle#t7147_pushed_apart_double_pairs_only_where_one_stroke_covers#t7147_station_single_pulls_to_the_double_it_meets#t7156_double_fades_to_zero_at_multi_track_joint#t7183_row_meeting_pair_with_converged_rails_fades_to_zero#t7183_stop_near_joint_rows_meet_on_one_value#t7183_four_track_row_cut_from_pair_pulls_to_pair_at_cut
- trainworld/sim/src/track/wasm/tests/answer_tests.rs#t6565_blueprint_crossover_reads_as_its_split_twin
- trainworld/app/src/workers/railPolylines.ts#*
- trainworld/app/src/workers/protocolState.ts#DrawnLineRow
- trainworld/app/src/workers/linePlaces.test.ts#*
- trainworld/app/src/map/networkLines.ts#windowPoints#addAlong#rowStrokes
- trainworld/app/src/map/networkEdges.ts#railProfile#railProfiles#railOffAt#railFractions
- trainworld/app/src/map/trackStrokes.ts#StrokeBuilder#LanePoints#railOffsetsM
- trainworld/app/src/map/bandConstants.ts#*
- trainworld/app/src/map/bandConstants.test.ts#*
- trainworld/app/src/map/rendererShaders.ts#*
- trainworld/app/src/map/oneWayMarks.ts#*
- trainworld/app/src/map/pick.ts#topSeg
- trainworld/app/src/map/drawnJoins.ts#*
- trainworld/app/src/map/drawnJoins.test.ts#*
- trainworld/app/src/map/strokeLod.ts#runBreak
- trainworld/app/src/map/strokeWidth.ts#lineSpreadPx#lineGrowth
- trainworld/app/src/map/strokeWidth.test.ts#*
- trainworld/docs/track-rules.md
- trainworld/docs/ui-map.md
- trainworld/changelog/next.json

(`changelog/next.json` only if the tool asks for a "none" entry; other callers of `lineSpreadPx` and `addAlong` as the typecheck finds them)

## Checks

- **Step 0 of `T-7302-plan.md`, before and after:** the same saves, views, waits and pictures. After landing 2 the record's layout changes again, so hash each end's place row, across direction and track tangent. Lines with places must be equal: they never had the pull. The points of a row differ where the easing put two extra ones on the same rail: compare places along the row, not bytes. If the point counts make the hashes useless, compare each new point's distance to the old row: under 1 cm.
- **The one real change, once:** Helsinki day 121, Line view, zoom 15, a picture before the places arrive and one after, in both trees, over a double that has a line on one of its tracks. The new first picture has the line on its own rail. Quote the largest shift in px between the tree's two pictures.
- `agent_cargo.py test polylines`, `test places`, `test answer`, then `test --full` (a stride read by a number instead of its name shows up there), `agent_cargo.py wasm`, typecheck, the test files touched, `node trainworld/checks/t4153-net.mjs 1 6 nyc`, `node trainworld/checks/incremental-strokes.mjs`, `track-rules.mjs`, gates.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step above master's; the drawing steps should be lower.
- At the end no reader of a deleted name is left, in docs too. No new test.

**Stop** if a line that has a place moves, or if a deleted function turns out to have a reader that isn't the pull.

VERDICT: simplest
