# T-7369 plan: redraw S, one stored place reaches the drawn stroke

**Call made mid-build, 12-21 15:21 (orchestrator, to t7369):** Good stop: the five differing pairs are the basemap and traffic still loading, not the strokes, so the fault is in how the pictures are taken. New way to prove nothing changes while the switch is off, replacing the zero-tolerance check on whole screenshots. (1) The exact check is on data: the stroke buffers posted to the renderer (every attribute, as bytes) are identical before and after for New York and Warsaw, switch off. That one has zero tolerance. (2) The pictures support it: clock paused, wait.final() reached, basemap layers and landmark icons hidden so only what the game draws is left, each view taken twice on unchanged code first. A view that still differs from itself is left out and named, as long as at least 20 of the 24 remain, Woodside and Times Square Line views included. If fewer remain, stop and report what is still moving. (3) The plan rule that the CPU and the shader read the same place keeps its own check as written. Then implement Redraw S as planned. No new permission is needed for this; the game check budget for the retaken baseline is one more run of about 10 minutes.

**Call made mid-build, 12-21 15:36 (orchestrator, answering t7369's question 1):** Neither: keep the test as planned, in its own file, and add wasm/line_places_tests to UNKEYED in checks/track-rules.mjs, beside wasm/places_tests, which T-7368 added for the same reason this morning. These tests check the drawing data, not a track rule, so no row should name them and docs/track-rules.md stays untouched. Name the UNKEYED line in your report as a change outside your files. Question: "T-7369 gates.mjs rejects the new wasm/line_places_tests.rs test because it has no track-rule row. R37, R38 and E19 already name five Rust tests each, docs/track-rules.md belongs to t7227d, and the approved plan keeps polylines.rs untouched and names a separate test. I recommend retaining the test as planned and an orchestrator gate override for a renderer data contract with no track rule change. Alternative is folding the checks into existing R37 and E19 tests in polylines_tests.rs. Which should I do?"

**Call made mid-build, 12-21 15:41 (orchestrator, to t7369):** The failing test is your own new test in line_places_tests.rs, and its setup asks for construction twice without anything new to build. Fixing your own new test setup so it lays and builds track the way the game does is allowed without asking (trainworld/CLAUDE.md, A failing test); only expected results in existing tests need asking. Fix the fixture, keep what it proves, then finish the outstanding verification: the post-edit stroke digests for both cities equal with the switch off, the enabled save checks, WASM, typecheck, the full Rust suite and gates. Report Code written.

**Call made mid-build, 12-21 16:08 (orchestrator, to t7369):** Review findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t7369-T-7369-code-written-20261221160035365056-neon.md. Check each against the code, fix the real ones and name the others.

**Call made mid-build, 12-21 16:09 (orchestrator, answering t7369's question 1):** Yes to your recommendation: the player toggle decides. Keep the existing lineBands and paint gates ahead of placesOn, and set u_places from c.bandOn > 0, so one value decides both and the toggle turns movement and narrowing off whatever the switch says. With the toggle on, bandOn stays 1 at every zoom as plan step 8 says. Drop the unconditional override. Fix finding 1 too, and check that clicking a line picks it with the switch off and on. Question: "T-7369 review 2 is real: placesOn overrides lineBands and paint. Plan step 8 says bandOn is 1 at every zoom. May I keep the existing lineBands and paint gates ahead of placesOn, and use c.bandOn > 0 for u_places in place of the separate traffic check? I recommend this so the toggle still turns both movement and narrowing off, with 1 at every zoom when enabled. Alternative is keeping the unconditional debug override."

Planned 12-21 against master b7ad42684, from reading only; nothing here was run. Neon's check (notes/T-7369-check.md: pass with fixes) is folded in. Design: notes/T-7302-build-plan.md ("The model", "One owner, and its readers", landing S). Anita 12-21: "we should just start on the rust rebuilt for line drawing, and taht whole chain. lets try it."
App paths are under `trainworld/app/src/`, Rust under `trainworld/sim/src/track/`. Builder: Astra. About 120 minutes (guess). If one run isn't enough, stop after step 4 and go on in the same tree.

## Model
**Invariant: with `?places=1`, both ends of every line stroke name one row of a stored table, and the stroke is drawn where that row says, read by one rule on the CPU and in the shader.** Here every row holds the same place, so what is proven is the path from Rust to the screen. Nothing simpler proves it: a table made in the app would skip the join between Rust's points and the app's strokes, which is the risk.

**The switch** `?places=1`: off everywhere, 8800 too. Read once in `map/linePlace.ts`. The clock worker's own address lacks the page's query, so the page passes it in the `init` message, as `published` is (`game/localExtras.ts#setPublished`, `workers/clockClient.ts:481`, `workers/protocolEdits.ts:416`, `workers/clock.worker.ts#dispatch`).

## A place, settled here (1b and landing 4 must write the same)
22 whole numbers (16 bit), one row per drawn point:
- **Seven moves**, x and y, for keys 13, 14, 15, just before the swap, just after it, 17.2, 18.5. In line widths (the line ramp's px, `u_width.x`) from the point's own track point, along the map's x and y, so the way a stroke runs doesn't matter.
- **Seven widths:** 0 is the line's full width alone, 1 is its place in a bundle (0.8 of a line, minus the gap). Stored so, rather than in line widths, because a double's full width grows with the ground: it stays exact at every zoom, past 18.5 too, and the present width code draws it with one change (step 7).
- **One swap zoom.** The fourth and fifth keys sit half the swap's length (0.2, a constant) either side of it.
- One scale for all 22 (64 over the range of 16 bits; the swap zoom as zooms above 13). Rust sends the stride and scale beside `polyline_strides`, and the app checks them at start as `checkStrides` does, so the two can't differ.
- Zoom is the map's own zoom. Outside 13 and 18.5 the end key holds. Between keys, a straight line.
- **No row** (a bus, a ferry, a rail line the sim can't draw: `networkLines.ts` `pieceStrokes`): drawn on its track at full width.

**The constant place:** 2 line widths east and 1 south at 13, shrinking key by key to nothing at 18.5; width 1 at 13 to 0 at 18.5; swap at 16. So a wrong key, sign or axis shows at once.

## Steps
1. **Rust, `wasm/places.rs` (new):** `line_places_of(ids)` gives one place for each point of `line_polylines_of(ids)`, same lines, same order. It calls `polylines.rs#line_polylines_in` for the points; polylines.rs itself is not edited (the build plan listed it; not needed). Plus the stride and scale.
2. **Worker:** `clockMain.ts#lineLists` asks for the places of the lines it reads; `railPolylines.ts#lineRailsOf` puts them on each row (`DrawnLineRow.places`) a to b, turned round with the points where `dir` is 1. A count that doesn't match the points is an error, not a guess.
3. **Strokes:** `trackStrokes.ts#StrokeBuilder#add` copies the place of each point it keeps into the line's own table, as `bendWriter` does with bends, and each segment end gets its row number. Points under `MIN_SEG_M` that it drops need nothing.
   - **The row number rides where an end's bend start rides today** (`bandConstants.ts` `setStart`, `startOf`, in the end's block), with a mark that says "place". So the gathered draws, the zoomed-out copies and the GPU buffers carry it unchanged, and no vertex attribute is added: the shader uses 15 of the 16 that are guaranteed.
   - **Two kinds of stroke don't use the row's points** (`networkLines.ts` `rowStrokes`): single track split at a station is drawn on its piece's points, so its places are read along the row by share of its length, as `sampleMid` does; a crossover folded into a pair uses its own row's points, which have places.
4. **With the switch on, the old code doesn't run:** in `networkLines.ts#buildLines` no `lineBands`, `ribbonSlots` or `bandPoints`; empty results go to what reads them.
5. **Post:** `strokePost.ts` sends the table as `lines.places` (the build plan's `NetworkBuffers.places`; it sits with the strokes so it moves with them), row numbers shifted per line as bends' are. With the switch on, lines are always posted whole. Patches are 2a's.
6. **GPU:** a texture for the table through `rendererStrokes.ts#keepTexture`, with a new 16-bit whole-number kind. Four spots there assume 1 or 4 bytes a number and need the 2-byte case: the format table, the words per row, the bytes counted, and the padding array.
   - **Its own texture unit** (`rendererShaders.ts` `STROKE_STATION_UNITS`; 4 is free in that list, but check who else binds it and that they bind their own again).
   - **Set and bound with the switch off too.** The shader names the texture whichever way the switch is, and WebGL refuses to draw when a whole-number texture reader shares a unit with another kind, or finds a decimal texture there. So the unit is always set, and a one-texel table is bound when there are no places.
7. **Shader:** `placeAt` in `linePlace.ts`, its GLSL text beside it as `LINE_SHIFT_GLSL` is, joined into `STROKE_VS`. In `main`, with places on, each end's block becomes "narrowed by this much, no slot, no metres, no pull to a double's middle", and the move is added to the two offsets, turned to the screen as `acrossAt` turns an axis. The `lineShiftPx` call stays as it is (`strokeWidth.test.ts` reads that text). A double's own two tracks still open as today.
   - **One change in `strokeEnd`:** where a line's width is worked out, it eases to its lane's width as the ground opens (from about zoom 16.65 in New York). A bundled line must not: the easing is multiplied by 1 minus how bundled the end is (`bandShare`). Without it a width of 1 draws as a lane's width at 17.2 and 18.5.
   - With the switch off this changes nothing: `bandStrength` is 0 before that easing starts (`rendererParts.ts` `bandFold`, `LANE_PART_PX`), so `bandShare` is 0 there. Say so in a test, below.
8. `rendererParts.ts#viewStrokeSetup` is where the switch picks the path. With places on, `bandOn` is 1 at every zoom: today's `bandStrength` fades it out as double track opens, which would undo the stored place. (Today's folding of thin lines into one below about zoom 10 goes with it; landing 3 looks at that zoomed out.) Traffic with the switch on: each line on its track at its riders' width, until landing 4.

With the switch on, trains, clicks, arrows and joins still read the old arrays, so they sit on the track while lines sit beside it. That is 2a's and 2b's work, not a fault here. The constant move is under the 48 px the culling leaves (`CULL_MARGIN_PX`); true reach is 2b's.

## Tests
- `map/linePlace.test.ts` (new): the CPU and the shader text give the same move and width at every key, between keys, inside the swap, and outside 13 and 18.5 (compile the GLSL as `strokeWidth.test.ts` does). Width goes from full to bundled with no step. A stroke run the other way gets the same place on the map. No row: on the track, full width.
- `map/strokeWidth.test.ts`, two new cases: switch off, `bandShare` is 0 wherever the lane easing is above 0, at every tenth of a zoom and at latitudes 0, 41 and 60. Switch on, width 1 is 0.8 of a line minus the gap at 15, 17.2, 18.5 and 20, on single and double track, and width 0 is what a lone line has today.
- `map/bandConstants.test.ts`, a new case: two ends naming rows with different numbers differ, and with the same numbers match, wherever the rows sit. `curveRefs` gives no bends for such an end.
- `map/strokePost.test.ts`, a new case: two lines' tables posted together, each end still finds its own row.
- `wasm/line_places_tests.rs` (new): as many places as points, in the same order, for a plain double, a crossover folded into a pair, and a line on single track.
- **New York, once, from the scratch folder:** every rail stroke end has a row, with counts of ends on Rust's own points, ends read by share, and ends with none; where two strokes of a line meet, the drawn gap at each key is what it is with the switch off.

**Existing tests that change: one.** `map/strokeWidth.test.ts` (besides the new cases): its list of quiet inputs gains the new uniform (off) and `placeAt`, and a new shader line about Traffic or bands gets its `// view:` tag, or a tag's excerpt is brought up to date. No expected number changes, none is loosened. If a number moves, the switch-off path changed: fix the code.

## Checks, and what stops the build
1. **Switch off, no pixel different.** Before the first edit, take 24 pictures from this tree's own Vite: Woodside (-73.9012, 40.7450) and Times Square (-73.9857, 40.7580) on New York, Warsaw East (21.0530, 52.2513) on Warsaw; Line and Traffic; zooms 14, 15, 16, 17. Take them twice to show that two runs of the same code match; hide trains and the page's panels, as `L0/shots.mjs` does. After the last edit, take them again and compare every pixel.
   - A difference is a fault in the new code. Fix it; never add a tolerance.
2. **Switch on, New York:** Woodside at 13, 15, 16 and 18.5. At 18.5 the lines are on their tracks; further out they sit east and south by the amounts above, with no loose ends.
3. **Stop** if over 1 in 100 rail stroke ends has no place, or can be given one only by nearest distance: then Rust's points and the app's strokes don't line up as the design needs. Write in notes/T-7369.md which strokes and why, and report. Don't match by distance.
4. No timing here. With the switch on, the rows are read twice; landing 3 removes that. With it off, no new call is made.

Scratch: `artifacts/trainworld/scratch/t7369/`, from `artifacts/trainworld/scratch/t7302-landing0/shots.mjs` (L0; its address changes to this tree's Vite, never 8800).

Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `... agent_cargo.py test places`, `... agent_cargo.py wasm` (before the app's typecheck), `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/map/linePlace.test.ts` (and `strokePost`, `strokeWidth`, `drawnJoins`, `bandConstants`, `networkEval`), `node trainworld/checks/gates.mjs --change feature`.

## Fixtures
- New York: `trainworld/T-007-real-nyc.save`. Warsaw: `C:/Users/anita/Downloads/trainsworld-trainsworld-warsaw-day-356-day-382.save`.
- Asia day 568 (`artifacts/trainworld/perfbench/saves/asianita-day568-converted.save`): load once with the switch on; every row number is found and nothing errors. No pictures.

## Readers of what this shares
Owner of the table: Rust. Owner of reading it: `linePlace.ts#placeAt`. (`ribbonSlots.ts` has a `placeAt` of its own, which goes in landing 6.) The end's block, whose bend start gets a second meaning, is read here (with the switch off nothing in it changes):
| Reader | Where | With places on |
|---|---|---|
| Shader | rendererShaders.ts:467-468 (`bandEnd`), 535-536 | not called |
| Posting | strokePost.ts:71 (`copyBands`) | shifts the row number |
| Gathered draws, copying into zoomed-out sets | strokeGather.ts:8-20, 146; strokeLod.ts:263, 307 | carried unread |
| Whether two ends are alike (`sameEnd`, through `sameBands`, `bandDiffers`) | bandConstants.ts:355-386; called at strokeLod.ts:151, 186, networkEval.ts:116, networkLines.ts:751 | compares the two rows' numbers. Unchanged it would call every two such ends alike. The callers pass the table in use, bends or places. How far merging may stray is 2a's |
| Patch check | networkEval.ts:114 (skips `bends`) | skips `places` too; the ends' comparison covers it |
| Culling, picking | renderer.ts:256, pick.ts:174 (`bandBounds`) | must read as no bends, not as a broken number |
| Joins | drawnJoins.ts:76 | same; 2a moves it |
| Trains, chevrons | bandConstants.ts:285-298 (`curveRefs`; oneWayMarks.ts:611 calls it with or without bends), 570-607 (`sampleOnStroke`) | `curveRefs` writes no bends for a place's end; 2b moves them |
| Edits shown ahead | lineAhead.ts:76, 212, 237 | same; 2b |

## Deletes, state, edit time
- **Deletes:** none here; landing 6 deletes the old drawing, the bends and the switch.
- **Derived state:** the table, made with each line's strokes and dropped with them, never saved.
- **Edit time:** switch off, none. Switch on, lines posted whole per edit until 2a; nobody has it on.
- **Track rules:** none added or removed. **Goals:** none made less true. Lines 3 is being reworded by Anita and is not a stop.

## Running beside T-7368
Yes, both at once. Shared: one `mod` line each in `wasm.rs`, and docs/code-map.md. Whoever lands second rebases. T-7368 and T-7379 own the folder `places/` and `wasm/places_tests.rs`; this task owns `wasm/places.rs`.

## Production files
- Rust: `trainworld/sim/src/track/wasm/places.rs#*` (new), `trainworld/sim/src/track/wasm/line_places_tests.rs#*` (new), `trainworld/sim/src/track/wasm.rs#use` (module list)
- Worker: `trainworld/app/src/workers/clockMain.ts#lineLists`, `trainworld/app/src/workers/railPolylines.ts#lineRailsOf`, `trainworld/app/src/workers/protocolState.ts#DrawnLineRow`, `trainworld/app/src/workers/protocolEdits.ts#ToClock`, `trainworld/app/src/workers/clockClient.ts`, `trainworld/app/src/workers/clock.worker.ts#dispatch`
- Map: `trainworld/app/src/map/linePlace.ts#*` (new), `trainworld/app/src/map/bandConstants.ts#copyBands#setStart#startOf#visitBends#sameEnd#sameBands#bandDiffers#curveRefs`, `trainworld/app/src/map/trackStrokes.ts#StrokeBuilder#add#pack#finish`, `trainworld/app/src/map/networkLines.ts#buildLines#sameStroke`, `trainworld/app/src/map/networkEval.ts#checkMergedStrokes`, `trainworld/app/src/map/strokeLod.ts` (the two `bandDiffers` calls), `trainworld/app/src/map/strokePost.ts#lay#put#post`, `trainworld/app/src/map/networkTypes.ts#Strokes`
- Drawing: `trainworld/app/src/map/rendererShaders.ts#STROKE_VS#STROKE_STATION_UNITS`, `trainworld/app/src/map/rendererStrokes.ts#keepTexture#strokeBends`, `trainworld/app/src/map/rendererParts.ts#viewStrokeSetup#StrokeVao`, `trainworld/app/src/map/rendererDraw.ts#strokeUniforms#strokeDraws`, `trainworld/app/src/map/renderer.ts` (where `strokeBends` is called)
- Tests, docs: `trainworld/app/src/map/linePlace.test.ts#*` (new), `trainworld/app/src/map/strokePost.test.ts`, `trainworld/app/src/map/strokeWidth.test.ts`, `trainworld/app/src/map/bandConstants.test.ts`, `trainworld/docs/code-map.md`

## What the player will see
Nothing: the switch is off for everyone. No text, no changelog item. **Not asked for:** nothing.

VERDICT: simplest
