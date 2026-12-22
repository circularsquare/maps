# T-7374 plan: Traffic draws from the same bundles as Line view

**After the review of landing A (orchestrator, 12-22):** both findings are fixed as asked: values held at the limit of 32 are counted over the finished table and give one console warning per layout, and a restart clears the drawn rows, so the second set of places goes with them. Overlap at joins with riders' widths (up to 30 px on New York) is accepted for landing A only; T-7461 and T-7433 handle it (notes/T-7433-plan.md).

**Call made while landing A was built, 12-22 (orchestrator); it wins over the text below.**
- "Neighbours' edges touch at every key and between keys" holds up to the bundle's opening zoom. Past it lines never overlap, and the gap between two that are still pushed is at most what blending the two stored keys (17.2 and 18.5) gives: at most 2.8 px on tracks 4 m apart. No extra stored zoom, since that would widen Line view's row too. Judge the gap by eye in landing B (T-7433).
- Widths go to Rust as one number per packed row, with no stretch column, and `looks` is no field of its own: the stroke's band says how many rows a point has.
- After the review (finding 1): the cause is `strays` in bundle.rs, which gives a line the metres of the nearest spine point, so its place stands still and then jumps (it stalls, it never goes back). T-7375 fixes it and lands first. Then this tree rebases, drops the check's exception for places standing still, and runs its Traffic case once: turns against the drawn length in both views, no step back in either.
- Where a line joins or leaves a bundle, over no more than the length of its own move, two lines may overlap by up to 4 px (measured 3.4 at worst, where today's Traffic hides 5.5). Accepted for landing A only. For T-7433: end the move before the join instead of halfway through it, if the code says that clears it.
- Gaps are read square to the lines (accepted in review).
- For landing B, from the review: a line's width jumps at a station while its place eases over a distance on both sides, so there can be a short overlap on the wide side; and with Traffic's places loaded Line view keeps a few other in-between points (within 0.1 px).
- For landing B: a failed pass leaves `placeFigures` as it was, so nothing may wait on it; a load clears the widths, so they are sent again.

**Fixes from its check, 12-22 (notes/T-7374-check.md), these win over the text below**
- Landing A is T-7374, after T-7373 and T-7428. Landing B is T-7433, after T-7374, T-7425 and T-7427. T-7376 waits on B.
- B: GPU-drawn trains also read the places (`rendererShaders.ts#TRAIN_VS`, `rendererDraw.ts#trainsPass`), so they take the look too, or trains sit on Line's places in Traffic. `oneWayMarks.ts` (T-7425) keeps the same `placeAt`.
- B: in `viewStrokeSetup` the condition becomes `traffic && !placesOn && !flags.hasTrafficBands`; only deleting `placesOn` would leave no place in Traffic. `strokeWidth.test.ts` tests `hasTrafficBands: false`. A new `trafficWidths` branch in `rendererDraw.ts` ends with `// view: <key>`.
- A also touches `clockFollowUpOrder.ts` (`CLOCK_MSG_CLASS`), `clockPost.ts` and `networkEval.ts`; B also `clockClient.ts`.
- `trafficHold.test.ts` points at `docs/ui-demand-views.md "Line width by riders"`. `linePlaces.test.ts` is in `src/workers/`.
- Neighbouring bundles overlapping in Traffic: landing A measures it on Midtown, and T-7375 takes it if it is worse than today's Traffic.
- The question about the purpose filter goes to Anita before B starts, not before A.

Written 12-22 from master, tree t7421 and the plans of the tasks before it. Nothing was run. App paths are under `trainworld/app/src/`, Rust under `trainworld/sim/src/track/`, unless whole.

## Know first
- **One question for Anita before landing B. Landing A doesn't wait on it.** Switching the purpose filter, or the kind of day changing, gives lines new widths, and those need a new layout.
  - Her yes covers only the first opening: "new drawing staying in line view when you switch to traffic: yeah".
  - `Ask Anita:` when you change the purpose filter in Traffic, may the lines keep their old widths until the new layout is ready, then change once? About 3 s on New York (guess). Today they change at once. The other way is new widths at once, overlapping until the layout arrives. I'd wait and change once.
- **Two differences from T-7302-build-plan.md "Traffic":**
  - Bundles, order and opening zoom are Line's. The build plan made Traffic's own from rounded widths.
  - Widths hold too while trips calculate. The build plan let them change inside their slots.
- **One difference from the brief:** widths don't change by hour. `stretchDay` sums the whole day. They change with new trips, the kind of day and the purpose filter.
- **Goals:** no new refusal or rollback.
  - L3 gets truer than Traffic today. Gap left: two neighbouring bundles can still overlap in Traffic (numbers below). No task holds that gap.
  - Performance 1, "The wait after an edit grows with what the edit touches, not with the size of the save", stays unmet with the switch on until T-7399. This adds one more background pass per final trips once Traffic has been opened.
- **Two landings, about 150 min together.** A is T-7374. B is a new task, "Redraw 4b, Traffic view draws from its places" {after:T-7374 and T-7425 and T-7427}. A needs only T-7373 and T-7428. T-7376 then waits on B.

## Settled first
**Do widths take part in bundling? No.** Measured at Times Square: one line a tenth of a line width wider changes the members of 2 to 4 of 24 bundles and the opening zoom of 2 to 4, and moves lines up to 39 px at zoom 16.

**Can Traffic use Line's places as they are? No.** The five busiest lines at Times Square need 10.2 line widths, about 87 px at zoom 15. Line's five slots give 34 px, so more than half would be hidden. Capping widths at the slot would make every busy trunk look the same.

**Is a second table needed? No: the same table with a second set of places in each row.** Points, rows, posting and patching stay shared.

**What still overlaps:**
- Inside one bundle: nothing, since slots add up to the widths drawn.
- Between bundles: at zoom 14 in Midtown, 7th Avenue, Broadway and 6th have middles 27 and 46 px apart and need 66 and 64 px. If Line keeps them apart, they overlap by about 39 and 18 px.
- For scale, lines covered within 9 km of Midtown (mock-up):

| Zoom | Traffic today | Traffic with its own bundles |
|---|---|---|
| 14 | 252 km | 41 km |
| 15 | 223 km | 24 km |
| 16 | 265 km | 34 km |

- Line's bundles with riders' slots was never measured. Landing A measures it.

## Simplest model and invariant
**Invariant: one pass gives every line one bundle, order and opening zoom, and two sets of places: equal slots for Line, riders' slots for Traffic. Traffic draws the widths of the very figures its places were made from.**
- Each set of figures the page sends has a number. The pass returns it with the places, and the page draws those figures until a network with a newer number arrives. So widths and places change in the same frame.
- A pass covers every line, so one number and one row size hold for the whole network.
- **Why nothing simpler works:** Line's slots hide busy lines. A fixed slot as wide as a line's busiest stretch spreads thin outer stretches far off their tracks.
- **Track rules:** 0 rows added, 0 removed. R39's rewording is T-7302's.

## How Traffic draws today
- **Switch off:** `trafficBands.ts` uses Line's old ribbons with riders' slots. Players keep this until T-7302.
- **`?places=1`:** `viewStrokeSetup` turns places off in Traffic, so each line sits on its own track at riders' width, on top of the others.

## Relied on from earlier tasks
- **T-7421:** `Widths`, `line_places`, final `placeAt`.
- **T-7428:** one order at every zoom.
- **T-7373:** `askPlaces`, `placedRails`, `takePlaces`, and its rule for which pass is accepted.
- **T-7372:** `renderer.place`, `trainLook`, `placeReach`.
- **T-7425:** clicks, arrows, culling and lines shown ahead read `renderer.place`.
- **T-7427:** `placeZoom` for the line size setting.

## Landing A (T-7374): the pass makes both
1. **`places/mod.rs`, `wasm/bundles.rs`:** `line_places` takes optional riders' widths, by line and stretch, in line widths. `PolylineLayout` gains the stretch column. Bundles, orders and opening zooms never see them.
2. **`places/slots.rs`:** a slot's middle is the sum of the widths before it plus half its own. With equal widths that is today's `slot_px`. `OwnLook::places_px` spaces neighbours by half of each width. `opening_zooms` keeps Line's widths.
3. **`places/table.rs`:**
   - With riders' widths a row is 44 numbers: Line's 22, then Traffic's.
   - A stretch where any member's width changes is eased like any other jump.
   - `keep_bends` keeps a point if either half bends there.
   - `word` counts values past its limit of 32 line widths.
4. **`map/linePlace.ts`:** a table carries `looks` (1 or 2), and `placeAt`, `placeKeys` and the shader take which one. `placeLodError` checks all of them, so zoomed-out copies are right in both views.
5. **`workers/linePlaces.ts`:**
   - Keeps the last figures received and passes them on. The figure number comes back with the places.
   - A line whose stretch count doesn't match counts as having no riders. The page's next message replaces that pass.
   - A load clears the figures.
6. **`workers/protocolEdits.ts`, `clock.worker.ts`:** one new message, `trafficWidths`: figure number, widths by line. It starts a pass. Nothing sends it until B.
7. **Posting:** `looks` and the figure number go with the network. A change of `looks` posts the whole table, as outgrowing its room does.

## Landing B: the page draws it
1. **`map/demandViews.ts#rebuild`**, with the switch on:
   - Holds the figures being drawn: the demand view, the purpose and the busiest stretch, taken only when `demandUpdating` is false.
   - From the first opening of Traffic until the next load, sends widths when the figures change, or when an edit changes a line's stops (its riders are carried over, as today).
   - With trips off or failed, it sends no riders, so lines get today's plain Traffic width.
2. **First opening:** `lineLoad` stays off until the network has a figure number. With no rail lines there is nothing to wait for. Buses change at the same moment.
3. **`map/demandLayers.ts#buildLayers`:** with the switch on, fills widths from the held figures and doesn't call `trafficBands`.
4. **`map/rendererParts.ts#viewStrokeSetup`, `renderer.ts#place`, `rendererDraw.ts`:** Traffic uses places, second look, same texture unit. T-7372 counted 16 of 16 vertex textures, so none may be added.
5. **`map/rendererShaders.ts#STROKE_VS`:** in Traffic the stored share only turns on the 1 px gap. Width is the riders' width. Station boxes narrow lines as now.
6. **`map/pick.ts#topSeg`:** picks its width scale by `trafficWidths`. `trafficBands` is null with the switch on, so clicks would use Line's scale.

## Readers, from a search
Paths are in `map/` unless given. Rows marked t7421 use that tree's line numbers.

| Thing | Readers | Owner |
|---|---|---|
| Row size (t7421) | bandConstants.ts:408; linePlace.ts:8, 15, 21, 28, 51, 78; networkLines.ts:1184; strokePost.ts:80; trackStrokes.ts:148-154; workers/railPolylines.ts:210-216; clock.worker.ts:293 | linePlace.ts |
| `placeAt`, `placeKeys`, `placeLodError` (t7421) | rendererShaders.ts:478-479; drawnJoins.ts:87, 144; strokeLod.ts:171 | linePlace.ts |
| `places` on strokes (t7421) | drawnJoins.ts:81-87, 143; networkEval.ts:114-116; networkLines.ts:759, 1184, 1281; renderer.ts:746; rendererStrokes.ts:133-141; strokeLod.ts:145-193, 249, 284; strokePost.ts:102, 243 | `lineRailsOf` |
| `line_places` | wasm/bundles.rs:45; T-7373's worker | bundles.rs |
| `slot_px` (t7421) | slots.rs:20, 116, 351, 384; table.rs:456, 502 | slots.rs |
| `trafficBands` | demandLayers.ts:271, 288, 299; renderer.ts:245-261, 612-615; rendererParts.ts:327; rendererTrains.ts:138, 209; rendererDraw.ts:180; pick.ts:211-212; checks/t4153-net.mjs:789, 823, 838-847 | demandLayers.ts |
| `trafficWidths` | renderer.ts:354, 610; rendererDraw.ts:176, 249; checks/t2222-band-sweep.mjs:32 | renderer.ts `setLayers` |
| `viewStrokeSetup` | rendererDraw.ts:177; strokeWidth.test.ts:150-162, 912, 969 | rendererParts.ts |
| `buildLayers`, `busWidths` | demandViews.ts:84, 86; checks/station-geometry.mjs:15, 18 | demandLayers.ts |

## Deletes
- **B:** the Traffic exception in `viewStrokeSetup`, and "null in Traffic" in `renderer.place` and `trainLook`.
- **T-7302, when the switch goes on:** `trafficBands.ts` (245 lines), `lastTraffic` and its patching in `buildLayers`, `trafficReach`, the sideways part of `a_wmul`, `FIXED_PITCH`, and t4153's Traffic check.
- Saves hold none of this, so none convert.

## What the player will see
Nothing with the switch off. With `?places=1`:

**First time in Traffic:** the map stays in Line view until Traffic is ready, then changes once. I guess 3 to 5 s on New York and up to about 10 s on her Asia save. If trips have never been calculated, it waits for them. After that, switching views is instant, and no line changes bundle or order. Lines get wider or thinner, and their neighbours make room.

**While trips calculate:** nothing moves or changes width. When they finish, widths and places change together, once.

**Right after an edit:** the changed line draws on its own track at its old riders' width, over its neighbours, until the layout arrives. The others stay put. On a small save, a line with new stops can be out of place for a moment.

**Other views:** speed, height, profit, direction and reach draw no line bundles, as now. Focusing a line only pales the rest. While you edit stops, the map shows Line view's plain widths, as now.

No new text and no changelog item.

## Not asked for
- Should neighbouring avenues that overlap in Traffic merge into one band? That needs Traffic's own bundles, and lines would then change bundle when you switch views. I'd leave it.

## Edit time, memory, derived state
- **Edits:** no work on the page beyond today's, minus `trafficBands`. Nothing is laid out per preview.
- **Pass time:** the second look adds at most about 0.9 s on New York and 3.3 s on Asia, from T-7398's timings of the same steps. It runs in the background worker, and only after Traffic has been opened.
- **Memory once Traffic is opened (guess):** about 18 MB more in the clock on New York and 42 MB on Asia, plus the page's and graphics card's copies. She was told about 12 MB, so report the measured figure. Never opened: 0.
- **Derived state:** the second look, in the same row as the first; the last figures in the clock; the held figures on the page. The figure number ties them.

## Tests and done command
**A, Rust, `wasm/places_tests.rs`** (fixtures there: `pack_rows`, `curve_with_a_line_joining`, `widths_for`). Must show:
- In a bundle with unequal riders, neighbours' edges touch at every key and between keys.
- Any riders' widths leave Line's places, bundles, orders and opening zooms the same.
- With equal riders at the slot width, both looks match.
- A width change at a station moves neighbours without a step.
- A lone line has no Traffic move.

**A, real saves, run with `--ignored --nocapture`,** New York and Asia. Report km covered at 14, 15 and 16, and values past the limit.
- **Stop** if any value passes the limit.
- **Stop** if New York's covered km at riders' widths isn't lower with riders' slots than with Line's slots in the same run.
- The saves hold no riders, so the test uses made-up widths from 0.33 to 4.3 line widths, varied by line and stretch. Say so in the report.

**A, app:** `linePlace.test.ts` (shader and CPU agree on both looks), `strokePost.test.ts` (going from one look to two keeps every row), `linePlaces.test.ts` (figures return with their number; a newer message replaces a running pass).

**B, new `trafficHold.test.ts`,** its first comment naming `docs/ui-demand-views.md`. Must show:
- Nothing is sent before Traffic is opened, or while trips are calculating.
- Drawn widths change only when a network with the new number arrives.
- No rail lines means no wait.

**B, `crossoverPick.test.ts`:** a click at a wide line's edge picks it, with places on.

**Expected result changed, approved here:** strokeWidth.test.ts:158 says Traffic's setup is 0 with places on. It becomes the same as Line's.

If a fixture doesn't reproduce in 2 runs, stop and report the shape needed.

**Commands**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test places`, then `test`, then `wasm`
- `npm run test:ts --prefix trainworld/app -- src/map/<name>.test.ts`, plus `bandConstants`, `drawnJoins`, `strokeWidth`
- `npm run check --prefix trainworld/app`
- Done: `node trainworld/checks/gates.mjs --change feature`

**Budget.** A: "Trip figures, sim", Rust tests, no game run. B: "App logic", one game run on `T-007-real-nyc.save`, Cores on Auto:
1. Switch off: Line and Traffic pictures at Woodside and Times Square match master's in the same run (method: notes/T-7371.md).
2. `?places=1&patch=check&invariants=1`: open Traffic, then pictures at 14 to 18 every 0.5. Edit a line and take pictures before trips finish and after. Only the edited line's own redraw may come before the final trips.
3. Report the seconds of the first opening, and memory before and after it.

No tests were run on master for this plan, so compare any failure with master first. The full suite with the switch on is T-7376. I didn't check the commands against `worker_allowlist.py` beyond their forms.

## Production files
**A**
- `trainworld/sim/src/track/places/mod.rs#place_lines#lay_out`
- `trainworld/sim/src/track/places/near.rs#PolylineLayout`
- `trainworld/sim/src/track/places/slots.rs#slot_px#places_px`
- `trainworld/sim/src/track/places/table.rs#to_slot#push_at#moves#places#row#keep_bends#write#write_stroke#write_drawn#word`
- `trainworld/sim/src/track/wasm/bundles.rs#line_places`
- `trainworld/sim/src/track/wasm/places_tests.rs`
- `trainworld/app/src/map/linePlace.ts#placeAt#placeKeys#placeLodError#placeReach#PLACE_GLSL`
- `trainworld/app/src/map/bandConstants.ts#sameBands`
- `trainworld/app/src/map/networkTypes.ts#Strokes`
- `trainworld/app/src/map/networkLines.ts#buildLines`
- `trainworld/app/src/map/trackStrokes.ts`
- `trainworld/app/src/map/strokePost.ts`
- `trainworld/app/src/map/strokeLod.ts#simplified#runBreak`
- `trainworld/app/src/map/drawnJoins.ts#drawnJoinBreaks`
- `trainworld/app/src/workers/railPolylines.ts#lineRailsOf`
- `trainworld/app/src/workers/linePlaces.ts#askPlaces#placedRails`
- `trainworld/app/src/workers/linePlaces.worker.ts`
- `trainworld/app/src/workers/clockMain.ts#takePlaces`
- `trainworld/app/src/workers/clock.worker.ts#dispatch`
- `trainworld/app/src/workers/protocolEdits.ts#ToClock`

**B**
- `trainworld/app/src/map/demandViews.ts#startDemandViews`
- `trainworld/app/src/map/trafficHold.ts#*` (new: held figures and what to send)
- `trainworld/app/src/map/trafficHold.test.ts#*` (new)
- `trainworld/app/src/map/demandLayers.ts#buildLayers#busWidths`
- `trainworld/app/src/map/rendererParts.ts#viewStrokeSetup`
- `trainworld/app/src/map/renderer.ts#place#trainLook#setLayers`
- `trainworld/app/src/map/rendererDraw.ts#strokeUniforms#strokesPass`
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS`
- `trainworld/app/src/map/pick.ts#topSeg`
- `trainworld/app/src/map/strokeWidth.test.ts`
- `trainworld/docs/ui-map.md` (the Traffic paragraph)

## Estimate
- **A about 80 min, B about 70 min, Claude Opus.**
- Similar: T-7369 (+264 lines) took 99 min from launch to landing, T-7371 (+119) 47 min, T-7370 (+1,134) 2 h 42. A is about 350 lines and B about 200 (guess).
- If A passes 90 min, land the Rust half first. It changes nothing in the game.

VERDICT: simplest
