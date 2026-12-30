# T-4248 landing 2: ferries over 180 degrees, and distances over it

**Call made mid-build, 12-30 16:21 (orchestrator, to t4248c):** Opus's review of T-4248 landing 2: C:\Users\anita\projects\maps\artifacts\trainworld\review\t4248c-T-4248-code-written-20261230154159274398-opus.md (FIX 1, 2). Check both in the code first, then mend both. 1: game/northUp.ts drawnReversed and leftToRightReversed take the longitude step with lonGap; add the check to over180.test.ts that a ferry's port order at 180 equals the order at longitude 0, both ways round. 2: map/trainEval.ts lineAt, its shader twin and the block boxes in map/trainCull.ts take the x step the short way (eastStep); add the check that lineAt halfway over 180 under a plain anchor stays within one sample step of an end. The shader change must cost nothing you can measure for boats and trains elsewhere, say how you know. Then the checks landing.md asks for: the Rust filters of your own tests, compile check, WASM, typecheck, app tests, gates, vite-config, edit-work typical. Then one game run: a ferry over 180 (Taveuni to Lau, say) built and running, seen close up at 180 and in a view of another place at that latitude or the world view, the boat staying on its line, its port list in the right order. The tree is rebased onto d5e1f3ffb and its gates pass: don't rebase. No full Rust suite, the landing runs it, and leave the level file as it is: its number settles at the landing. The task stays open for landing 3, so end with Fate: left: landing 3, the schematic. List every text a player sees that you use in a new place. Claim cores with --min 2.

**Call made mid-build, 12-30 16:22 (orchestrator, answering t4248c's question 1):** The other option: keep one wide box for the few blocks that cross 180 degrees and only wrap the bend interpolation. A box that is too wide only means such a block is always drawn and always tried when picking, which is right, just a little more work; no second box. Say in a comment why it is wide. One test: a block across the line is never culled at either edge, and picking finds a train on both sides. Branchless x wrapping in the shader with the same fetch and draw counts is fine, no timed benchmark. Question: "T-4248 FIX 2: trainCull.buildBlocks bounds both raw sample endpoints as well as bends. Wrapping just bend interpolation as named leaves one block spanning the world. Wrapping all its x values into one small box can cull the other edge wrongly in TrainIndex and pick.markNearBlocks. I would keep a second small box only for a split block and check both for culling and picking. Other option keep one conservative wide box for those rare blocks and just wrap bend interpolation. Which shape? For shader cost I plan branchless x wrapping with unchanged fetch and draw counts, no timed benchmark per brie"

**Call made mid-build, 12-30 16:52 (orchestrator, answering t4248c's question 2):** Yes: the count is the landing's. Go on with held-saves and the game here. Question: "T-4248: node trainworld/checks/edit-work.mjs t4248c --saves typical exited 1 because master changed trainworld/sim/src/track/daily.rs after d5e1f3ffb. It requires rebase and rebuild first. The resume says do not rebase. I would leave this count to landing and proceed with held-saves and the game here. Do you agree or want the tree resumed after your rebase?"

**Call made mid-build, 12-30 16:58 (orchestrator, answering t4248c's question 3):** Yes, repeat it with the whole-world view first and the same asserts. Then also take the view a player has: from a normal city at a close zoom, pan over to Taveuni, and see the ferry move and be clickable on both sides of the line. Question: "T-4248 game setup: the Taveuni to Qamea ferry built and ran, 32950.545 m and ports in that order. My probe expected a plain anchor at longitude 0 zoom 5 before testing the crossing midpoint, but the NY round anchor still held that view by design, so setup found no sample discontinuity and stopped before the GPU check. I propose repeating once under A failing test with a whole-world view first to force a plain anchor and the same asserts. OK?"

Landing 1, the map, is on master (6a1cddf4c). This plan replaces plan 4's outline of landing 2. The old commits (L4 `e12e1d1bd`,
L5 `c952c74ae`) are read with `git show` only; carry a hunk by hand, never `git apply`, and never enter `.tw-trees/t4248`.

**Split.** The schematic is landing 3 (last section). This landing is the sim, the map, the ferry tool and distances.

**Differs from plan 4:** ferry points are stored at their own longitudes instead of running on past 180. That removes `run_on`,
`home_berth`, the wrapping of port answers, the conversion of old saves and `SHORT_WAY_LEVEL`.

## The model
**Every stored place, a ferry's points and berths included, keeps its own longitude, -180 to 180. A step between two neighbours is
always the short way round, by one helper:** `frame::wrap_dx` in the sim, `worldStep` (world metres), `lonGap` (degrees) and
`eastStep` (local units) in the app. All four exist on master; the work is to use them where a step is still a plain subtraction.

Nothing simpler works: with the plain subtraction a 10 km crossing is 40,000 km. Storing points that run on needs every reader of
a place to bring it home again, which is what L4 spent most of its lines on.

Track rules: 0 rows added, 0 removed. Goals: no new refusal. Trip figures: only a ferry with a leg over 180 changes.

## Who plays there
From general knowledge, not looked up. There are no zones there yet (T-8241), so riders are few or none until then.
- **Fiji:** 180 runs through Taveuni and Rabi. Suva or Taveuni to the Lau islands crosses it.
- **Chukotka:** Anadyr to Egvekinot or Provideniya.
- **Aleutians:** Adak to Attu.
- **Anywhere:** a long ocean ferry, Yokohama to Seattle. This is the likeliest one to be met.

## What the player will see
- A ferry, its ports and waypoints go over 180 the short way: the line while drawing, the finished line, boats, hover and arrows.
- Its length, price, run time, boats needed and distance fare are those of the same crossing anywhere else.
- Zoomed out to the whole world, the line leaves at one edge and comes back at the other. Today it is a stripe across the map.
- Locating a ferry line over 180 fits the crossing, not the world.
- A trip's line on a wide flat view past 180 is drawn whole (the review finding of landing 1).
- Track over 180 is still refused, with the right words: "Track cannot go within 5 degrees of a pole or across the 180th
  meridian." in place of "Too far for one piece of track..." when the piece is short. Reused string, list it.
- Buses over 180 are still refused with "Too far between points. Add one on the way.": `map/busRoads.ts` counts tiles from raw
  columns, independent of the distances changed here. Leave it.

## What changes: sim (`trainworld/sim/src/`)
1. `track/ferry.rs` `ground_cum`, `ground_m`: x steps through `wrap_dx`. Length, run times, speed limits, price, the berth check and
   the shortest-route check all read these two.
2. `track/bus.rs` `at_road` (the free function, shared by buses and boats): interpolate along `wrap_dx`, answer through `canon_x`.
   Any step under half the world must stay the same to the bit: keep the present expression's order.
3. `track/wasm/ferry.rs` `route_from`, `add_port`, `preview_port`: x through `canon_x`. Exactly 180 must become -180, or
   the world's half-open range refuses it. `net/edit.rs` already does this for landing nodes.
4. `track/wasm/lines.rs` `route_stop_ways`: the heading's x difference through `wrap_dx`, for one-way loops.
5. `sim/save-levels/T-4248-ferries.level` (new, one line as in L4): the same bytes now mean the short way. No version number to edit.
   No conversion: routes drawn by the tool have a point at least every 50 km, so no saved leg spans half the world.

Already right, don't touch: the ride length behind distance fares (`demand/kernel/subzones.rs` `LineSlots::new` steps through
`Plane::step`, T-8368), departure bearings in `wasm/service.rs`, passages in `net/costs.rs`, `save/frame.rs`.

## What changes: app (`trainworld/app/src/`)
1. **Distances.** `game/frame.ts` `metresBetween` through `lonGap`; `game/coords.ts` `groundDist` through `worldStep`. Add `lonHome`
   (a longitude into -180 to 180) to `frame.ts`, from L4.
2. **Track's refusal.** `map/trackDraw.ts` `tooFar` leaned on the long distance: it must also be true when the piece goes over
   180 (the plain difference of longitudes is over 180). `map/toolParts.ts` `tooFarText` is told which case it is: over 500 km the
   short way keeps today's words, else `issues.outsideWorld`. Callers in the table.
3. **Router.** `ferry/route.ts` `buildRaster`: each tile at its own column under a box past 180 (L4's hunk), and `runOn` (new, from
   L4) for a line's points. `ferry/ferryWater.ts` `line` sends points running on and brings the answer home; `port` brings its
   landing and berth home. Only the router's own work runs on, nothing stored does.
4. **Drawn line.** `map/geo.ts` gets `tornAt` and `westEdge` from L4 (`eastStep` is already there). `map/busLayer.ts` `local`: a
   ferry leg over the edge of the world as held is two pieces, counted in the buffer size, and no arrow is put on the jump. Under a
   round anchor `runToLocal` already runs on and nothing is cut. Buses are not cut.
5. `map/busWay.ts` `twoWayIntervals`: x differences through `eastStep`, else a one-way ferry loop over 180 finds false two-way
   stretches. Not in L4; found while planning. Its lengths must still match `local`'s along the line.
6. `map/ferryDraw.ts`, the `path` helper and the dashed lines to the pointer: the same cut with `tornAt` (L4's hunk).
7. `workers/clockMain.ts` `bendsOf`: both x differences through `eastStep`. `drawnLine` (the save picture): run the line on, or it is a
   stripe across the picture.
8. `game/regionRules.ts` `busKmByRegion`: the middle of a leg over 180 through `lonNear` and `lonHome`. Today it averages to
   longitude 0, so an Aleutian ferry's km can be counted in England.
9. `ui/inspector/BusInspector.tsx` `along`: `worldStep` on its x differences, so the ports list keeps its order.
10. **Camera.** `ui/locate.ts`: one `boxOf` (new) for its five plain boxes: the plain box, or the one with western longitudes moved up
    by 360 if that is narrower; the plain one on a tie. L5's `alongLine` and `fromCut` are not on master and not needed.
11. **Trip line** (review finding: `t4248b-T-4248-final-20261230144310987493-opus.md`). `map/overlay.ts` `mercRunToScreen` picks the
    world copy from the first point, so a trip that starts almost opposite the view can lie wholly outside it. It must take
    the whole run, start at the point nearest the middle of the view and step outward both ways, the short way. Both users pass
    their whole run: `map/tripView.ts` `screenPath`, `map/busStops.ts` `routeAt`. The reviewer's example: London to Tokyo without a
    route, flat map centred on 175 W, zoom about 3.8, 1920 px wide.

## Readers
Pasted from grep on master, 2026-12-30.

| Shared thing (owner) | Readers |
|---|---|
| `ground_cum`, `ground_m` (`track/ferry.rs`) | ferry.rs:160, 175, 204, 245, 289; net/store.rs:738; wasm/ferry.rs:132 |
| `at_road` (`track/bus.rs`) | boats: service.rs:1716. Buses, same to the bit: bus.rs:535, 1561-1563, 1576; bus/lanes.rs:77; wasm/bus.rs:487, 583, 603 |
| `metresBetween` (`game/frame.ts`), game and ui | achievements.ts:265, blueprintPick.ts:218, bridge.ts:457, busLinks.ts:45, 111, 228, 288, 323, 401, colourPick.ts:71, lineActions.ts:71, listScope.ts:66, placeFeats.ts:88, transitModes.ts:141, trip.ts:797, walks.ts:196, BusStopInspector.tsx:33 |
| the same, map | busDraw.ts:605, 888, 1201, 1330, busNames.ts:51, busStopPick.ts:89, busStops.ts:53, ferryDraw.ts:117, 419, 433, realStations.ts:228, stationPort.ts:38, stationTool.ts:156, 284, 345, streetSnap.ts:203, toolMarks.ts:409, tools.ts:482, trackDraw.ts:638 |
| `groundDist` (`game/coords.ts`) | busConnections.ts:37, 77, links.ts:92, 128, 239, places.ts:31, regionRules.ts:136, 141, 154, stops.ts:64, 70, StationInspector.tsx:414 |
| `tooFar` (`map/trackDraw.ts`), `tooFarText` (`map/toolParts.ts`) | trackDraw.ts:111-112, 338, 500; tools.ts:783; toolMarks.ts:359-360 |
| `mercRunToScreen` (`map/overlay.ts`) | tripView.ts:128, busStops.ts:298 |
| `drawnLine` (`workers/clockMain.ts`) | clockSaveOpen.ts:222 |
| the camera boxes (`ui/locate.ts`) | locate.ts:130, 163, 181, 202, 216 |

Every reader of the two distances wants the short way. `tooFar` is the only one found where the long distance did a job.

## Deletes
The plain subtractions above, in place, and the five boxes in `locate.ts` that `boxOf` replaces. In `docs/world.md`, "The plane's edges"
quotes an old wording of the refusal: put today's. No old model is left beside the new one.

## Derived state
None new. `docs/world.md`'s round anchor, `cum` and the samples are rebuilt as today.

## Old hunks dropped
- L4: `run_on`, `home_berth`, `SHORT_WAY_LEVEL` and its middle points, `clockDemand.ts`, `readRun`, port answers in `wasm/ferry.rs`: not needed
  with places stored at home. `setup.rs`, `subzones.rs`: done by T-8368. `track/net/seam.rs`: not on master.
- L4's rewrite of the save picture in `clockSaveOpen.ts`: a network on both sides gets a picture as wide as the world. A small limit.
- L5: `stops.ts`, `busConnections.ts`, `complexLive.ts`, `ComplexMap.tsx`, `blueprintStretches.ts`, `guide.ts`: two stations within about a
  kilometre on opposite sides, on Taveuni or Rabi only. Leave them to T-8266 (track over 180).
- `SEAM_OPEN` (`shared/frame.rs`) stays: it is about track, and `merc_tests.rs` uses it. T-8266 deletes it.

## Tests
Budget: sim

Plus one game run, granted here, because half the change is drawn. No new `#[test]`: plain functions called from existing ones.
- **Sim**, `track/wasm/ferry_tests.rs`: `ferries_lie_over_180` (new plain function, from L4 without `move_seam` and `set_load_level`), called
  from `ferries_save_and_load_and_saves_without_them_are_unchanged`, built with that file's `api`, `port` and `ferry_line`. It must
  show that the same crossing at 180 and at 0 has the same length, stop times and sample steps, for: a 10 km crossing, one with a
  waypoint exactly on 180, a one-way loop, and Yokohama to Seattle with its points. Every stored x is inside the world's
  half-open range, and undo, redo, save and load give the same route to the bit.
- **Bus**, `track/bus/tests.rs`: the existing `at_road` checks pass unchanged.
- **App**, `app/src/ferry/over180.test.ts` (new, from L4 without its schematic part, citing docs/world.md "Clock worker, renderer and
  pick"): the router answers the same route at 180 and at 0; answers are in -180 to 180; `tornAt` gives two pieces that add up to the leg; `metresBetween`
  and `groundDist` over 180 equal the same step at 0; `boxOf` of Taveuni and Lau is a few degrees wide, and of London and Tokyo the plain box.
- **App**, `app/src/map/worldCopies.test.ts`: the reviewer's London to Tokyo case has points inside the view, each a short step from the
  last. The plain-anchor check there stays as it is.
- **Track refusal**, in `over180.test.ts`: `tooFar` is true for a 1 km piece over 180.

Done when these pass, in this order:
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
3. `npm run test:ts --prefix trainworld/app src/ferry/over180.test.ts`, then `src/map/worldCopies.test.ts`
4. `node trainworld/checks/gates.mjs`
5. One run with `node trainworld/checks/play.mjs`: a ferry from Taveuni east over 180 (screenshot close up with a boat on it, one
   zoomed out to the world), Yokohama to Seattle at world zoom, and a track click over 180 showing the refusal.

If the Rust bus tests or a bus save check differ from master in the same run, `at_road` is wrong: fix it, never the expected value.

**Changelog:** one item, schematic excluded: "fixed ferries across 180° longitude going the long way round the world". No new in-game strings.

## Docs
- `docs/world.md` "Over 180": add that a ferry's points are stored at -180 to 180, each step short, and that a zoomed-out line is cut at
  the edge. `docs/track-and-service.md` 6.9: one line, "Over 180: each point lies the short way round from the one before."

## Production files
- `trainworld/sim/src/track/ferry.rs#ground_cum#ground_m`
- `trainworld/sim/src/track/bus.rs#at_road`
- `trainworld/sim/src/track/wasm/ferry.rs#route_from#add_port#preview_port`
- `trainworld/sim/src/track/wasm/lines.rs#route_stop_ways`
- `trainworld/sim/src/track/wasm/ferry_tests.rs#ferries_lie_over_180#ferries_save_and_load_and_saves_without_them_are_unchanged` (first one new)
- `trainworld/sim/save-levels/T-4248-ferries.level` (new)
- `trainworld/app/src/game/frame.ts#metresBetween#lonHome` (`lonHome` new)
- `trainworld/app/src/game/coords.ts#groundDist`
- `trainworld/app/src/game/regionRules.ts#busKmByRegion`
- `trainworld/app/src/ferry/route.ts#buildRaster#runOn` (`runOn` new)
- `trainworld/app/src/ferry/ferryWater.ts#line#port`
- `trainworld/app/src/ferry/over180.test.ts` (new)
- `trainworld/app/src/map/geo.ts#tornAt#westEdge` (both new)
- `trainworld/app/src/map/busLayer.ts#local`
- `trainworld/app/src/map/busWay.ts#twoWayIntervals`
- `trainworld/app/src/map/ferryDraw.ts#FerryDraw`
- `trainworld/app/src/map/trackDraw.ts#tooFar`
- `trainworld/app/src/map/toolParts.ts#tooFarText`
- `trainworld/app/src/map/toolMarks.ts`
- `trainworld/app/src/map/overlay.ts#mercRunToScreen`
- `trainworld/app/src/map/tripView.ts#screenPath`
- `trainworld/app/src/map/busStops.ts#routeAt`
- `trainworld/app/src/map/worldCopies.test.ts`
- `trainworld/app/src/workers/clockMain.ts#bendsOf#drawnLine`
- `trainworld/app/src/ui/locate.ts#boxOf#fitAhead#locateCountry#fitAll#locatePoints#locateLine` (`boxOf` new)
- `trainworld/app/src/ui/inspector/BusInspector.tsx#along`
- `trainworld/docs/world.md`
- `trainworld/docs/track-and-service.md`

## Time and builder
Other trees: t6660 and t8460 have uncommitted edits in the track-and-service doc. One line in 6.9 merges.
About 75 minutes for one Astra run: sim 15, distances and refusal 10, router and drawing 25, camera and trip line 10, checks 15. A guess from
the hunk sizes and plan 4's 75 for everything; `landings.jsonl` holds no minutes. Edit time: no change expected, no measurement.

## Landing 3: the schematic (about 45 minutes, own plan first)
Until then a ferry over 180 makes a schematic sheet as wide as the world. L4's hunks: `diagram/busGraph.ts`, `cut.ts`, `regions.ts`,
`view.ts`, `waterReal.ts`, `workers/clockPost.ts`, `docs/ui-diagram.md`. Plan 4 item 4 adds the frame and boxes for rail on both sides, which no player
can meet without a ferry joining them or T-8266. They were written for points that run on, so check each against this model.

## Not asked for
Item 5 (`twoWayIntervals`), item 8 (region km) and item 10 (camera): the same plain subtraction, each met by a ferry over 180.

VERDICT: simplest
