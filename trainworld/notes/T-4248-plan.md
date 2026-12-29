# T-4248: track across the 180th meridian (second version, mended after both second checks)

Landing 1 is built: `T-4248.md`, "Landing 1 as built". Where it differs from what was planned, this file says what was built.

**The invariant: no track, bus route or building lies across the network's seam, and nothing outside the track world and the map knows there is a seam.** The world map is a
cylinder cut open along one line, the seam: always at 180 today. Each network may put it elsewhere, so plain subtraction between any two of its track points is right.
Ferries are the exception: they may lie across it.

Read on master a82284e12. "Tried" was run in scratch copies, nothing committed; the rest is by reading. Minutes are a cloud builder's, estimated. The calls C1 to C7 are the orchestrator's of 12-29.

## Why this rule
A frame per edit, or a type that must be wrapped, touches some 50 sim files (`T-4248-L1-plan.md`), and the next tool can forget it. Tried: one scene at x = 0 and across 180, with stations, a running line, a curve,
branches, a flyover, crossovers, a dragged node, a free station, a building, Construct, undo, redo, save and load. Today's rule stops at its second station. With the seam moved first, or moved under the
running line with undo and redo across the move, 0 of 162 rows differ, also with `wrap_dx` and `near_x` doing nothing.

## The rule in detail
- **Two words.** `fold(x)` gives the copy in -180 to 180. `home(x)` gives the copy in the network's range, `[seam, seam + WORLD_W)`. Both only add or take one `WORLD_W`. The seam is a plain x on `Network`, not on `Frame`.
- **The border (C1).** Degrees are always -180 to 180: `Frame::to_lonlat` and the app's `toLonLat` fold, and accept any x. So terrain, roads, local time, zones, cities, packs and street speeds see what they see today.
  Station x is folded where the clock worker writes it for demand (`clockDemand.ts`, two places), and so are the bus catch points (`clockDemand.ts:799-803`, from `wasm/bus.rs` to `demandPack.ts` `catchXY`) and `stationsKey`
  (`clockDemand.ts:820`, read at `demandView.ts:59`), so Float32 values, signatures and merge grids stay the same: landing 5. No demand worker is told of a seam. `realRoute.worker.ts:610` (`realSnap.ts`) makes a `TrackApi` of its own, which cuts itself by the same rule and hands on degrees: nothing to do, checked in landing 5.
- **Into the sim.** Every `TrackApi` function that puts something at a place starts with `entered` (`wasm/seam.rs`): it homes the points, moves the seam if the object crosses it, and answers. If what the edit makes of the points still
  crosses (a loop, a flyover's leg, the pieces at a dragged node), `check_edge` and `check_node_with` refuse it as today, and `entered` makes room past that place and answers again. Any copy may be handed in. Calls that only look a place up home it.
- **When it moves (C3).** When a track, bus or building crosses it, or when things on both sides of it are within 6 km of plane of each other (3 km of ground at 60 degrees: the tools' longest reach, a passage or a flyover). One object near 180 never
  moves it. Landing 6 adds the close view that needs both sides (the draw anchor within 100 km, something of the network on each side).
- **Where to.** The middle of the widest gap, if over 6 km. Occupied is measured over spans: whole pieces, bus legs, buildings, berths, kept stops and both ends of a move plan. Ferry legs don't count.
- **A load** takes the widest gap of any width, and there always is one, since nothing crossed the seam it was saved with. So 6 km counts only for a move in play, and no load needs a piece kept across the seam.
- **No gap in play:** the seam stays and only the object that crosses is refused. No other edit is.
- **The move (C4)** takes of `reslot` only what keeps rates, phases, eras and shifts (`reload_running`, shared by both), after owed work is paid. It searches no turnbacks and seeds no slots.
- **Undo and redo** put points back through the writers an edit uses (`set_node`, `set_edge`, `write_line_with_service`), so old entries are homed. Room is made at the top of `TrackApi::step`, before `redo_click`, `step_local` or the
  state it restores is read, from the points of the steps it is about to take (`op_spans`).
- **Quotes say what their edit would say:** a building's and a bus route's quote go through `entered` too; a ferry's runs on.
- **Lengths stay to the bit.** `fold` and `home` end on the millimetre grid when they shift, so there and back is the same number (a test). A piece is fitted, and the ground under it read, at its folded points, and then shifted, so lengths, stop places, speeds, rates and
  departures are the same to the bit. Ferry and bus lengths are summed over steps between folded points, the short way. What is left: where two tracks cross is found on the pieces as they lie, up to 7e-9 m apart, which reaches a round trip as 1e-13 s and no Float32.
- **Saves (C2)** hold folded x, as today, and no seam. A load picks the seam from the stored points before anything is derived: 180, unless something crosses it.
- **Cost.** An edit far away: two comparisons a point. A move: a load's sim work (2.0 s against 2.1 s for the load, native, 60 lines and 900 crossings) and one post of the whole network, no demand. It comes
  with the first preview that crosses, then not again. Landing 6 asks the orchestrator for one comparison with master on the big save.

## Ferries may lie across the seam (C5): yes, and it is cheap
The sim's rows are in landing 1: a ferry homes its first point and runs the rest on, in the line writer and in the move. Until landing 4 a route with points on both sides of 180 goes the long way round, as today; that landing's load puts a point in the middle of each such leg of an older save, so it keeps its way. About ten places, no move and no gap needed. So the limit falls to track, buses and buildings, and New York to Lisbon by ferry, track over Eurasia and US to Japan by ferry are allowed together.

| place | change |
|---|---|
| `track/wasm/ferry.rs` `route_from`; `track/ferry.rs` `without_ports`; `track/save/blocks/early.rs` | points run on from the first, each the short way from the one before; saved folded |
| `track/ferry.rs` `ground_m` | the short way, for berths and `check`; `ground_cum`, `limits`, `at_road` and the headings then need nothing |
| `ferry/route.ts` `Frame.x`, `metres`; `map/ferryDraw.ts` | the search's plane and the draft's legs (its tiles wrap already) |
| `map/busLayer.ts` (the leg loop); `workers/clockMain.ts` (a boat's samples) | a leg that crosses is drawn at both ends; a boat between two samples takes the short way |
| `diagram/busGraph.ts`, `diagram/cut.ts` | the nearest stop by the short way; the link crosses the sheet, as New York to Lisbon does |

Buses are not cheap: `bus.rs` `Poly` measures routes against stations, streets and other lines. They follow the track's rule.

## The one limit, for Anita
Asked; landing 6 waits for her answer, nothing before it does.
Track (with buses) at every longitude, all the way round the Earth, leaves no gap: a railway across Eurasia, the Bering Strait, North America and then the Atlantic. The piece that closes the ring is refused: "Track can't go all the way round the Earth."
Nothing else is. Today every piece at 180 is refused, which her list (GOALS, Track 4) doesn't name. The new case would need a line there, so it needs her yes. The rest of the plan doesn't wait for it: until she answers, that piece gets today's refusal.

## The places
Under `sim/src/` and `app/src/`; the number is the landing.

| place | change | landing |
|---|---|---|
| `shared/frame.rs`: `fold`, `to_lonlat`, `merc_inside` (poles only); `track/net/store.rs`: `seam`, `home`, `fit_line` | the rule | 1 |
| `track/net/edit.rs` `set_node`, `set_edge`, `write_line_with_service`; `net/keeps.rs`; `net/stations.rs`; the building write; `world/ops.rs` `Op::MovePlan` | stored x is homed, so old undo entries are too | 1 |
| `track/save/frame.rs` | its list of all stored points becomes `Network::each_xy`, for the move and the choice of seam | 1 |
| `track/net/seam.rs` `pick_seam`, `spans`, `op_spans`; `world/load.rs` `move_seam`; `wasm/edits.rs` `step`; `save.rs` `W::step` | the choice, the move, room for an undo, folded bytes | 1 |
| `track/wasm/*`: the functions that take a place, `building_quote` and `drop_auto_crossover` included | `entered`, or `home` for a lookup | 1 |
| `track/wasm/world_data.rs` `terrain_box`, `add_road_tile`; `net/edit.rs` `drop_terrain` | home one corner, measure the others from it, and test the box a world over too where it passes the seam (C7) | 1 |
| `track/cost.rs` `GeoMask::new`, `MaskSet` | the lattice run on from one corner; a point is asked for in the raster's own copy of the world. No seam in it, so a move rebuilds nothing. `Frame::from_lonlat_near` looks over 180 for a pack that lies near it; `from_lonlat` of a flat frame stays cut at 180, as the market's plane holds the whole world | 1 |
| `track/roads.rs` `crossings`, `crossings_in_tile` | tiles cut at 180: run on, wrap the key | 1 |
| `track/localtime.rs`, with `localTime.ts` (one rule in both, so they change together) | zones cut at 180 | 2 |
| `game/frame.ts` `lonGap` (new), `metresBetween`, `equirect`; `game/cities.ts`, `zones.ts`, `trackZones.ts`, `marketRule.ts`, `localTime.ts`; `workers/cityReach.ts`, `demandClusters.ts`, `roadFeed.ts`; `map/coarseOutlines.ts`, `realStations.ts` | lookups that miss the other side of 180 | 2 |
| `map/cellLegs.ts` (the station tool's nearby trips), `map/attractionMarks.ts` (an attraction's cell), `map/tripView.ts` (the nearest place centre) | world metres compared, cut at 180: the short way | 3 |
| `map/gl.ts` `localCamera`, `viewPlanes`, `mercToCss`; `map/rendererDraw.ts` `frameSetup`; `map/demandOverlay.ts`, `toolMarks.ts` | near 180 the anchor holds every place the short way round (`Anchor.round`), so the network is drawn once; a place given by longitude goes to the side nearest the view's middle. This covers layers of world data and labels with no change in each | 3 |
| `map/geo.ts`: `Anchor.seam`, `toLocal`, `toMerc01`, and `WORLD_ANCHOR` as a function; `workers/clockClient.ts`, `clock.worker.ts` | map units are homed; the seam comes with the network's post as the anchor does; a thumbnail's anchor has its own. `forget(true)` (`clockMain.ts`) clears the five drawn caches | 5 |
| `diagram/graph.ts`, `regions.ts`, `waterReal.ts`; `ui/locate.ts`; `ui/inspector/ComplexMap.tsx` | boxes of longitude: from homed positions | 5 |
| `game/coords.ts` `groundDist`; `map/nodeDrag.ts`, `edgeEdit.ts`, `buildingDraw.ts`, `blueprintBox.ts`, `stationFree.ts` | a difference between two held points: the short way | 5 |
| `map/roadGraph.ts`, `busRoads.ts`, `streetSnap.ts` | the road graph over tile column 0 | 7 |

**Held points:** the tools hold folded x or degrees, and the sim homes whatever comes. So a half-drawn line or a request already on its way survives a move with nothing to convert (C6).
**Nothing to do:** `net/spread`, `parting.rs`, `places/` (T-8179's files), the server, `pipeline/readsave.py`, the globe.

## Landings
1. **Sim alone: built.** Everything marked 1, asleep in the game by one constant, `SEAM_OPEN`. Landing 4 gives ferries a constant of their own and landing 6 leaves buses one, so each kind stays as it is today until its landing. Landing 7's load does for old bus legs what landing 4's does for ferries. *Player:* nothing.
2. **World data at 180: built.** Page and demand worker changed together. *Player:* a stop in Tonga or Samoa takes New Zealand's fares, not Hawaii's. No zone is registered in Fiji, Chukotka or the Aleutians; when one is, its lookups work over 180.
3. **Both sides of 180 in view: built.** The seam is still at 180. *Player:* on the flat map, track on both sides is drawn, labelled and clickable in one view. Drawing without picking would be half done, so they go together.
4. **Ferries, 75 min** (after 2 and 3). A level file, as a save can now hold a ferry over 180. *Player:* US to Japan by ferry, one of the two requests.
5. **The map with a moved seam, 80 min** (after 1 and 3). Only a developer's address flag moves it. New York is drawn, picked, edited, saved and given its trips with the seam moved, and is equal to New York without. *Player:* nothing.
6. **Track, 60 min** (after 5). The constant wakes the moves. Track, stations, cable cars, buildings and kept stops cross 180; buses are still refused. Room is made in the one path every trial and edit shares (`make_room_for_op`), so a preview says what the click does and several dragged nodes count as an edit does (`T-4248.md`, "Not covered"). A second level file; the text of the 180 refusal; `docs/world.md`. *Player:* the Aleutian line.
7. **Buses, 75 min** (after 6). *Player:* Taveuni's road.
8. **Deletes, 45 min** (after 7 and T-8179): `wrap_dx` and `near_x` in some 50 places and nine in `net/spread`, `seam_copies`, `same_copy`, `SEAM_OPEN`, and the two older notes. The run-on in `edge_vertices` stays: it is how a piece over the seam is seen and refused.

**Done, for each:** `agent_cargo.py test --full` (1, 4, 6, 7, 8), typecheck and app unit tests (2 to 7), gates, track rules, and one game run on the changed view (2 to 7). No timed runs in the tree.
**Commands**, from the repo's root: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` before a typecheck or a game run; `node trainworld/checks/play.mjs do '<calls>'` for the game run;
`node trainworld/checks/gates.mjs --into master --change feature`. Budget rows: "Trip figures, sim" for 1, "App logic" for 2 to 7, with "Loading, memory" for 5. A check that fails twice for the same reason stops the work: report it.
**Landing 1's proof** is one table, `the_same_scene_across_the_meridian_is_the_same_network` in `merc_tests.rs`, laid with the player's calls round 100 E and round 180, helped by `wasm/tests/scenes.rs`. It takes the place of `a_mask_added_under_track_matches_a_full_rebuild`
(`regional_water_tests.rs`), whose case is in it. Inputs are given folded, so a function that skips `entered` fails its row. The rows are in `T-4248.md`. Landing 6 adds the row in `edit_table_tests.rs` for what `OutsideWorld` then allows. Tests outside the track name docs/world.md "Track model (sim/src/track)"
(1, 4 to 7) or "Demand packs and the market" and "Local time" (2).

## The checks' findings
**Opus** 1: settled, any gap over 6 km will do and only the crossing object is refused. 2: settled, ferries lie across the seam. 3: settled, spans. 4: settled, except that things within 3 km on both sides of 180 do move it.
5, 6: settled at the border; lengths kept to the bit as well. 7: settled, `reslot`'s way. 8: a row. 9: settled, no other worker needs the seam. 10: settled, `toLonLat` folds. 11: settled, folded degrees; a row.
12: settled, one corner. 13: settled, landing 5 is that test. 14, 15: settled, not saved. 16: agreed. 17: settled, held points need no conversion and every kind is refused until its landing. 18: the order is kept, with a dormant landing 5 added.

**Neon** 1: the 4 degree strip is gone. 2: demand is out of the cost and a pan moves the seam only with track on both sides; the sim's work is still a whole reload, bounded by a load and paid once.
3: masks hold no seam; the drawn caches are cleared; `cities.ts` needs none; held points need none. 4: no temporary sentences, and the one new refusal waits for Anita. 5: no fixed limit, no frame time; pole rows added. 6, by gap:
- Packs and masks: run on from one corner, and asked in their own copy of the world. Terrain: `ClassGrid::at` gets folded degrees; `terrain_box` by one corner. Inactive cities: the app's side folds; `edge_inactive` keeps its wrap until landing 8, then takes the plain middle.
- Decode order and the level test: no block, so neither arises. Thumbnails: their anchor has its own seam, and `cityWithin` gets folded degrees. Undo: owed work paid first; `Op::MovePlan` homes; `building_quote` enters.
- Demand workers: they keep -180 to 180. Overlays: `localCamera` (by the anchor) and `mercToCss` (by the view's middle) choose the side, so layers with their own `(lon + 180) / 360` stay as they are; `ComplexMap.tsx` is in landing 5, and that landing's New York run is what finds a missed one.
- Hygiene: done commands, scene and the rule table's place are above. Goals: Track 4 needs Anita's yes for the ring; Track 9 no longer applies, as no station is refused.

**Second checks** (`T-4248-check-opus-2.md`, `T-4248-check-2.md`). Opus's ten are all in: 1 `entered` and the checks on the result; 2, 3 the line writer; 4 a load's gap; 5 the grid; 6 lengths; 7 catch points; 8 what the move keeps; 9 undo and redo; 10 quotes. Neon's: `stationsKey`, flat frames,
`realRoute.worker.ts`, the test replaced, commands and budget above.
