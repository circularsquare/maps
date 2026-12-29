# T-4248: track across the 180th meridian (second version)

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
  Station x is folded where the clock worker writes it for demand (`clockDemand.ts`, two places), so its Float32 values, signatures and merge grids stay the same. No demand worker is told of a seam.
- **Into the sim.** Every `TrackApi` function that takes a position (58 by a grep) passes it through one `enter(kind, xs)`: it homes the points and sees whether the object crosses. Any copy may be handed in.
- **When it moves (C3).** Only when a track, bus or building crosses it (two consecutive points more than half a world apart after `home`), when things on both sides of it are within 3 km of each other (the tools' longest reach:
  a passage, a flyover), or when the close view needs both sides (the draw anchor within 100 km, something of the network on each side). One object near 180 never moves it.
- **Where to.** The middle of the widest gap, if over 6 km. Occupied is measured over spans: whole pieces, bus legs, buildings, berths, kept stops and both ends of a move plan. Ferry legs don't count.
- **No gap:** the seam stays and only the object that crosses is refused. No other edit is, and never a load: a load without a gap keeps 180, and `edge_vertices` still reads such a piece the short way, as today.
- **The move (C4)** is `reslot`'s way: owed work is paid first, settled rates and phases are taken as they stand, eras, shifts and moved departures stay, then `reload()`. An undo or redo whose object crosses the seam
  makes room first too, in `commit_recorded`.
- **Lengths stay to the bit.** Tried on 40 curved lines: deriving again at the new x changes 225 of 280 piece lengths by up to 3e-9 m, enough to flip a Float32 time now and then, and with it a demand signature. Fitted at the folded x and
  then shifted, all lengths, stop places and speeds are bit for bit the same, and rates and departures too. So `fit_line` fits folded and `ground_along` reads the folded pieces. Round trips still differ by 3e-12 s in 93 of 200: landing 1 finds why.
- **Saves (C2)** hold folded x, as today, and no seam. A load picks the seam from the stored points before anything is derived: 180, unless something crosses it.
- **Cost.** An edit far away: two comparisons a point. A move: a load's sim work (2.0 s against 2.1 s for the load, native, 60 lines and 900 crossings) and one post of the whole network, no demand. It comes
  with the first preview that crosses, then not again. Landing 6 asks the orchestrator for one comparison with master on the big save.

## Ferries may lie across the seam (C5): yes, and it is cheap
About ten places, no move and no gap needed. So the limit falls to track, buses and buildings, and New York to Lisbon by ferry, track over Eurasia and US to Japan by ferry are allowed together.

| place | change |
|---|---|
| `track/wasm/ferry.rs` `route_from`; `track/ferry.rs` `without_ports`; `track/save/blocks/early.rs` | points run on from the first, each the short way from the one before; saved folded |
| `track/ferry.rs` `ground_m` | the short way, for berths and `check`; `ground_cum`, `limits`, `at_road` and the headings then need nothing |
| `ferry/route.ts` `Frame.x`, `metres`; `map/ferryDraw.ts` | the search's plane and the draft's legs (its tiles wrap already) |
| `map/busLayer.ts` (the leg loop); `workers/clockMain.ts` (a boat's samples) | a leg that crosses is drawn at both ends; a boat between two samples takes the short way |
| `diagram/busGraph.ts`, `diagram/cut.ts` | the nearest stop by the short way; the link crosses the sheet, as New York to Lisbon does |

Buses are not cheap: `bus.rs` `Poly` measures routes against stations, streets and other lines. They follow the track's rule.

## The one limit, for Anita
Track (with buses) at every longitude, all the way round the Earth, leaves no gap: a railway across Eurasia, the Bering Strait, North America and then the Atlantic. The piece that closes the ring is refused: "Track can't go all the way round the Earth."
Nothing else is. Today every piece at 180 is refused, which her list (GOALS, Track 4) doesn't name. The new case would need a line there, so it needs her yes. The rest of the plan doesn't wait for it: until she answers, that piece gets today's refusal.

## The places
Under `sim/src/` and `app/src/`; the number is the landing.

| place | change | landing |
|---|---|---|
| `shared/frame.rs`: `fold`, `to_lonlat`, `merc_inside` (poles only); `track/net/store.rs`: `seam`, `home`, `fit_line` | the rule | 1 |
| `track/net/edit.rs` `set_node`, `set_edge`, `set_line`; `net/keeps.rs`; `net/stations.rs`; the building write; `world/ops.rs` `Op::MovePlan` | stored x is homed, so old undo entries are too | 1 |
| `track/save/frame.rs` | its list of all stored points becomes `Network::each_xy`, for the move and the choice of seam | 1 |
| `track/world/load.rs` `move_seam`, `pick_seam`; `world/history.rs` `commit_recorded`; `save/encode.rs` | the move, the choice, folded bytes | 1 |
| `track/wasm/*`: the 58 functions, `building_quote` and `drop_auto_crossover` included | `enter` | 1 |
| `track/wasm/world_data.rs` `terrain_box`, `add_road_tile`; `net/edit.rs` `drop_terrain` | home one corner, measure the others from it, and test the box a world over too where it passes the seam (C7) | 1 |
| `track/cost.rs` `GeoMask::new`, `MaskSet` | the lattice in folded x from one corner; a pack over 180 is listed twice; queries fold. No seam in it, so a move rebuilds nothing | 1 |
| `track/roads.rs` `crossings`, `crossings_in_tile`; `track/localtime.rs` | tiles and zones cut at 180: run on, wrap the key | 1 |
| `game/frame.ts` `lonGap` (new), `metresBetween`, `equirect`; `game/cities.ts`, `zones.ts`, `trackZones.ts`, `marketRule.ts`, `localTime.ts`; `workers/cityReach.ts`, `demandClusters.ts`, `roadFeed.ts`; `map/coarseOutlines.ts`, `realStations.ts` | lookups that miss the other side of 180 | 2 |
| `map/gl.ts` `localCamera`, `viewPlanes`, `mercToCss`; `map/rendererDraw.ts` `frameSetup`; `map/demandOverlay.ts`, `toolMarks.ts` | the flat map repeats the world: take the copy nearest the view's middle, and draw a second only where the view holds both. This covers layers of world data and labels with no change in each | 3 |
| `map/geo.ts`: `Anchor.seam`, `toLocal`, `toMerc01`, and `WORLD_ANCHOR` as a function; `workers/clockClient.ts`, `clock.worker.ts` | map units are homed; the seam comes with the network's post as the anchor does; a thumbnail's anchor has its own. `forget(true)` (`clockMain.ts`) clears the five drawn caches | 5 |
| `diagram/graph.ts`, `regions.ts`, `waterReal.ts`; `ui/locate.ts`; `ui/inspector/ComplexMap.tsx` | boxes of longitude: from homed positions | 5 |
| `game/coords.ts` `groundDist`; `map/nodeDrag.ts`, `edgeEdit.ts`, `buildingDraw.ts`, `blueprintBox.ts`, `stationFree.ts` | a difference between two held points: the short way | 5 |
| `map/roadGraph.ts`, `busRoads.ts`, `streetSnap.ts` | the road graph over tile column 0 | 7 |

**Held points:** the tools hold folded x or degrees, and the sim homes whatever comes. So a half-drawn line or a request already on its way survives a move with nothing to convert (C6).
**Nothing to do:** `net/spread`, `parting.rs`, `places/` (T-8179's files), the server, `pipeline/readsave.py`, the globe.

## Landings
1. **Sim alone, 85 min.** Everything marked 1, asleep in the game by one constant. Every kind of object is refused over 180 in `enter`, wherever the seam is, by a list that landings 4, 6 and 7 shorten. *Player:* nothing.
2. **World data at 180, 60 min.** *Player:* stations in Fiji, Chukotka and the Aleutians find zones, cities and local time on the other side. Page and demand worker change together.
3. **Both sides of 180 in view, 75 min.** The seam is still at 180. *Player:* on the flat map, track on both sides is drawn, labelled and clickable in one view. Drawing without picking would be half done, so they go together.
4. **Ferries, 75 min** (after 2 and 3). A level file, as a save can now hold a ferry over 180. *Player:* US to Japan by ferry, one of the two requests.
5. **The map with a moved seam, 80 min** (after 1 and 3). Only a developer's address flag moves it. New York is drawn, picked, edited, saved and given its trips with the seam moved, and is equal to New York without. *Player:* nothing.
6. **Track, 60 min** (after 5). The constant wakes the moves. Track, stations, cable cars, buildings and kept stops cross 180; buses are still refused. A second level file; the text of the 180 refusal; `docs/world.md`. *Player:* the Aleutian line.
7. **Buses, 75 min** (after 6). *Player:* Taveuni's road.
8. **Deletes, 45 min** (after 7 and T-8179): `wrap_dx`, `near_x`, `canon_x` in 60 places and nine in `net/spread`, `seam_copies`, `same_copy`, `SEAM_OPEN`, and the two older notes. The loop in `edge_vertices` stays, for the load without a gap.

**Done, for each:** `agent_cargo.py test --full` (1, 4, 6, 7, 8), typecheck and app unit tests (2 to 7), gates, track rules, and one game run on the changed view (2 to 7). No timed runs in the tree.
**Landing 1's proof** is one table, `the_same_scene_across_the_meridian_is_the_same_network` in `merc_tests.rs`, on a scene from `wasm/tests/scenes.rs`. A row is one kind of edit, done at x = 0, with the seam moved first, and with it moved just before; each with
undo, redo, save and load. Inputs are given folded, so a function that skips `enter` fails. An `Op` that holds a point and has no row fails. More rows: an edit, a move, its undo, then rates and departures; an undo that itself needs room; no gap; Recife, the Azores and Fiji
without a refusal; every line's trains, departures and times equal over a move, one line on another continent, with train work owed; a water pack, a terrain block and a road tile on the seam; street speeds; 85 N, 85 S and each kind at 180
refused (no test checks these today). The table takes the place of a test no rule row names, as R102 and R103 are full.

## The checks' findings
**Opus** 1: settled, any gap over 6 km will do and only the crossing object is refused. 2: settled, ferries lie across the seam. 3: settled, spans. 4: settled, except that things within 3 km on both sides of 180 do move it.
5, 6: settled at the border; lengths kept to the bit as well. 7: settled, `reslot`'s way. 8: a row. 9: settled, no other worker needs the seam. 10: settled, `toLonLat` folds. 11: settled, folded degrees; a row.
12: settled, one corner. 13: settled, landing 5 is that test. 14, 15: settled, not saved. 16: agreed. 17: settled, held points need no conversion and every kind is refused until its landing. 18: the order is kept, with a dormant landing 5 added.

**Neon** 1: the 4 degree strip is gone. 2: demand is out of the cost and a pan moves the seam only with track on both sides; the sim's work is still a whole reload, bounded by a load and paid once.
3: masks hold no seam; the drawn caches are cleared; `cities.ts` needs none; held points need none. 4: no temporary sentences, and the one new refusal waits for Anita. 5: no fixed limit, no frame time; pole rows added. 6, by gap:
- Packs and masks: one corner, folded, listed twice over 180. Terrain: `ClassGrid::at` gets folded degrees; `terrain_box` by one corner. Inactive cities: the app's side folds; `edge_inactive` keeps its wrap until landing 8, then takes the plain middle.
- Decode order and the level test: no block, so neither arises. Thumbnails: their anchor has its own seam, and `cityWithin` gets folded degrees. Undo: owed work paid first; `Op::MovePlan` homes; `building_quote` enters.
- Demand workers: they keep -180 to 180. Overlays: `localCamera` and `mercToCss` choose the copy, so layers with their own `(lon + 180) / 360` stay as they are; `ComplexMap.tsx` is in landing 5, and that landing's New York run is what finds a missed one.
- Hygiene: done commands, scene and the rule table's place are above. Goals: Track 4 needs Anita's yes for the ring; Track 9 no longer applies, as no station is refused.
