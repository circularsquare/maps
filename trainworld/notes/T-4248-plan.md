# T-4248: track across the 180th meridian

**The invariant: the seam lies where the network has nothing.** The world map is a cylinder cut open along one line, the seam. Today the cut is always
at 180. It may be at any whole degree, so the network keeps its own and moves it before an edit comes near. Nothing of a network then ever lies across its seam,
and plain subtraction between any two of its points is right, in the sim and in the app.

Read on master 566fe9198. "Tried" was run in a scratch copy (nothing committed); the rest is by reading. Times are a cloud builder's, estimated.

## Why this rule and not one frame per edit
- One frame per edit, or a type that can't be subtracted without wrapping, still needs every reader to ask for its copy: about 50 sim files
  (`T-4248-L1-plan.md`, 13-19 h), and each new tool can forget it. The seam is the same idea once for the whole network: x is unwrapped where it is stored, and nowhere else.
- Tried: one scene laid at x = 0 and again across 180. It has stations, a running line, a curve, carrying on, a flying and a flat branch, a flat crossing, a parallel
  crossover by hand, a dragged node, a free station, a building, Construct, undo, redo, save and load. Compared: 162 rows (every answer, piece lengths
  to 0.1 mm, nodes to 1 mm, the line's way and round trip).

| the scene across 180 | rows that differ from x = 0 |
|---|---|
| today's rule (`SEAM_OPEN` in tests) | stops at its second station: "no room for the platform" |
| the seam moved away first | 0 |
| the seam moved under the running line, with undo and redo across the move | 0 |
| both again with `wrap_dx` and `near_x` doing nothing | 0 |

- Not in that scene, so still to prove: buses, ferries, cable cars, water, terrain, roads, move plans, held layouts.

## The rule in detail
- `Frame` gets `seam`, a whole degree, -180 by default. Stored x lies in `[X(seam), X(seam) + WORLD_W)`; zero stays Greenwich, so a move changes x by exactly
  one `WORLD_W`, and only for what lies between the old seam and the new. `Frame::home_x` replaces `canon_x`.
- **When it moves** (`TrackWorld::clear_seam(lons)`, asked at three moments): a load, the draw anchor moving, and a drawing tool's points or pointer. If a point of
  the network or of the drawing is within 2 degrees of the seam, or the drawing reaches over it, the seam goes to the middle of the widest stretch of longitude with
  nothing in it. Within 2 degrees of 180 is rare, so almost every game keeps -180 for good.
- **What it does:** homes every stored x, builds the water masks' bounds again, then `reload()`. Undo entries hold old x; they are homed as they are written, like any edit (tried).
- **Ordinary edits far away cost nothing:** the page compares one longitude per click or anchor move, and x, its last bits included, is what it is today. After landing 7 an edit costs a
  little less, as 60-odd wraps go.
- **The move costs a load's work:** 2.0 s in a test network of 60 lines and 900 crossings (native; its load took 2.1 s). It comes once, for someone building near 180. Landing 1
  times it on the big save. If over 2 s, only the moved pieces are derived again, by the usual touch set.
- **Saves** store x as it stands, and the seam's degree in a block of its own only when it isn't -180. Every other save keeps today's bytes. One level file, in landing 3, when a game can first write one.

## The one limit, for Anita
A network with something at every longitude has nowhere to put its seam: track or ferries right round the Earth, say Europe to Asia, over the Pacific and over the Atlantic. An
edit that leaves no empty stretch of 4 degrees is refused: "Track and ferries can't go all the way round the Earth." The two who asked (an Aleutian line, US to Japan
ferries) are fine unless they also cross the Atlantic, or have track spread over every longitude in between. Today everyone is refused at 180, so nobody loses
anything. DECISIONS 2026-11-25 says track should cross 180, not that it may circle, so I take the limit as within it, but she should see the sentence. Lifting it later means wraps in all readers: the 50-file plan.

## The places, by file and function
Paths are under `sim/src/` and `app/src/`. The number is the landing that owns the place.

**The rule itself**

| place | change | landing |
|---|---|---|
| `shared/frame.rs` `Frame`, `to_lonlat`, `from_lonlat`, `merc_inside` | the seam; Mercator degrees run on from it (170, 190); the pack frames take the short way to their origin | 1 |
| `track/net/edit.rs` `set_node`, `set_edge`, `set_line` (bus, ferry and crossover points); `net/keeps.rs` `set_keep`; `net/stations.rs` `set_station` (berth); the building and move plan writes | home x where it is stored | 1 |
| `track/save/frame.rs` `convert_frame` | its list of every stored point becomes `Network::each_xy`, used by the move too | 1 |
| `track/world/load.rs` `clear_seam` (new); `track/wasm/world_data.rs` `pack_mask_in` | the move; masks' bounds again | 1 |
| `track/save/encode.rs`, `decode.rs` | the block, read before any node | 1 |
| `track/net/validate.rs` | an edge over 180 itself stays refused until landing 4, by one constant in place of `SEAM_OPEN` | 1 |
| `game/frame.ts` `merc`, `makeFrame` (keyed by seam), `equirect`; `game/coords.ts` | the same rule in the page and the workers | 3 |
| `map/geo.ts` `toLocal`, `toMerc01`, `makeAnchor`, `anchorGrid` | home the longitude. Pointers, labels and picks come through here as far as I read; landing 3 greps for `+ 180) / 360` and `unproject` to find any that don't | 3 |
| `workers/clock.worker.ts` `anchor`, `workers/clockClient.ts` `followView`, `workers/clockSaveOpen.ts` | the seam travels with the anchor's network post, so both change at once | 3 |

**What stays per place, because the seam in it isn't ours**

| place | why | landing |
|---|---|---|
| `track/roads.rs` `crossings`, `crossings_in_tile`; `track/localtime.rs` `utc_offset_at` | tiles and zones are cut at 180: wrap the key or the difference (`cost.rs` does already) | 1 |
| `game/frame.ts` `metresBetween`; `game/localTime.ts`; `game/cities.ts` `boxCells`, `cityNear`, `centreWithin`, `zonesTouching`, `zonesNearBox`; `workers/cityReach.ts`; `map/coarseOutlines.ts` `placeBy`; `game/trackZones.ts`; `game/marketRule.ts`; `workers/demandClusters.ts` | world data in -180 to 180: one `lonGap` and one box test in `game/frame.ts` for all | 2 |
| `workers/roadFeed.ts` `tilesOf`; `map/realStations.ts`, `workers/realRoute.worker.ts` `cellKey`; `diagram/waterReal.ts` `maskRows` | tile and cell keys | 2 |
| `map/gl.ts` `localCamera`, `viewPlanes`, `mercToCss`; `map/rendererDraw.ts` `frameSetup`; `map/demandOverlay.ts`; `map/toolMarks.ts` | the flat map (the default) repeats the world: draw each copy in view, a label at the copy nearest the middle. One copy unless the seam is in view; the globe needs nothing | 3 |
| `ferry/route.ts` `Frame.x`, `metres` | its own tile search | 5 |
| `map/roadGraph.ts` `gxOf` and tile edges; `map/busRoads.ts`; `map/streetSnap.ts` | the road graph's world grid | 6 |

**What needs nothing:** the scope's other sim places (draw, route, crossings, flyover, gap, beside, bus, building, crossovers, turns, joins, vias, ferry, snapshot) and
`net/spread.rs`, `net/spread/`, `parting.rs`, `places/`, so T-8179 is not in the way. In the app the diagram's `regions.ts` and `graph.ts`, `snapIndex.ts`, `corridors.ts`, `edgeEdit.ts` and `nodeDrag.ts`.

## Landings
1. **Sim alone, about 75 min.** The seam, homing, the move, the save block, roads and time zones. Nothing calls the move in the game.
   Proof: `the_same_scene_across_the_meridian_is_the_same_network`, one table in `merc_tests.rs`. Each row is one kind of edit, done on the scene at x = 0, across 180 with the seam moved first, and with it
   moved just before that edit, each with undo, redo, save and load. Rows: every `Op` that holds a point, and each drawing tool (route, traced route, branch, flyover, crossover, parallel, bridge, width, station of each
   kind, move, reshape, delete, building, cable car, bus, ferry, port, waypoint, move plan), over water, terrain and roads. The table fails when an `Op` has no row. It is named in R102 or R103 in place of a test there.
   *Player:* nothing. Same bytes saved, same refusal.
2. **App, world data, about 60 min.** `lonGap` and the box test, with unit tests at 179.9 and -179.9. *Player:* stations in Fiji, Chukotka and the western Aleutians find cities, zones and local time on the other side. *Not half done:* the page and the
   demand worker change together, or a zone shows trips it doesn't load.
3. **App, the seam in the game, about 90 min.** Frame, anchor, the copies, the calls at load and anchor move, the level file. *Player:* track on both sides of 180 is seen, picked and labelled in one view; stations there
   can be linked. Track over 180 is still refused. *Not half done:* drawing, picking and labels go together (seen but not clickable is worse than unseen).
   Browser checks: a view at 180, one at the seam, and New York unchanged to the pixel, with frame time.
4. **Open it for track, about 60 min.** The drawing tools ask for room (`trackDraw.ts`, `tools.ts`, `nodeDrag.ts`, `edgeEdit.ts`, `buildingDraw.ts`, `stationTool.ts`) and re-read the points they hold after a move; the constant goes; the refusal's text loses
   "or across the 180th meridian" and the round-the-Earth one comes (all languages); `docs/world.md` "The plane's edges". *Player:* track, stations, cable cars and buildings across 180. *Not half done:* ferries and buses over 180 are
   refused with a sentence of their own until 5 and 6, never routed the long way.
5. **Ferries, about 45 min.** *Player:* US to Japan. One of the two asked for this, so it comes before buses.
6. **Buses, about 75 min.** The road graph across tile column 0. *Player:* Taveuni's road over 180.
7. **Deletes, about 45 min, after T-8179.** Only then, as `net/spread` still has nine wraps. No behaviour changes; the table of landing 1 and both suites prove it.

1 and 2 don't depend on each other. 3 needs both, 4 needs 3, and 5 and 6 need 4 (in either order).

## Deletes (landing 7)
`wrap_dx`, `near_x` and `canon_x` with their 60-odd uses outside `net/spread` and nine in it; `SEAM_OPEN` (landing 1); `cross.rs` `seam_copies` and `same_copy` with three callers; the unwrap loops in `net/store.rs` `edge_vertices`,
`net/move_plan.rs` and `wasm/rebuild.rs`; notes `T-4248-L1-plan.md` and the 12-28 scope, which this replaces.

## What could go wrong
- **A held x outlives a move:** a preview, a hover memo or a tool's half-drawn line. The move drops the sim's by `reload()`; landing 4 lists the page's by hand. A stale one is a whole world off, so it shows at once.
- **A load changes a network with track on both sides of 180:** its seam moves on opening. Track, lines and money must come out the same; landing 1's table has the row, and landing 3 tries it on both player saves.
- **A new place with its own tile keys** is the one mistake left to make. `docs/world.md` gets one line: positions of the network subtract, world data goes through `lonGap`.
- **`notes/T-4248.md` names a Bering Strait test** in `merc_tests.rs` that is not on master, so stage 1 has no test today; landing 1's table takes its place.
