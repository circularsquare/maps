# T-7622: Long ferry routes don't cross land

Read from the code on master. Nothing was built, and no route was searched. One read-only script measured water tiles already on disk (below).

**This changes what a player can draw, so Anita is told (ack).** A long leg whose only way leads through a dam, a dike or a strip of
land the detailed map shows closed is refused with the "No water path found" that short legs already give. Today it is drawn across.

## Why it happens
A leg is searched on a grid of at most 1.5M cells (`legBox`, `MAX_CELLS`). Up to about 4-5 km the cell is 5 m or less. At 358 km
(Marseille to Genoa) it is 338 m. Land gets lost in two ways:

| Fault | Where |
|---|---|
| A cell is water if its **centre** is (`fillPoly`), so land thinner than a cell falls between centres | 10 of the 12 places in notes/T-7603.md |
| The coarse search reads zoom 8-10 tiles, and those **leave small land out** | the other two, and most islets |

Measured on the tiles in the T-2192 cache: at the 10 places the land takes up about the same share within 170 m on zoom 12 as on zoom
8-9 (Lido 54% and 55%). But of 7,208 islands that lie whole inside a zoom 12 tile, zoom 9 lacks 5,862. 752 of those are 200 m long or
more, the longest about 1.5 km (Venice lagoon). One near Hurghada is 971 m.

## Model
**Invariant: a path found on cells over 5 m is only a plan. No part of it is kept unless the line as drawn is 5 m or more (`HALF_M`)
off all land on the zoom 12 tiles.** What fails is sailed again as a leg of its own, which is what T-7603 does with legs over 400 km.

Rules with fewer parts, and why they don't do it:
- **A cell's water share, or closing every cell that has land in it.** It can't see land the coarse tiles lack, so islets stay. Reading
  zoom 12 for the whole box is about 3,000 tiles. It also shuts every strait and harbor mouth narrower than about two cells.
- **Finer cells along the whole way.** A 358 km strip at 2.5 m is tens of millions of cells.
- **Closing the cells found on land and searching the coarse grid again.** Along a spit like the Lido it moves on one cell a time.

## Changes, all in `route.ts`
1. **Check** (`landOn`, new). In `routeLeg`, after `twoLevel` finds a leg. Shape the leg by itself with `assembleLine`, its pieces as
   parts and the joints as waypoints, so rounded corners are tested too. For each piece whose raster cell is over `FINE_CELL_M`, walk the
   drawn segments with `lineTiles` at `WATER_ZOOM` and test each with `tileSegClear` at `HALF_M`. Fine pieces are not tested: they were
   searched on zoom 12, and only that search knows the canal bridges OSM's water stops at. Stretches of a leg over 400 km go through
   `routeLeg`, so they are covered.
2. **Repair** (`sailAround`, new). Touches closer together than the reach are one. The stretch starts and ends on the planned path, a reach
   before and after the touch, each end moved outward to the first point with `BERTH_ROOM_M` of room on zoom 12 (`pointOpenInTile`), or
   to the leg's own end. `routeLeg` sails it. Reaches 2, 6 and 20 km: take the first whose way is at most `DETOUR` (1.3) times the
   planned stretch, else the shortest one found. So a boat goes round the end of a long spit without doubling back.
3. **It ends.** A reach is at most a quarter of the leg, so a stretch is about half its leg or less, and at about 4 km the grid is fine. After
   the repairs the leg is shaped and checked again, 3 rounds at most. If it still touches land, or no reach has a way: refused.
4. **`planCuts`** takes the roomiest candidate that also has `BERTH_ROOM_M` on zoom 12. Today a cut can land on an islet and refuse the leg.

Limits as constants beside the others, one line each saying why. No new stage in the worker: tiles go through the same `load`, so a
newer request still stops the search at every tile load, inside a repair too.

## Islets and piers
- **Islets**: covered wherever zoom 12 has them, at any size, because the check reads polygons and not cells.
- **Piers and breakwaters**: covered where OSM cuts them out of the water. A pier drawn only as a line over water is in no water polygon,
  so the check can't see it. Short legs don't either. Left out.

## The wait while drawing
- **Legs up to about 4 km**: nothing changes. No check runs.
- **Longer legs**: the check needs the zoom 12 tiles along the path, about 60 for Marseille to Genoa (about 1 MB). By T-7603's Hurghada
  runs (240 tiles took 12 s more than from the cache, about 50 ms each) that is about 3 s the first time and nothing once cached.
- **Each place on land**: a fine search, guessed at 0.3 s. 4-5 places come to 1-2 s.
- **Marseille to Venice (2,239 km)**: about 380 more tiles, so by the same rate up to 19 s on top of today's 9.5 s, the first time.
- All of these are estimates. The builder measures both routes, cold and cached. If Venice takes over 20 s cold, raise `PARALLEL` in
  `ferryWater.worker.ts` from 8 to 16 and measure again. If it is still over 20 s, stop and report.
- The player sees the grey dashed line while it searches, as now, and can go on drawing.

## Routes in existing saves
**They stay as they are, and that is already true.** A save holds each route's points (LFR blocks) and the sim never searches water.
Opening a line for editing starts from its saved route (`ferryDraw.begin`), and leaving without a change writes nothing.
One thing to know: moving one port or waypoint sends the whole line, and a new session has no legs kept, so its other legs are searched
again too and get the new routes. That fits "unless the player edits them". Keeping untouched legs would mean storing which points
belong to which leg, for no gain anyone asked for.

## Readers
```
routeLeg     route.ts:1061  worker, sailPlan (:1042), the t2192 check; same result type
twoLevel     route.ts:1255  routeLeg only
planCuts     route.ts:1021  sailPlan only; becomes async (it reads tiles)
assembleLine route.ts:1531  worker and check; called as it is, not changed
lineTiles :710, tileSegClear :840, pointOpenInTile :867   used by straightLeg today; reused as they are
```

## What the player will see
- Marseille to Genoa and Marseille to Venice go round the headlands, the Messina shore and the Lido.
- New long routes can come out slightly longer, so a little slower. Lines already built don't move.
- A long leg with no way but through a dam or dike is refused. Whether the Afsluitdijk's locks are open water on zoom 12 wasn't checked.

**Text:** no string changes. Changelog, raw: `tools/changelog.py add --area other --fix --task T-7622 "Long ferry routes no longer cross
small islands and thin strips of land."`

## Leaves out
Lines drawn over water that OSM keeps out of its polygons; straight legs over 400 km, which are tested on coarser tiles (`straightLeg`, 64
tiles) and could still cross an islet; long rivers (Hamburg); the 180° line; searching saved routes again.

## Edit time, derived state, rules
No edit gets slower: the search runs in the ferry worker while drawing. Nothing new is stored. One rule replaces an assumption (that a
coarse path is a route). No goal in GOALS.md is about ferries.

## Tests and checks
- `checks/t2192-ferry-routes.mjs` gets two cases, checked by its existing rule (no point under 1 m off land, 5% or less under 5 m on 2.5 m
  grids): `marseille_genoa` [5.3650, 43.2950] to [8.9150, 44.4070], and Marseille to Venice from the same port to [12.3400, 45.4334].
  Each gets its own `maxMs` from the measured time. Both must fail on master first.
- Every other case still passes. Report any whose route or length changed, with the reason. This needs tiles from the tile server, as the
  check already does. It is in the nightly list, so its time counts: today 13 s. If the Venice case adds over 30 s, leave it out of the
  default run and say so.
- `npm run check --prefix trainworld/app`, then one game run: draw Marseille to Genoa, look at both ends, press Finish.
- No Rust: the sim doesn't change.

## Order
No open tree that will land has changed route.ts or the t2192 check (t5900 has, but it is the kept 0.4.7.4 release). track-and-service.md is
also changed in t7505 and changelog/next.json in t7552, t7558, t7561 and t7596, in other places. checks/INDEX.md is t7590's until it lands and isn't needed here. docs: 6.8's "Coarse legs", "Legs over 400 km" and "Cost" lines are rewritten.

## Production files
- trainworld/app/src/ferry/route.ts#routeLeg#planCuts#sailPlan#landOn#sailAround (landOn, sailAround new)
- trainworld/app/src/workers/ferryWater.worker.ts#PARALLEL (only if the measured wait asks for it)
- trainworld/checks/t2192-ferry-routes.mjs#CASES
- trainworld/docs/track-and-service.md
- trainworld/changelog/next.json

**Estimate:** 75-90 minutes for one agent, one landing, about 150 changed lines. Builder: Opus (the repair has edge cases a passing route can hide).

VERDICT: simplest
