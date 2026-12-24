# T-7603 plan: ferries over 400 km find a way around land

By reading only: nothing was built or run. Paths are from `trainworld/`. Lines are master's (12-23); the release tree r051 has the same code.

## Cause (confirmed in the code)

- `app/src/ferry/route.ts` `routeLeg`, 1011-1014: a leg over `MAX_LEG_M` (400 km) tries one thing, a perfectly straight line. If land touches it, the leg is refused as `too-long`. The search that goes around land never starts.
- The tool shows every refusal as "No water path found" (`map/ferryDraw.ts` 85, 1310).
- Hurghada to Jeddah is about 830 km. In the player's picture the straight line runs along the Egyptian coast at first. That it touches land is read from the picture, not checked on tiles.
- T-4808's own notes name another real case: Hamburg to Oslo.
- Why 400 km: the search draws a grid of at most 1.5M cells from at most 80 water tiles, no coarser than zoom 8 (`twoLevel` 1198). For 830 km it needs zoom 7 and cells of about 950 m, against about 360 m at 400 km. Land thinner than a cell can be missed, so only raising the limit would let some routes cross spits and small islands.

## The rule

**A long leg is planned coarsely, then sailed as ordinary legs.** The coarse search only says which way around. Every stretch of the route comes from the search used today, at today's precision. It is what a player does now with waypoints.

## What changes, all in `route.ts`

1. `twoLevel`: tile zooms go from 12 down to 4, not 8 (`straightLeg` already reads zoom 4).
2. `routeLeg`, over 400 km and not straight: run the same three boxes and end sizes as a short leg, to get a plan.
3. Cut the plan into stretches of at most 300 km, each cut at the plan point with the most room (`dist`) within 50 km of an even cut, so cuts fall in open water.
4. Route each stretch with `routeLeg` itself. All are under 400 km, so it nests once at most. Open-sea stretches take the existing straight path and cost almost nothing.
5. The leg's pieces are the stretches' pieces in order. A leg already holds any number of pieces, joined at `KIND_JOINT` points, and `workers/ferryWater.worker.ts` loops over them, so its cache, the corner rounding and the format don't change.
6. If a stretch has no path, try the next wider box; after the last, `no-water-path`.
7. `too-long` then has no use: remove it from `Refusal` and the places that return it.
8. `legBox`: the widest box keeps its 400 km cap. Cap the middle box the same way.
9. Rename `MAX_LEG_M` to what it now means, for example `ONE_SEARCH_M`.

**Rejected**
- Only raising the limit: routes could cross land thinner than a cell.
- A message telling the player to add waypoints: the tag already shows "Shift click to place waypoint", and the work would stay with the player.

## Docs

`docs/track-and-service.md` 6.8: the zoom range, the long leg rule, and drop "Legs over 400 km are refused". It never got T-4808's straight-line rule; add it. `docs/ui-building.md` "Drawing a ferry line", if it states the limit.

## Production files

- trainworld/app/src/ferry/route.ts
- trainworld/checks/t2192-ferry-routes.mjs
- trainworld/docs/track-and-service.md
- trainworld/docs/ui-building.md

## Proof

1. Typecheck.
2. `node trainworld/checks/t2192-ferry-routes.mjs` once, with two cases added: Hurghada to Jeddah, and one leg around a long headland (Marseille to Venice, around Italy). The check compares each route with 2.5 m grids of its own, so it says whether a route crosses land. The existing cases must not move.
3. One game run: Hurghada to Jeddah with two clicks, one picture, and the time from click to route.

Start from 33.84 E 27.23 N and 39.15 E 21.48 N, moved to land by the water.

## What could go wrong

- **Time.** A leg along a coast costs one search per 300 km plus the plan. If 830 km takes over about 5 s in the game run, report it before landing. A leg with no path takes longer to be refused: up to nine coarse searches, as a short one does.
- **Worker memory:** it keeps 12 grids (`KEEP_RASTERS`) and rebuilds the others, but rounding a leg holds all of that leg's grids at once. A leg of ten coastal stretches would hold about 30, each up to 1.5M cells at 5 bytes, 200 MB or so. Report the figure for the Italy case. If it is over about 100 MB, round each stretch on its own.
- **A port up a long river** (Hamburg) can still fail: the river is thinner than the plan's cells and longer than the 9 km the end search covers. Not part of this.
- **Legs across the 180 degree line** don't work in the grid today and still won't.
- Lines in saves keep their stored routes.

## Player text

None. One changelog item (fix): ferry routes over 400 km go around land.

Size: one landing, about 40-60 lines in one file.
