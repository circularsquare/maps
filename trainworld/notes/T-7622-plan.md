# T-7622: Long ferry routes don't cross thin land

**Call made mid-build, 12-24 shortly before 02:04 (orchestrator, to t7622):** the 76 m still crossed on Marseille to Genoa (6.14636 E 43.02345 N) is accepted. It is an islet zoom 9 nearly lacks (119 m² within 300 m, against 11,869 m² at zoom 12), the exception under "Islets, piers, dams" below. The Genoa check case allows it; no wider trigger. The tile limit means different tiles (13 more on Venice, limit 40). Venice's 10 s longer search is accepted if one try at cutting it fails; it did (it crossed 31 m of land).

Read from the code on master. No route was searched: the figures marked "measured" come from read-only scripts on water tiles already on
disk. This replaces the first version, which tested every long route on zoom 12 tiles. That caught islets too, but could add up to 20 s
(estimated) and refused some legs. notes/T-7622-check.md is about that version; its fixes that still apply are in.

## Why it happens
A leg over about 4 km is searched on coarse cells (338 m for Marseille to Genoa), its water read from zoom 9 tiles. A cell is water if its
**centre** is (`fillPoly`), so land thinner than a cell falls between centres. The land is in the tiles; only the grid misses it.

**Measured.** From each place in notes/T-7603.md I took every direction in which zoom 12 has the recorded length of land, and asked
whether zoom 9 has land on the same line. By their size and tile count, both routes' legs use zoom 9.

| Place | On land | In the zoom 9 tiles | After this plan |
|---|---|---|---|
| Venice route: 5.35386 E 43.29746 N, Marseille | 85 m | yes, every direction | fixed |
| 5.33918 E 43.21450 N, south of Marseille | 90 m | yes, every direction | fixed |
| 15.63596 E 38.27285 N and 15.63953 E 38.26729 N, Messina | 220 m, 425 m | yes, every direction | fixed |
| 12.36008 E 45.39591 N, the Lido | 415 m | yes, every direction | fixed |
| Genoa route: 5.35920 E and 5.35588 E 43.29470 N | 145 m, 105 m | yes, every direction | fixed |
| 5.34766 E 43.29058 N | 25 m | **no** | fixed with its neighbour, 0.8 km away |
| 5.33616 E 43.21498 N | 10 m | in 18 of 31 directions | fixed with its neighbour, 0.3 km away |
| 5.33510 E 43.21268 N | 375 m | yes, every direction | fixed |
| 6.14678 E 43.02301 N | 0 m, under 5 m off land | **no** | **left**: no land crossed |
| 8.91758 E 44.39581 N, Genoa | 50 m | yes, every direction | fixed |

So all of the 1.2 km and the 710 m should go. "Fixed" is worked out from the tiles; the builder's run proves it.

## Model
**Invariant: where a long route touches land in the tiles it was searched on, that stretch is searched again on fine cells. It keeps
crossing only if the fine search finds no way.**

The search already holds these tiles, so finding the places costs no download and a few milliseconds. Rejected, as before: a cell's water
share (shuts straits and harbour mouths under two cells wide) and finer cells for the whole way (tens of millions).

## Changes, all in `route.ts`
1. **Find** (`landOn`, new, about 25 lines). In `twoLevel`, before it returns: the coarse middle piece, segment by segment, through
   `lineTiles` at the leg's zoom `z` and `tileSegClear` with 25 m each side (`DP_M`), on the tiles in `get`. 25 m is about two units of a zoom 9
   tile, and is as far as rounding a 45° corner at 300 m moves the line. It returns the touched stretches, as metres along the piece.
2. **Search again** (`sailAround`, new, about 35 lines). Each touch is widened by 1.5 km both ways, or to the piece's end; stretches that
   overlap become one. An end that isn't 25 m off land (`pointOpenInTile`, same tiles) moves outward in 100 m steps. `routeLeg` sails from end to
   end and its pieces replace that part of the middle piece. About 3 km gives cells of 3-4 m and 2 zoom 12 tiles (measured).
3. **No way found: the planned stretch stays**, as today. So nothing is refused that isn't refused now, and a strait or canal whose
   bridges `tileSegClear` doesn't know can only cost time. The fine search does know bridges.
4. **No loop**: `routeLeg` and `twoLevel` take a `depth`, one more at each repair, and only depth 0 and 1 look for land. Depth 1 is there for a
   way found only in a wider box (cells of 8-26 m), or a long strait merged into one stretch.
5. The plan for a leg over 400 km isn't tested. Its stretches are, since each goes through `routeLeg` at depth 0.

One reach of 1.5 km, no choice between reaches. A boat that meets a long spit in its middle goes back along it to the gap; the way round is
looked for up to 15 km out (`legBox`).

## Islets, piers, dams
- **Islets the zoom 9 tiles lack stay crossed.** Zoom 9 lacks 5,862 of 7,208 islands measured, 752 of them 200 m or longer, the longest about
  1.5 km. The basemap draws from the same tiles, so at zoom 9 and further out the player doesn't see them. Zoomed in, they show
  under the line. Fixing that needs zoom 12 along the whole way, which is the version this replaces.
- **Piers** drawn only as lines over water aren't seen, as on short legs. **Dams and dikes** with no way round are crossed, as today.

## The wait while drawing
- Legs up to about 4 km, and long legs that touch nothing: no change beyond milliseconds.
- Each stretch searched again: about 2 tiles and one fine search. T-7603 timed fine legs at 0.7-0.8 s (Helsinki, Rockaway).
- Marseille to Genoa has 3 stretches, Marseille to Venice 4: about 2-4 s more each, estimated. Venice takes 9.5 s today.
- Until a search ends, clicks for a new port wait behind it, as now. A newer request still stops it at each tile load.

**Stop and report** (counts, so a busy machine doesn't matter; `LegStats` holds searches and tiles): more than 6 stretches searched
again on either route, or more than 40 tiles over master. Give both routes' times next to master's from the same run.

## Routes in existing saves
They stay as they are, already true today: the save holds the points and `ferryDraw.begin` starts from them. Editing one port
or waypoint searches the whole line again, so its other legs get the new routes too.

## Readers
```
routeLeg  route.ts:1061  worker, sailPlan (:1042), the t2192 check; new last argument, 0 if left out
twoLevel  route.ts:1255  routeLeg only
lineTiles :710, tileSegClear :840, pointOpenInTile :867   reused unchanged
```

## What the player will see
Marseille to Genoa and Marseille to Venice go round the headlands, the Messina shore and the Lido. No new refusal, no string change.
Changelog, raw: `tools/changelog.py add --area other --fix --task T-7622 "Long ferry routes no longer cut across thin strips of land."`

## Tests and checks
- `checks/t2192-ferry-routes.mjs`, Node mode: two cases from [5.3650, 43.2950], to Genoa [8.9150, 44.4070] and to Venice [12.3400, 45.4334], with
  their own `maxMs`. They pass at 0 m on land along the route (a field on the case), since 6.14678 E may break the 1 m rule. Both must
  fail on master. The other cases keep their rule; report any whose route changed.
- The nightly run opens the browser mode, which has a fixed list of legs without these two. Leave it so.
- `npm run check --prefix trainworld/app`, then one game run: draw Marseille to Genoa and look at both ends.

Order: nothing waits. t5900 changes route.ts but is the kept 0.4.7.4 release. track-and-service.md 6.8: "Coarse legs" and "Cost" are rewritten.
Leaves out: islets, long rivers, straight legs over 400 km, a cut of a long leg landing on an islet (`planCuts`; never seen).

## From the second check (12-24)

- `sailAround` keeps the planned stretch only when the fine search says there is no water path. A failed or superseded tile load returns at once, as `routeLeg` and `twoLevel` do.
- `sailPlan` passes `depth` on to `routeLeg`, so it never starts from 0 again.

## Production files
- trainworld/app/src/ferry/route.ts#routeLeg#twoLevel#landOn#sailAround (landOn, sailAround new)
- trainworld/checks/t2192-ferry-routes.mjs#CASES
- trainworld/docs/track-and-service.md
- trainworld/changelog/next.json

**Estimate:** 50-60 minutes for one agent, one landing, about 90 changed lines. Builder: Sonnet; Opus if a stop is hit.

VERDICT: simplest
