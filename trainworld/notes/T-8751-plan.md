# T-8751 plan: the trip explorer's walks between stations follow the passages

**Call made mid-build, 01-02 03:45 (orchestrator, to walkline):** Good, the code is right and the one reader is what I wanted. One thing in your picture of Tokyo: at a dead end the line goes from the dot up to the platform's middle and then back down to the passage, so it runs past the passage and doubles back. Where the dot differs from the walk's end, the dot takes that end point's place instead of being added before it (both ends alike, so a walk of two points becomes dot to dot). Same picture again, typecheck, the test, gates, report.

Anita 01-01, asked whether the trip explorer and "Random rider" should follow the passages where they draw a change between stations as a straight dashed line: "yea sure".

Starts after T-8729 has landed. Read on master and in T-8729's tree (`walkways`, unfinished on 2027-01-01), so check the names below against what landed. Nothing was run.

## Model
**Invariant: a walk between two stations is drawn along the one stored walk of that pair (`stationWalkRows`, `stationWalkPts`), whoever draws it.** T-8729 already stores it in the network the page holds. This task adds a second reader and no new path, table or rule.

- "Random rider" has no drawing of its own: it opens the trip explorer on the map. Trips inside a city and between cities both go through `build` and `legPart` in tripView.ts, so one change covers all of them.
- Simplest because the explorer already draws any list of points dashed, and its hover already follows them. Only the two-point list changes.

Track rule rows: none added or removed. Goals: none touched.

## Changes by place
1. **`stationWalks.ts`, new `walksOf`**: given the network, answers the points from one station to another, in the direction asked, or null where no row exists. The lookup by pair and the turning round move here from `walkFrom` inside `TransferBubbles.sync`.
2. **`transferBubbles.ts` `sync`**: reads through `walksOf`. Its texture, lengths and two-point fallback stay as they are.
3. **`tripView.ts` `build`, `legPart`**: a walk leg takes the stored walk, else today's straight line. `walksOf` is made once per `build`, and only when a route has a walk leg.
   - The stored walk runs between platform middles, and rides end at the stations' dots. The dots are kept as the first and last point, so the line has no gap. The two differ at a dead end, where the dot is at the track's end: the dashes may then double back over at most half a platform.
4. **`docs/ui-trip-explorer.md`** "On the map": "walks dashed and straight" is rewritten. One raw changelog item.

## What stays straight, and why
- **Changes over the street** (stations within 300 m that are no complex), and a BRT station or connected bus stop joined without a passage: there is no white between them.
- **A pair with no walk stored**, such as a platform that only touches its building's edge (16 of 2,694 directions on the big save).
- **From home to the first station and from the last station to the place**: these are not changes, and no path is known.
- **A station missing from the drawn network** (just removed, or none drawn yet): straight, as now.

There is no zoom rule. Zoomed out, the bends are a few pixels.

## Readers
- `stationWalkRows`, `stationWalkPts` (tree `walkways`): app/src/map/transferBubbles.ts:139 (kept-or-not test, stays), :210 (moves into `walksOf`). Written at app/src/map/network.ts:324-325.
- `legPart`: app/src/map/tripView.ts:737 only. `build`: app/src/map/tripView.ts:319 only.

## Deletes
- The row lookup and turning round inside `TransferBubbles.sync`, moved to `walksOf`.

## Edit time and derived state
No edit work: the walks are already stored. The explorer already redraws on a new network while a route is shown, and that redraw gains one pass over the rows (1,339 on the big save, 2,345 on real New York). Derived state: none.

## What the player will see
In the trip explorer, also when opened from "Random rider", the dashed line of a change inside a station complex runs along the platform, through the passage or across the building, and along the next platform. Its hover text, minutes and the route are the same.

## Not asked for
Nothing.

## Production files
- `trainworld/app/src/map/stationWalks.ts#*`
- `trainworld/app/src/map/stationWalks.test.ts#*`
- `trainworld/app/src/map/transferBubbles.ts#TransferBubbles`
- `trainworld/app/src/map/tripView.ts#build#legPart`
- `trainworld/docs/ui-trip-explorer.md`
- `trainworld/changelog/next.json`

## Checks
- `stationWalks.test.ts` gains, on its own hand-laid platforms: a stored walk read from either end gives the same points in opposite order, each starting at the station asked from; a pair with no row gives null.
- Done command: `npm run check --prefix trainworld/app`, then `npm run test:ts --prefix trainworld/app src/map/stationWalks.test.ts`.
- One game run on the typical save at zoom 16: a trip that changes inside a complex, shot with the dashes in the white (`twTrip.drawn()` under `?debug=1` gives the walk's points), and transfer bubbles still walking there. If the save has a trip that changes over the street, one look that it is still straight.
- No benchmarks.

## Estimate
About 30 minutes (my estimate, not matched to a finished task). Builder: Sonnet or Gemini Neon, or the T-8729 builder resumed, who knows the code.

VERDICT: simplest
