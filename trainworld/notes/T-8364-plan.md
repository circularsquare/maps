# T-8364 (T-8333 package I): dragging a selection box doesn't work out every point again

12-29, from reading master (f9a3e75a5), CPU profiles of Anita's save (`artifacts/trainworld/scratch/t8267`, build 464ba0490) and her recording. No new run. "I" is new: the raw scan has the row (map-a-d.md, `within`), the checked table left it out as a rare tool.

## What exists

With the Select tool, each frame of a box drag asks `within` (map/blueprintBox.ts:614) what lies inside. It goes through all pieces, works out where each end's handle is drawn (`nodeHandleLocal`, map/movePlan.ts:122) and puts it on the screen.
- Replay, flat map: 146 frames, 24 ms each, 52 at most. Of the 3,515 ms, `within` is 3,141: 2,891 for the points, only 100 of that for putting them on the screen. Stations take 1 ms a frame.
- Her recording: the tool was out for 11 s and gave 36 gaps over 50 ms, 3.0 s in all. That is 1% of all her slow time, but the most per second of any tool. Slow frames name the box 11 times (0.4 s, 37 ms each) and the tool's own pointer handler 25 times (0.7 s, 27 ms each).

That second handler, with a pick, asks the same handle place for each picked point: at each pointer move (`nodeAt`) and each map frame (`place`), both through `handle`. That this is its cost is inferred.

## Rule

Where a handle lies on the map is worked out once for a network. A pointer move or a map move only puts it on the screen.

## What is kept, and what drops it

Kept while a box is dragged: per visible piece its id and two point numbers, per point its handle's place in local units. Kept with a pick: the same for its movable points. Never a screen position, so moving, zooming or turning the map can't make it old.

| Must drop it | How it is seen |
|---|---|
| Edit, undo, redo, side flip, load, new game | another `world` object or another drawn network (`renderer.net`) |
| An edit shown at its click, before its network | `clickMap`'s patched network, which `slotLines` reads: another object |
| Planned moves | they are in `world` |
| Hidden levels, kinds, blueprints | `hidden.v` |
| A move of the draw anchor | `anchor().version` |
| Another pick | the pick object, as `movableOf` does |
| The end of the box, Esc, another tool | the box's points are thrown away |

Theme changes nothing here. Stations are read live each frame, with `stationHidden`, as now.

## Steps

1. **map/areaPoints.ts** (new, no DOM). `areaPoints(w, net)`: the pieces `within` would look at (`edgeOff`, `edgePts`), in the world's order, and the handle place of each end, in typed arrays. `pickPoints(w, net, nodes, byNode)`: base and handle place of each movable point. One function `drawnKey(w, net)` gives the objects and numbers in the table, and both compare it.
2. trackStrokes.ts: export the two networks `drawnAs` reads (shown, patched) for that key.
3. **blueprintBox.ts `within`** takes the box's points: each point on the screen once, `insideBox`, then pieces with both ends in. The same lists in the same order, `onlyOneKind` after it as now. `startBox` begins without points, `finish` and `cancel` drop them. The first frame costs what each costs today.
4. **`handle`** reads the pick's kept base and handle place. During a drag of the pick the base moves by `dx, dy` as now, and the handle keeps its offset from it.

**Not chosen:** asking `nodesNear` for the box. A box over a city still holds most of the points, and on the globe or a tilted map its shape on the ground is not a square.

## How it is shown to hold

Under `?patch=check`, each box frame works out `within` the old way too, and each `handle` its place, and compares (`sameBuilt`, console error). The check calls `nodeHandleLocal` directly, so there is no second copy of the rule.

## What could break, as a player would see it

- **The box picks a piece that was just deleted, or misses a new one**: a network that arrives during the drag. It is a new object, so the next frame starts over.
- **A square stays behind after a planned move, a Ctrl+Z or hiding a level**: the pick's key. Test each.
- **The box picks track on a hidden level**: `hidden.v`.

## Tests

map/areaPoints.test.ts, with the fake overlay of crossoverPick.test.ts: a box over 20 pieces, moved five times, looks up each handle once; the same picks as the old way for a plain, a double and a planned piece and a flyover; each row of the table gives new points. The old way, asked beside it in the test, looks each up five times.

## Done when

One replay of the box drag on the big save: calls of `nodeHandleLocal` per box frame after the first are 0 (now one per visible point), and with a pick of 100 pieces 0 per pointer move and map frame. The picks are the same, no console errors with `?patch=check`, flat and globe.

Docs: none, no rule changes. Commands: `node trainworld/checks/ts-test.mjs <tree>/trainworld/app/src/map/areaPoints.test.ts`, `npm run check --prefix trainworld/app`. No Rust. Sonnet, 2 h. T-8357 (planned) also changes movePlan.ts and overlay.ts, which this one doesn't.

## Production files

- `trainworld/app/src/map/areaPoints.ts` (new)
- `trainworld/app/src/map/areaPoints.test.ts` (new)
- `trainworld/app/src/map/blueprintBox.ts`
- `trainworld/app/src/map/trackStrokes.ts`
