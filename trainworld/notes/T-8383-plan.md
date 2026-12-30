# T-8383: the station tool checks only the track near its box

App logic, one file, about 15 lines. Sonnet, about 25 minutes. From reading master 12-29; nothing measured.

## What happens now (map/stationTool.ts)
The ghost is laid again on each pointer move (`toolMarks.ts:331` `stationGhost`, `boxParts`). Two places go through every piece:
- **Past a loose end:** `boxParts` filters all of `w.edges` for the pieces at that point. Once per move.
- **Over one-way single track, also mid-piece:** `outsideSide` hands `stationOutside` (stationSide.ts) a lookup `others` that filters all pieces, once per piece it walks along the track: up to 64 pieces or 3 km. This is the larger one, and T-8336's review did not name it. (Two-way single track returns early.)

The review's third one, all line segments when a point has several pieces, isn't a pointer move: the station tool never snaps to such a point (`nodes &&= !station`, and `danglingEndSnap` takes only points with one piece). It runs once after a station is placed. Leave it, it decides which piece the box follows.

## Rule
What touches a point is read from the list the tool already keeps, never searched for.

## Change
- One helper in stationTool.ts, `piecesAt(tk, w, node)`: the ids in `layout(tk, w).byNode.get(node)`, each once (a loop has its id twice), as pieces through `edgeOf(w, id)`. The snap builds `layout` on the first move after an edit already, so this adds no new pass.
- Use it for `candidates` in `boxParts` and for `others` in `outsideSide` (which still leaves out `h.edge`), and `edgeOf` for the `edges.find` in `outsideSide`'s `way`. The order stays that of `w.edges`.
- `layout` is kept by the world's `version`. Edits still waiting raise it by thousandths (`clickMap.ts`), and `boxParts` reads the same `clickWorld()`, so a piece drawn or undone a moment ago is seen.

## Orders of events to keep
1. Undo of the piece while the pointer rests past its end: no ghost, no error (the `ends.every` guard stays; an id without a piece must reach it, not be dropped).
2. A second piece joined to the loose end by a waiting edit: the next move finds both.
3. Blueprint moves (`plannedMap`) share the version: they move points, never which pieces meet. Fine.

## Tests
- New `map/stationNear.test.ts`, comment citing docs/ui-map.md (the paragraph on which side one platform lies, line 646). On a network of 2,000 pieces, a chain of 10 one-way singles ending in a double: `outsideSide` and the box give the same side and ways as a plain filter does, and after the first call no pass over `w.edges` (wrap the array's `filter`, `find` and iterator, count 0). With orders 1 and 2.
- `npm run test:ts --prefix trainworld/app src/map/stationNear.test.ts`, `npm run check --prefix trainworld/app`, one game run: station tool past a loose end and along one-way single track, a screenshot of the ghost at each.

## Done when
Ten moves past a loose end and ten along one-way single track make 0 passes over all pieces after the first, and both boxes stand where they do on master.

## Production files
- `trainworld/app/src/map/stationTool.ts` (no running builder has it: checked t8336, t8337, t8351, t8357, t8390)
- `trainworld/app/src/map/stationNear.test.ts`
