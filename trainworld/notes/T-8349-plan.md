# T-8349: the page's lists after an edit

12-29, read only, no new run. **Verdict: rows 13 to 16 are not worth building, row 12 barely. I would close T-8349.**
A small change for row 12 is below in case the coordinator wants it anyway.

## What each row costs her

Her recording: 982 s, 233.7 s of gaps over 50 ms, 164 edits (99 with the track tool, 27 station, 17 delete, the rest other tools).
The replays are CPU profiles of her save on the version she played.

| Row | In the replays | In her recording |
|---|---|---|
| 12 `followTrack` (game/trackZones.ts) | 5-8 ms after a placed piece | **Measured** (it is a timer of its own, main.ts): 92 times in long frames after loading, 804 ms in all, 0.3% of the gap time; middle one 7 ms, 90% under 16, longest 28 |
| 13 `BlueprintControls`' upkeep (ui/Blueprint.tsx) | 1-2 ms each time, drawing the panel included | not seen apart; at that size it can't be felt |
| 14 `layout`, `layoutOf` (map/stationTool.ts, stationSnap.ts) | 3 and 5 ms, once per new world | first pointer move after a new network, station tool: middle 19 ms, against 21 for later moves. No extra to see (14 moves) |
| 15 `hasInteriorStation` (map/toolDelete.ts) | under 1 ms | first move, delete tool: 11 ms against 15 (11 moves) |
| 15 `lastStationTrack` (map/tools.ts) | did not run: no station had been placed | part of row 14's 19 ms |
| 16 `bundled` (map/trackPick.ts) | under 1 ms | same first moves as above |

"By reading, up to tens of ms an edit" in T-8333-scans.md does not hold: about 7 ms in a task after the state, and up to 5 on the first pointer move, with the station tool only.

## Why not patch them

Each of the five lists is made from nothing for each world, so it cannot be out of date. A patched list can: that is the bug Anita asks us to avoid, and here it would buy 7 ms an edit at most. Row 12 shows the trap. `worldDiff` names the pieces whose row changed, but moving a point can leave a piece's row the same object while its line on the map moved. A list patched from `worldDiff(..).edges` alone would keep the old zone.

Look again if a recording made with T-8340 shows one of these as a part of long frames.

## If row 12 is built: one early test, no new list

**Rule:** a piece's zones stay while its drawn points are the same object.

What exists: `byEdge` keeps each piece's zones with what they were worked out from (number of points, length, both ends' places), and each pass compares those for every piece, looking up two points of the network for each. An edit sends new points only for the pieces it changed; `mergeNet` puts the old arrays back for the rest.

Steps
1. `EdgeZones` also holds `pts`. In the loop: when `net.edgePts.get(e.id) === k.pts`, take `k` without looking up its ends or comparing. Otherwise today's comparison runs, and on a match only `k.pts` is replaced.
2. Nothing else: the sets of zones are still made from all pieces in every pass, with `built` and `off` read fresh.

What is kept: `byEdge` alone, as now. What must drop or redo an entry:

| Change | How it is seen |
|---|---|
| Piece placed, reshaped, or its end moved | new points object, then today's comparison |
| Undo, redo | the same |
| Piece deleted | not in the pass, so not in the next `byEdge` |
| Constructed, switched on or off | read fresh each pass, not kept |
| Load, new game | a whole network has new points objects, then today's comparison. `addOpened` still runs every time |
| The draw anchor moves | the same |
| Zone outlines arrive | `byEdge.clear()`, as now |
| Side flip, hidden levels, theme | not read here, so nothing |

`?patch=check`: after each pass, work out every piece's zones again with an empty `byEdge` and compare each piece's zones and both sets; a difference is `console.error("T-8349 check: …")`. The pass from nothing must not touch `trackZones`, `addOpened` or `missingRealms`.

**What could break, as a player would see it:** a zone that track reaches stays a dot, or its realm stays hidden, until the next load.

**Tests**
- New `trainworld/app/src/game/trackZones.test.ts`, citing docs/zones.md "Track": one row of the table each, with a small network and made-up outlines; the count of end lookups after one edit is that piece's only.
- `npm run test:ts --prefix trainworld/app src/game/trackZones.test.ts`, `npm run check --prefix trainworld/app`.
- One game run with `?patch=check` on the big save in checks/player-saves.json: place, reshape, undo, delete, construct. No console error.

**Done when:** after one placed piece on that save, ends are looked up for the pieces the edit changed and no others (master: for all).
How much of the 7 ms goes is not known: the pass over all pieces stays. I would guess about half.

**Docs:** docs/zones.md "Track", one sentence.

## Order

This touches no file of T-8336 (tools.ts, trackSnap.ts, nodeDrag.ts and more) or T-8337 (pick.ts, gradeMarks.ts, trackHover.ts and more), so it can go at any time. Rows 14 to 16 would have needed tools.ts after T-8336; without them there is nothing to wait for.

## Production files

- `trainworld/app/src/game/trackZones.ts`
