# T-7556, first part: a platform circle warns when its stop would break the line

Written 2026-12-26 by the track lead, against master 1e8f3d3db, from the code and one read of the hover's answer on Anita's Krakow save. One landing, Claude Sonnet, about 45 min. P2, in 0.5.2 if it is ready. The rest of T-7556 (a broken line, Shift) stays open.

## Why

Exact stops are only clicked on platform circles. On Anita's Krakow Line 1, a click on Dzialkowcow's northbound platform leaves the line "Broken, No route near Dzialkowcow", and the hover only says "Add a stop at this platform". A station's own marker already warns (T-7845). `words` in `stopMarkers.ts` asks for the warning only where `side === null`, so a circle never has it.

## What the player sees

The circle's hover gets the red last line the station marker has: "Unreachable stop. The line will not run if this stop is added." No new strings. The click still goes through (T-7726).

| Click on a circle | Hover |
|---|---|
| adds a stop, and the line then has no route | the red line |
| moves the stop to this platform, and the line then has no route | the same red line. It says "added" where the row above says "Move"; fine for a rare case |
| takes a stop off | nothing new. The text would be wrong there, the station marker says nothing either, and taking off always works (R35) |
| "Turn back on any platform" | nothing: it only gives the line more to choose from |
| would bring up the crossover offer, or costs more than there is | nothing: the stop can be reached |
| refused (one-way track, tram track) | its reason, as now |
| the line is already broken, has no stops, or has no other station than this one | nothing, as on the station marker |

By touch, with Shift held, and on the circle just clicked, no route is asked for, so nothing changes.

**The circle's own look stays.** Grey means a click is refused, and this one isn't. The answer is also only known for the circle under the pointer, so a color would come and go.

**Waypoints: not here.** A waypoint can break a line too, and T-7781 gives waypoints and stops one hover. This adds no second path for it to undo: the warning stays in `unreachable`, which T-7781 already takes over.

## The change

1. `lineToolAhead.ts`, new `leavesNoRoute(target: PathTarget): boolean`: the answer held for that target has a tail (`pathTail`) whose rows are only their header, `rows.length === 1`. **No tail is not "no route"**: `put_tail` leaves it out for the offer, for missing money and for a refusal. So don't use `!routeRows(...)`, which is true for those as well.
   Read on the Krakow save: Dzialkowcow northbound gives why 1, 0 edges, rows `[0]`; the five platforms in use give 36 to 41 edges and thousands of numbers.
2. `stopMarkers.ts` `unreachable(id, side, place)`: for a circle, find it in `plats`; null where it is on and doesn't stand in for another station (`platOn`, `platStandsIn`), where it is `against`, where `place === ANY_PLACE`, where every stop of the line is this station, or where the line is broken. Else `stopMarkers.breaksLine` if `leavesNoRoute(this.platTarget(...))`. The station marker's branch stays as it is.
3. `words` calls it for both, and puts it last as now. The tag is already worded again when the answer comes (`recordPlatReach`), and the read stays held while the station's other circles are asked, so nothing else has to change. No extra question goes to the worker.
4. `docs/ui-building.md`, the paragraph with "Unreachable stop": it holds for platform circles too, with the offer and moving as above. `context.json`: `stopMarkers.breaksLine` is also on a platform circle's hover.

## Check

Typecheck, and one game run in your own Vite with `scratch/try0ceb/krakow.save` (Line 1 by the name filter, Edit stops; `dd.js` there shows how the tester got to it):
- Dzialkowcow's northbound circle: the red line, one picture. Click: the line is broken, as before. Undo.
- A circle in use: no red line.
- With automatic crossovers off, on a new line where the second stop brings up the crossover offer: hover that circle, no red line, then click: the offer comes.

No changelog item: T-7845's, in the same update, covers it. No unit test (one condition over an answer the run shows), no benchmark. **Stop and report** if the red line shows on a circle whose click leaves the line running, or if it needs a change in the sim.

## Production files

- trainworld/app/src/map/lineToolAhead.ts#leavesNoRoute
- trainworld/app/src/map/stopMarkers.ts#words#unreachable
- trainworld/app/src/i18n/context.json
- trainworld/docs/ui-building.md
