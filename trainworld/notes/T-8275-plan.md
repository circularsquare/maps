# T-8275: a held train's next stops count from where it stands

12-29, read on master 567a3631f; nothing was run. Most of the task is done or not worth doing. One wrong number is left, in the train panel, and it is easier to meet than the case Anita saw.

## What master does today
- **The one place that knows** is `map/trainGuard.ts`: `guard.lag`, the seconds each trip is drawn behind its timetable, read through `renderer.tripLag(i)`. The map, clicks, the hover, following a train, the speed dial and the panel's "Next stop" all read it. A held train stands, and the dial says 0.
- **The panel's "Next stops" list doesn't.** `TrainStops.tsx` takes `clock.now() - dep` as the time into the trip. For a train held 6 minutes every time in the list is 6 minutes too short. Once the hold is longer than the ride, it says "<1 min" while the train stands still, for the first stop and then for the ones after it.
- **When a player meets it:** any held train with its panel open. On single track two trains take a stretch in turn, and one can stand "about a run time late" (`docs/ui-map.md`, "Taking single track in turn"). Behind another line's train at a shared end it is the same fault.
- **Anita's case** (a 15 minute hold at a platform two lines share, 12-12) should be rarer: since T-7106 (12-20) a headway line's spare time goes to the end with room for it. It can still happen where neither end has room, and shorter holds where two lines' headways differ. T-7791, T-7911 and T-8327 didn't change this.

## The timetable stays as it is
`TrainTable.tsx#colClass` grays a train's column once its planned departure has passed, held or not. Leave that:
- It is the plan for the whole day, as on a printed timetable. A late train doesn't change it.
- The hold exists only in the drawing, for trains in or near the view (on single track, for the whole line in view). Pan away and `lag` runs down at 0.3 s a second. A mark in the timetable would come and go with the camera.
- To make it true everywhere the sim would have to hold trains itself, which changes trip times, riders and money. One sighting doesn't justify that.

## The rule afterwards
**Every time the train panel shows counts from where the train is drawn.**

## Step
`TrainStops`: `now` is `clock.now() - dep - lag`, with `lag` from `renderer.tripLag(trip)`. The component already has the trip's index (`trip`) and the renderer (`live.overlay`). `reachAt` and the period read for each stop follow from `now`. No new words, no new prop, nothing stored.
- A held train makes its delay up by running up to 30% faster, so it arrives a little sooner than the list says. The next minute's redraw corrects it.
- A train that isn't held has lag 0: the same list as today.
- A dropped train (over 20 minutes late) has no list: `tripAt` gives nothing, as today.

**Cost:** one array read each time the open panel redraws (once a game minute). Nothing per frame or clock tick, whatever the size of the network. Production lines: one changed, at most one added.

## Proof
- `npm run check --prefix trainworld/app`.
- One game run with `checks/play.mjs` on the typical save, zoomed to a line with single track: find a trip in view with `guard.lag` over 120 s, open its panel, pause. The first time in the list must be the time its profile takes from where it stands to the stop. Master shows that minus the lag, or "<1 min". Give both, and one screenshot. If no train there is held that long, use the scene in `checks/t2980-terminus.mjs` without a terminal (7 of 15 arrivals held, 16 s on average), and compare in seconds.
- No new test: one subtraction, and `networkEval.test.ts` already covers `lag`.

## Docs and changelog
- `docs/ui-inspectors.md`, "Next stops": add that a held train's times count from where it is drawn.
- Changelog, one raw item: "The train panel's times to the next stops are right for a train that is waiting."
- No in-game string changes. Stops and waypoints: waypoints aren't in the list, nothing to do.

## Worth it, order, cost
Yes, for one line. Then close T-8275 with the timetable part refused for the reasons above. Waits for nothing; no tree changes this file. Astra, about 20 minutes.

## After the check (this wins over the steps)

- `checks/t2980-terminus.mjs` no longer exists. Take a scene from docs/test-scenes.md; if no train is held in two runs, stop and report the shape you need.

## Production files
- `trainworld/app/src/ui/inspector/TrainStops.tsx#TrainStops`
