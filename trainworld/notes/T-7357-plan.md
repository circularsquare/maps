# T-7357 plan

**Call made mid-build, 12-21 11:25 (orchestrator, to t7357):** The first build failed its review (artifacts/trainworld/review/t7357-neon-review.md); findings 1-3 are real. The plan is rewritten and checked: read trainworld/notes/T-7357-plan.md on master (C:/Users/anita/projects/maps/trainworld/notes/T-7357-plan.md), and build that. In short: hand_stops gets its own 120 m reach in the sim, the app reads that number, ordinary clicks never send exact, and there is no save conversion. First rebase: node trainworld/checks/agent-tree.mjs rebase t7357. The rebase commits your first build, so take the pinning out of it. Do not skip the held-save count in the plan; stop and ask if a line with boarding marks changes its stops.

**Call made mid-build, 12-21 11:33 (orchestrator, answering t7357's question 1):** Agree: when another line's stop lands within 120 m of a station the line can stop at, skip that snap and keep the stop where the player clicked, with the transfer tag if it applies. Use the same can-stop-at call and the same 120 m the sim uses, and add one app test for it. Question: "T-7357 revised plan edge case: click 155 m from station, other line projects to 110 m, sim would capture a 60 m snap to that stop and move it to station, contradicting tag and click. I would exclude such a bus snap when its projected point is within 120 m of a stoppable station pass, keep click in place with transfer tag if applicable. Can check only candidate against nearby passes, no world scan. Agree or prefer station tag and snap beyond 120?"

Her words, 12-21: "lower the bus stop snap radius by like 40% its quite aggressive currently".

**Call, 12-21 (orchestrator, after the failed review, Neon's diagnosis and Opus's check):** ordinary clicks are no longer pinned (that part of the 10:52 mid-build call is withdrawn), and there is no save conversion. The other part stands: 60 m from the click to where the stop lands, another line's stop still within 100 m of the route.

- Premise of the first build: pinning a click can stand in for a shorter reach.
- Observation: false. The app snapped at 120 m while the sim still pulled stops at 200 m, and pinning with `exact` to hide that broke skipped bus stations, the removed first stop and later stations (artifacts/trainworld/review/t7357-neon-review.md, findings 1-3, all real).
- What changes: the sim's own reach for hand-placed stops becomes 120 m, and the pinning goes.

## Model

A hand-placed stop belongs to a station within 120 m of it, the same number in the app and the sim, and `exact` means only a Ctrl or Cmd click.

- `hand_stops` in bus.rs uses a new `HAND_STATION_REACH_M` of 120. `STATION_REACH_M` stays 200 for everything else: automatic stops, `lines_touched`, `reach`, `plan_by`, `set_bus_route`, `routeMeets`, riders' choices.
- The app's snap to a station is 120 m on the ground, read from the sim's constant through the generated app constants (sim/src/app_tables.rs). Ground distance is enough: inside it the app sends the station's own point on the route, outside it the road distance is longer still, so the sim can't join the stop either.
- The snap to another bus line's stop is 60 m, one shared app constant for the stop markers and the bus route tool.
- Keep from the first build: the shared 60 m constant and its uses, the docs. Take out: `pin`, every place that sends `exact` for an ordinary click, and the pinning text in docs/ui-building.md.
- The route's ends still join a station within 200 m, so a stop past an end station would be dropped. On an open route `pickOnRoute` gives no marker before the first stop (unless the start was taken out) or after the last.
- docs/track-and-service.md's hand-stop rule ("within 200 m along the road") says 120 m.

## Old saves

No conversion. An ordinary click beside a station was stored at the station's own point, so it still joins. A stop that a station 120-200 m away took later (a station built nearby afterwards, or a redrawn route) goes back to where the player put it. That is accepted.

Stops' numbers in the boarding marks are read while the save is decoded (`read_lbo2`, `read_laf1`), with the route planned at the new reach. Before reporting, count over the held saves how many hand-placed bus lines come out with a different stop list than on master, and how many of those carry boarding marks. Put both counts in the report. If any line with marks changes, stop and ask, with the save and line.

## What the player will see

When placing or moving a stop on a Manual bus line, the stop goes where they click unless a station is within 120 m (was 200) or another line's stop within 60 m (was 100). A stop placed 150 m from a station stays there. A stop close to a bus station that isn't open to it yet still joins once it is. In an old save, a few stops that a later station had taken may stand on the street again.

## Tests

- Rust: a stop 150 m along the road from a station stays a street stop, one at 100 m joins it; a station built later 100 m from a placed stop takes it, one built 150 m away doesn't; a removed first stop comes back when its place is clicked (when the start is a station's stop, click the station's place).
- App (busStops.test.ts): the 120 and 60 m edges, and that an ordinary click never sends `exact`, a skipped bus station with another station near included; no marker past the end stops.
- Full Rust suite, typecheck, one game run showing a stop placed 150 m from a station staying put.

## Production files

- trainworld/sim/src/track/bus.rs#HAND_STATION_REACH_M#hand_stops
- trainworld/sim/src/app_tables.rs#*
- trainworld/app/src/map/busStopPick.ts#*
- trainworld/app/src/map/busStops.ts#BusStopMarkers
- trainworld/app/src/map/busDraw.ts#*
- trainworld/app/src/map/busStops.test.ts#*
- trainworld/sim/src/track/wasm/bus_tests.rs#*
- trainworld/app/src/game/trackSpecs.ts#* (regenerated)
- trainworld/docs/ui-building.md, trainworld/docs/track-and-service.md, trainworld/changelog/next.json

Edit time: no new scan. Derived state: none. Track rules: none. Changelog: one item.

Estimate: 45 minutes, Astra. T-7358 follows and is no harder: nothing here depends on which stations a plain bus can use.

VERDICT: simplest
