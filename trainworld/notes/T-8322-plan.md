# Placing bus stops shows the distance rings

**Call made mid-build, 12-29 13:10 (orchestrator, answering t8322's question 1):** Leave the game look to us: stop your waiting game, release its claim and report code complete now, with the exact clicks that show the rings (new stop on a road, a stop while drawing a bus line) and what should be seen. Question: "T-8322 code, gates and typecheck ready. Hosted NYC :6167 still waiting for 3 cores after five reload timeouts before startup. I would keep waiting for this game to verify the screenshot. Is the queue expected to clear or should I leave the game check for landing?"

**Call made mid-build, 12-29 13:17 (orchestrator, to t8322):** Neon's review found three things (artifacts/trainworld/review/t8322-T-8322-final-20261229131229477235-neon.md); all three stand. 1) Stops placed by hand on a bus line (map/busStops.ts BusStopMarkers: line tool, editing stops) show no rings: give its snapped ghost spot to the same stationRings, hide them on leave and off the route, and let stationRingStep() read the bus mode as stored, never the last station track. 2) BusDraw doesn't know that the pointer left the map: store that in BusDraw (a leaveMap() called beside the others), so that place() passes null by itself; then the bus branch in tools.ts and the :hover test in busDraw.ts go. 3) Rings depend on the stop being placed (snapped and ready), not on every earlier leg being ready. A waypoint placed by hand still shows none. No game check, we do the look. Typecheck, gates, report.

Anita, 12-29: "while placing bus stops we should show the like distance reference rings, 500m and 1km like tram."

1. Find how the tram stop tool draws its 500 m and 1 km rings around the pointer (radius, look, labels, units, when they hide) and what decides that a tool gets them.
2. Give the bus stop tool the same rings from the same code, around the place where the stop would go (its snapped place, as the tram's does). The general rule: a tool that places a stop shows the rings of its kind; the kind is read from the stored mode, never guessed from size.
3. Both ways to place a bus stop: a new stop on a road, and stops placed while a bus line is drawn. Waypoints and ports stay without rings, as they are; say in the report if the tram tool shows them somewhere the bus has no match for.
4. No new strings. docs/ui-building.md where the tram's rings are described. Changelog, one line: "distance rings show while you place bus stops". Typecheck, gates, one screenshot of a bus stop being placed.

If the rings turn out to depend on something the bus tool can't give, stop and say so instead of drawing them a second way.

## Production files

- `trainworld/app/src/map/busDraw.ts`
