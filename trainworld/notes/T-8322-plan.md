# Placing bus stops shows the distance rings

Anita, 12-29: "while placing bus stops we should show the like distance reference rings, 500m and 1km like tram."

1. Find how the tram stop tool draws its 500 m and 1 km rings around the pointer (radius, look, labels, units, when they hide) and what decides that a tool gets them.
2. Give the bus stop tool the same rings from the same code, around the place where the stop would go (its snapped place, as the tram's does). The general rule: a tool that places a stop shows the rings of its kind; the kind is read from the stored mode, never guessed from size.
3. Both ways to place a bus stop: a new stop on a road, and stops placed while a bus line is drawn. Waypoints and ports stay without rings, as they are; say in the report if the tram tool shows them somewhere the bus has no match for.
4. No new strings. docs/ui-building.md where the tram's rings are described. Changelog, one line: "distance rings show while you place bus stops". Typecheck, gates, one screenshot of a bus stop being placed.

If the rings turn out to depend on something the bus tool can't give, stop and say so instead of drawing them a second way.

## Production files

- `trainworld/app/src/map/busDraw.ts`
