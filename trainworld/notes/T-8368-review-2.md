I read the code only and ran nothing. The three points are mended, but the mending of point 1 adds a new fault for bus stretches. That is the one fix.

## Fix

**1. A bus stretch that crosses the meridian opposite a zone now runs straight through that zone.**
- **Where:** `sim/src/demand/intercity/setup.rs:416-418`, using `group_projection` (`intercity.rs:1001-1015`).
- **Cause:** each point of a stretch is wrapped on its own. If a stretch crosses `lon0 + 180` of a zone's frame, one point lands near +20,000 km and the next near -20,000 km. `polyline_dist` (`kernel/access.rs:97`) then measures to a segment drawn right round the Earth at that latitude. Every home within 500 m of that latitude counts as beside the route, and `add_bus_access` (`access.rs:321-341`) lists the stop at up to 600 m.
- **Not on master or in the first version:** there the equirect conversion didn't wrap, so a stretch stayed in one piece. It could only break at the real 180, which track can't cross.
- **A player's path:** open Guadalajara (pack `gud`, centre -103.2783, 20.6292) and Khamgaon, India (pack `kho`, centre 76.566, 20.7039). Run a bus line east from Khamgaon across 76.7217 E, about 16 km out, at a latitude where Guadalajara has homes.
- **What goes wrong:** homes in that band of Guadalajara get the Indian stop as their nearest.
  - `set_access` drops it afterwards because it is on another landmass (`setup.rs:442-452`). By then it has used one of the two bus places a home has (`BUS_SLOTS`, `access.rs:91`), so the home loses its second real stop for trips between zones.
  - Two such stops take both places, and the home loses its buses for those trips.
  - If the stop has no open site within 20 km, its land is unknown. It is then kept, and residents can board in India.
- **The first zone has it too:** the shortcut at `intercity.rs:1006` keeps a point just inside the half width and converts the one just past it.
- **Simplest mend:** treat a stretch as one shape. Convert its first point as now, then keep each later longitude within 180 degrees of the point before it. Stations and the land lookup stay as they are.
- **Test:** a stretch crossing `lon0 + 180` at the zone's own latitude gives that zone's homes no bus stop. Run it with the zone as the first place and as a later one.

## The three points

| Point | Mended | Would its test fail before? |
|---|---|---|
| 1. Merged pair across 180 | Yes, for stations and land lookup | Yes, on the first version, in both station orders: the side whose copy wasn't kept sees the station about 360 degrees away, so its rail trips are 0 |
| 2. Rider tolerance | Yes | It was a test fault. The new test still fails on master: 266 m is drawn as about 407 m, so the walk and all riders vanish |
| 3. `zone_near` in its own test | Yes (`intercity/tests.rs:998`) | It fails on master (715 m drawn, over the 600 m limit). It passes on the first version, as it should, since that code was already right |

- **Bus case at 60 N** (`busmerge/tests.rs:412`): sound. 400 m is drawn 606 m, so the pair would not fold under the old measure. It passes on the first version because it fills a gap in the tests.
- **Not proven by any test:** the land lookup and bus stretch halves of point 1. Every place in the 180 test has the same land code (0) and there are no buses. The land lookup reads correctly. The bus half is where the fault above sits.

## The tolerance, 1e-5 to 1e-3

This is right, and it hides nothing that matters. With the 40 N place first, the 60 N stations are stored about 0.1 m off, because f32 steps are 0.25 m there. That moves riders by roughly 1e-4. By my estimate 1e-3 equals an error of well under a metre or so in the walk, and the fault it guards against removes the walk entirely. The kernel test still holds the walk itself to 1e-4 minutes.

## Checked, no fault found

- **Single zone:** with one open zone, stations inside the half width are returned untouched, so access is the same to the last digit. Trips inside a zone have no plane and keep the old operations.
- **Several zones:** the added wrap can change a longitude's last bits, about a nanometre. That could flip a last f32 digit very rarely, with no visible effect.
- **Closed worlds:** the helper returns nothing, as the old `a != f` test did in effect.
- **Zone lookup:** `chord_km` is accurate at short range and doesn't care which copy of a longitude it gets. The app passes the point in the market frame and compares only the returned distances (`demandQueries.ts:1159-1172`), so ground metres fit its limit better than before.
- **Station grid:** it is rebuilt from the converted stations in each zone's frame, so the wrap doesn't upset it.
- **Counter:** when `intercity/t8368.rs` goes, take its `mod` line (`intercity.rs:1277-1278`) and the counts section in `notes/T-8368.md`. `project` stays, as `exports.rs:233` uses it.
- **Simplicity:** one shared conversion is still the simplest model. The fix only changes what it is applied to: a whole stretch instead of loose points.

VERDICT: FIX 1
