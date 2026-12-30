# T-8368: walks between stations are measured on the ground, at every latitude

**Call made mid-build, 12-29 20:49 (orchestrator, to t8368):** Review: trainworld/notes/T-8368-review.md in the main copy (Opus, FIX 3); its three points and both missing tests are yours. 1: one shared helper that moves a longitude to within 180 degrees of the frame's lon0 before from_lonlat, used for stations, bus stretches and station_lands; not inside Frame::from_lonlat. Test: a merged pair across 180 with a zone on each side, both station orders, both zones keep their riders. 2 and 3: tolerance about 1e-3, and zone_near's assertion in a test of its own. Also a bus case with a market plane at 60 N, and M101's row may name Plane::step. Then run the new tests filtered (merge, northern riders, 180, bus), compile check and gates. The world data counts (plan, 'What shifts most') as one command I can run; run it yourself on the typical save if cores come within a few minutes, otherwise leave all counts and the full Rust run under Left.

**Call made mid-build, 12-29 22:14 (orchestrator, to t8368):** Second review: trainworld/notes/T-8368-review-2.md in the main copy (Opus, FIX 1). The three points are mended and the tolerance is right. One new fault: a bus stretch that crosses the meridian opposite a zone is wrapped point by point, so it runs round the Earth through that zone and its homes get a stop on the other side. Fix as the review says: treat a stretch as one shape. Convert its first point as now, then keep each later longitude within 180 degrees of the point before it. Stations and the land lookup stay as they are. Test: a stretch crossing lon0 + 180 at the zone's own latitude gives that zone's homes no bus stop, with the zone as the first place and as a later one. Take the temporary counter out: intercity/t8368.rs, its mod line in intercity.rs and the counts section in notes/T-8368.md; its figures are taken already. project stays. Then the filtered tests, compile check, gates. If cores don't come within ten minutes: Code written, with the commands under Left. The full Rust run is the landing's.

**Call made mid-build, 12-29 22:15 (orchestrator, to t8368):** Before you take the counter out, one more count, for world data: Saint Petersburg's real network (city id sai, about 60 degrees north, 814 stations), where the old distances were furthest off. Pack it the way checks/figure-net.mjs packs the saves (target/figures-typical.json and figures-big.json lie there already), then the same count: walks and merges gained and lost, plus the ten longest new merges with both station names and the ground distance. Put the output in notes/T-8368.md. If real networks don't open there within about ten minutes of work, leave it and say so in the report; it doesn't hold the landing. Then take the counter out as the note says.

12-29, split from T-8265. From reading tree stack90; nothing was run. **D** = `trainworld/sim/src/demand/`. Factors are computed from the formula; the shift in riders is not measured.
**Correction.** T-8265's first draft, and the task's text from it, said "measured at New York's latitude". It is the latitude of the first open zone in the registry's order (D`intercity/build.rs` 483, `anchor`). New York is first in that order, so the figures quoted hold in games with New York open. A game with only London open measures London right.
## The fault
Trips inside a zone use a flat plane at the zone's own latitude and are right. Trips between zones put every station in the first open zone's plane (`plane` in D`intercity/exports.rs`), where an east-west metre at another latitude is drawn cos(first zone's) / cos(its own) long. North-south is right. So opening a zone can change walks on another continent.
| With New York open | "300 m" east-west is really | an east-west walk costs, against the truth |
|---|---|---|
| Equator | 396 m | 24% too little |
| 30 N or S | 343 m | 13% too little |
| London (51.5) | 247 m | 22% too much |
| 60 N | 198 m | 51% too much |
## Rule
Every distance between two stations is metres on the ground: the plane's east-west step times cos(latitude there) / cos(the plane's latitude).
## Every place, and what happens to it
| Place | What it measures | Change |
|---|---|---|
| D`kernel/search.rs` 401-459 | the 300 m walk (150 m at a bus stop), walks in a complex, passages, their minutes | the helper; the grid's cells as wide as 300 m is drawn at the farthest latitude |
| D`kernel/search.rs` 325 (`rn_dx`) | platform to platform inside one merged station | ground metres from the start, so its readers stay as they are |
| D`api/service.rs` `merge_stations` | stations within 100 m are one | the helper, same grid rule |
| D`busmerge.rs` `groups`, `walks_of`, `nearest`, 724 | bus stops within 500 m are one; walks of merged stops | the helper, same grid rule |
| D`kernel/subzones.rs` `LineSlots::round` | a line's length, when a zone has too many lines to keep all | the helper, after the short way round |
| D`intercity/exports.rs` `zone_near` | the 6 km zone nearest a clicked point (always New York's plane) | great circle (`chord_km`), as zone pairs already are |

**Right already:** catchments, walks from home and rides to a station (`set_access` uses each zone's own frame); zone to zone distances (great circle); fares and ride minutes (from the track); the app's rules and rings, bus connections, passages and complexes (`groundDist`, `metresBetween`). **Goes:** the old measure, with no switch. Turned down: a better latitude for the one plane, since one network can span Spain to Norway.
## Steps (60-75 min, Astra, Opus review: demand)
1. **D`network.rs`:** `Plane`, the plane's latitude or none, with `step(a, b)` in ground metres at the pair's mean y. With none it is today's subtraction to the bit. `Network` carries it; `Service::build` takes it, `period_net` hands it on. `DemandApi` and a closed world give none, `IntercityApi::set_network_in` the market's anchor.
2. The six places above. Then grep `st_x`, `st_xy`, `px`, `stop_xy` in `sim/src/demand` again: a pair subtracted without the helper is a miss.
## Tests that fail today
- `kernel/tests.rs`, in M102's test, with the plane at 40.758: 266 m east-west at 60 N is a walk, 350 m on the equator isn't; north-south alike at both; no plane, today's numbers. `api/tests.rs`, in M98's test: 90 m east-west at 60 N is one station, 120 m on the equator two.
- `intercity/tests.rs`: two zones at 60 N, lines joined by a 266 m walk, have the same riders with and without a zone at 40 N open before them.
## Done when, saves, speed
Done when those pass and no pair is measured without the helper. Nothing is stored in a save; an old one gets the new figures when its trips are calculated. An edit costs a cosine per near pair, and the number of merged stops shifts a little: `edit-work.mjs`, typical, then big.
## What shifts most, and what world data gets
- **Most:** games with a first zone far from the network's latitude, where riders between zones change between stations 200 to 300 m apart east-west, in no complex. In the far north with New York open, that change becomes possible; near the equator one of 300 to 396 m is lost and other east-west changes cost up to a third more. By how much riders move isn't known. Near the first zone's latitude: about nothing. Trips inside a zone: unchanged.
- **The builder gives** (one-off count on `figure-net.mjs`'s network, typical and big): the first zone's latitude; walks and merges gained and lost, by latitude band. **The landing gives** `agent_cargo.py figures --player` against master on both: riders between zones, the five lines and stations that move most. If neither save has much track over 50 degrees with a southern first zone, add one that does. Over 1% on most lines is world data's call.
## After the check (this wins over the steps, notes/T-8368-check.md)

- **Grids keep their cell size** (300, 100, 150 m) in both directions. Station `a` asks the cells `dx` in -rx..=rx with `rx = ceil(scale_x at a)` and `dy` in -1..=1, so one far northern station never widens the search in a dense city.
- **`search.rs`, the reader of `rn_dx`/`rn_dy`:** never mix ground and plane meters. Measure from the plane points with `plane.step` and take off the ground offset, or keep all of it in the plane until the last step; a test at 60 N for it.
- **`zone_near`** gets `(x, y)` in the out frame, which `Market` doesn't keep: store `out_frame` on `Market` and convert, plane distance when there is none (closed-world tests). `intercity.rs` and `intercity/build.rs` belong to the production files.
- The function in `subzones.rs` is `LineSlots::new`. The new test in `intercity/tests.rs` cites demand-market.md "Distances and the regional API".
- **Over 180 degrees too (track lead, 12-29; Anita keeps the gap round the Earth there):** the one distance helper takes the short way round, and the grids of walks and merges look at the cells on the other side of 180. A test: two stations 200 m apart on either side of 180 get the same walk as the same pair at 100 degrees, and a pair 400 m apart gets none. No cost for a network away from 180.
- World data (12-29) agrees with the rule; no refit or rebuild. It gets the builder's counts and the landing's riders on both saves before the landing, with one more case: a save over 50 degrees north whose first open zone lies far south. Trips within one zone stay the same to the last digit (a test). Not landed while its big run works.

## Production files
- `trainworld/sim/src/demand/network.rs` (`Plane`, `Network`)
- `trainworld/sim/src/demand/kernel/search.rs` (`build_graph`)
- `trainworld/sim/src/demand/kernel/subzones.rs` (`LineSlots::new`)
- `trainworld/sim/src/demand/api/service.rs` (`merge_stations`, `Service::build`)
- `trainworld/sim/src/demand/api/setup.rs`, `trainworld/sim/src/demand/api/pass.rs`
- `trainworld/sim/src/demand/busmerge.rs`
- `trainworld/sim/src/demand/intercity/setup.rs`, `trainworld/sim/src/demand/intercity/exports.rs`, `trainworld/sim/src/demand/intercity.rs`, `trainworld/sim/src/demand/intercity/build.rs`
- `trainworld/docs/demand-market.md` (distances), `trainworld/docs/demand-rules.md` (code column)
