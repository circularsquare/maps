I read the code only and ran nothing. The distance rule is right everywhere it is used in the market graph, but one bug at 180 degrees and two test faults need fixing first.

## Fix

**1. Merging across 180 can cut off one side's residents, and which side depends on input order.**
- **Where:** `sim/src/demand/api/service.rs:123` (`add_x`), read at `intercity/setup.rs:415-418` and `intercity/market.rs:319-320`.
- **Cause:** a merged centre keeps the first member's copy of x. `set_access` then turns it into a longitude and calls the zone frame's `from_lonlat`. For equirect frames that does not wrap (`shared/frame.rs:171-174`; only Lcc and Merc call `wrap_lon`).
- **Place:** Taveuni, Fiji, which 180 degrees crosses. Take two stations on separate lines, 40 m apart, at 179.9998 and -179.9998. No track has to cross the line, so the closed seam doesn't prevent this.
- **On master:** the two are never merged, so each serves the residents on its own side.
- **In this tree:** they merge at about +180 if the 179.9998 station comes first. A zone whose frame is centred at -179.9 then sees the station 359.9 degrees away. Its residents lose all access, and trips between zones from there drop to nothing. If the other station comes first, the other side loses access instead.
- **Land lookup:** `station_lands` has the same fault, so the merged station's land comes out unknown or wrong.
- **Fix:** before each group's `from_lonlat`, move the longitude to within 180 degrees of that frame's `lon0`. Use one helper for the stations (`setup.rs:416`), the bus stretches (`setup.rs:423`) and `station_lands` (`market.rs:320`). Don't put the wrap inside `Frame::from_lonlat`: `Plane::columns` relies on the station plane breaking at 180, not at `lon0` + 180.
- **Also fixed by this:** unmerged stations just across 180 from a zone already have no access on master.
- **Not checked:** which open zones the registry has there.

**2. The northern rider test will probably fail on correct code.**
- **Where:** `intercity/tests.rs:1020`, tolerance `north * 1e-5`.
- **Cause:** with the 40 N place first, stations at 60 N sit at y = 2,223,901.605 m. f32 steps there are 0.25 m, so they are stored at .5, about 0.105 m off. With only the northern places open, y is exactly 0.
- **Effect:** the residents are at the exact station point, so each end gains about 0.0014 minutes of walk, or 0.002 weighted. At a beta near 0.08 to 0.1, riders shift by roughly 1e-4, about ten times the tolerance.
- **Fix:** use about 1e-3. That still catches the fault, because on master the walk is drawn 407 m long and disappears.

**3. The same test fails on master for the wrong reason.**
- **Where:** `intercity/tests.rs:1007-1009`.
- **Cause:** on master the click is drawn about 715 m from the zone, over the 600 m limit. `zone_near` returns an empty list and `near[1]` panics during the first `riders` call, so the rider comparison never runs.
- **Fix:** move the `zone_near` assertion into its own test, or put it after the rider comparison.

## Tests

- **M98 and M102 cases:** these are sound. 90 m at 60 N is drawn 136 m, and 120 m at the equator is drawn 91 m, so both give the wrong answer under the old measure. The 40 m platform case catches mixed or doubled conversion.
- **Missing, most important:** a merged pair across 180 with a zone on each side, run in both station orders, where both zones keep their riders. It would catch item 1. The present 180 merge test (`api/tests.rs:1101-1104`) only checks that the centre is near the first member.
- **Missing, second:** any bus case with a market plane. Every `busmerge/tests.rs` case uses `Plane::default()`, so `groups`, `walks_of`, `nearest` and `out_pairs` are untested at 60 N.

## Checked, no fault found

- **Metres:** I found no station pair in the market graph still in plane metres, and none converted twice. `rn_dx` is ground metres from the start, and `from_platform` subtracts it from a ground step. `split` and `near_share` still use plain subtraction, but only with a local pack's own cells.
- **Grid reach:** the search widens by `ceil(scale)` at each station. A pair straddling a whole-number scale could be missed only within about a centimetre of the limit.
- **Grid cost:** with New York first, 85 N needs 19 columns by 3 rows, and stations at or below New York's latitude keep 3 by 3. One northern station does not widen the others' searches, so 5,000 stations is fine.
- **Trips inside one zone:** with no plane, `step`, `from_platform`, `add_x` and `columns` do the old operations in the old order, so results match to the last digit.
- **Kept results:** `same_layout` compares the plane, so kept access and periods are dropped when the first zone changes. I did not trace the app's own caches.
- **`out_frame` replacing `ground`:** the condition is the same at every use.
- **Docs:** the demand-market and M98/M102 text agrees with the code. The M101 row (500 m bus groups) could also name `Plane::step`.
- **Simplicity:** one shared step function is the simplest model that works here. Item 1 needs one shared conversion, not another repair stage.

VERDICT: FIX 3
