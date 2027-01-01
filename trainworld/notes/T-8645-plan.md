# T-8645: a city's far stations start their search where the last one ended

For after 0.6. Written against master after T-8626 (`ring_buckets`, 46adfa2be) and T-8614's islands (`island_at`, 9e1e21a3d). Mended after the check (`T-8645-check1.md`).
**Worth doing, but small:** about 8 lines in one function, the same figures. It takes an estimated 6 to 7 s off one demand worker at a big save's opening, and again after each
edit that changes stations or lines near Cairo or the Nile valley. No rule rows in track-rules.md, no goal touched.
## What is left (counted, then timed once)
All of it is still one loop: `build_access`, the `a.st_part` block. For each station it walks rings of 1 km buckets outwards until a ring holds a cell of the city, to learn which
piece of land the station is on. T-8626 made each ring cheap. A station 300 km out still walks 300 empty rings, and the next station on the same line walks nearly all of them again.
Ferries, roads and walks round water are not in it.
Big save (`player-big.save`, 103 cities open, 5,855 stations). Buckets looked at per `build_access`; it runs once for trips to work and once for everyday trips.
Count: `artifacts/trainworld/scratch/plan-dakhla/start.py`. Time: `run.py` there, natively on one core, trips to work and everyday trips, each city given the whole network.

| City | Grid, km | Cells | Stations the app sends, of 5,855 | Buckets, whole network | Buckets, as the app sends it | Time, whole network |
|---|---|---|---|---|---|---|
| Dakhla (adk) | 691 x 1,043 | 4,972 | 2,188 | 519 million | 204 million | 8.7 and 8.0 s |
| Dammam (dam) | 1,082 x 1,147 | 23,803 | 813 | 147 million | 19 million | 2.0 and 1.8 s |
| Cairo (cai) | 116 x 147 | 20,391 | 1,389 | 2 million | 0.2 million | 0.6 and 0.3 s |
| ghy | 329 x 375 | 4,164 | 358 | 18 million | 0.1 million | 0.4 and 0.3 s |
| mif, nbl, tmy (no land parts, no such loop) | | | 650-1,465 | 0 | 0 | 0.1 s or less |

- Time follows the buckets in both big rows (14 to 17 billionths of a second each), so the loop is nearly all of Dakhla's time. The other work for a city is under 0.6 s.
- **In the browser it is less than that,** since the app sends Dakhla 2,188 stations: by buckets, about 3.3 s each, 6 to 7 s together. Worked out, not timed in the browser.
- **Other cities with the same shape:** only Dammam, and as the app sends it that is about 0.3 s a time. All other cities of this save together: 2 million buckets, under 0.1 s.
## The rule
**A station's search starts at the first ring that can hold one of the city's own cells.** Two stations d buckets apart (the larger of the x and y difference, after both are moved onto the grid) have
first rings at most d apart. So the search may start at the last station's first ring minus d, never below 0. The skipped rings hold no cell of the city's own.

| Buckets looked at | Today (T-8626) | This rule |
|---|---|---|
| Dakhla, as the app sends it | 204 million | 12 million (about 0.2 s) |
| Dammam, as the app sends it | 19 million | 3 million |
| Dakhla, whole network | 519 million | 19 million |
| All 34 cities with land parts, as the app sends it | 225 million | 16 million |

**Riders stay the same to the byte.** `best.0` has two values before the ring loop, and both end as today:
- **Infinite:** no walking raster, no islands in the pack, or the station's nearest land isn't an attraction's own island. The loop then stops one ring after the first with an own cell. The rule starts at that ring or
  before it, so the same two rings are compared in the same order, with the same strict `<`.
- **Finite, from `island_at`:** the station is on an attraction's own island. Today the loop then looks at rings 0 and 1, whatever they hold, and stops. **Such a station starts at ring 0, as today, and its ring is not kept**
  for the next one: that ring is 0 because of the island, not because a cell is there. The next station counts from the last one without an island. Two rings cost nothing, so the gain stays.

**Attraction cells (`c >= real`)** never change `best`, so they never end a search, today or after. A skipped ring can hold one; passing over it changes nothing. The ring kept is the first with an own cell, never an attraction's.
**Not taken:** a table of each bucket's distance to the nearest cell (4 million buckets, but a second grid in memory and a pass over 1.2 million buckets for Dammam, for a saving
nobody would notice); comparing each station with every cell (slower for dense cities, and it must copy the ring search's ties); fewer stations for Dakhla (moves riders).
## Changes
`sim/src/demand/kernel/access.rs`, `build_access`, only the `a.st_part` block. Keep the last bucket and first ring beside the loop. Where `best.0` is infinite before the loop, start from them and afterwards keep this
station's bucket and `found`; where it is finite, start at 0 and keep nothing. A search that finds nothing (a city without own cells) keeps nothing either. One comment line with the rule.
**Readers of `st_part`:** `access.rs` (the two walk loops), `kernel/subzones.rs` (`ride_ok` and the copy), `trip.rs`. None changes. `station_lands` in `intercity/market.rs` has the
same walk but stops at 20 km, at most 10 rings of 2 km buckets: left alone.
**Edit time:** less work per edit, no new scan. **Derived state:** none; what is kept lives inside the one call. **Deletes:** none.
## Proof
- **Test** in `kernel/tests.rs`, `st_part_is_the_same_with_other_stations_before_it`. Each station's part is checked twice: against the part written in the test, and against a network of that station alone, which starts at ring 0.
  A small city on one row of 1 km buckets: a cell of land B at 30, main-land cells from 31 on, one main-land cell far up so that the grid begins at 0. Stations, in this order:
  - **Plain:** at 5, then at 15. The second starts at 25 - 10 = 15, exactly the ring of B's cell. One ring too late it meets only main-land cells and gives the main land, not B. At the end of the list, one off the grid on each side and one in a corner.
  - **Attraction:** at 12, with an attraction's cell in its bucket: B. Were that cell taken as found, the search would stop at ring 1 and give the main land. Then one at 20, which again starts exactly at B's ring.
  - **Island:** at the far edge of 28, on an attraction's island: the island's part. To tell a start at the bound from one at 0, the raster needs 200 m pixels, all water but the island's land about 2 km off; B's cell is then
    1.2 km off, in ring 2. Today's search stops at ring 1 and keeps the island; one from ring 2 takes B. Then one at 25, no island: B's exact ring counted from the one at 20.
  - Shipped packs can't show that island fault: pixels are 50 m at most (all 4,953 with a raster), so an island's land is under 750 m off and any nearer cell is in ring 0 or 1. The test holds the rule, not a bug players could meet.
- `agent_cargo.py test access` and the new test; the landing's full run and its riders on the typical and the big save, which must equal master's.
- Once, natively: `agent_cargo.py figures --player big --zones adk,dam`, the `set_network` lines. Dakhla's two fall from about 8 s to under 1 s. No browser timing.
- No changed expected results are approved. Docs: none. Changelog: none; T-8626's line covers it.
## What the player will see
With a big save like this one, the map opens as now and can be panned and built on while trips are calculated (the card can be closed). During that time one of the demand workers does nothing but
Dakhla for 6 to 7 s, so its other cities' figures wait. After this change that is gone. The whole wait on this save is minutes (up to 13 in a check run), so at opening it is 1 to 2% at most and hard to notice.
After an edit near Cairo or the Nile it is up to 6 or 7 s off the wait for new figures. On small and middling saves, and anywhere without far stations and land parts, nothing changes.

## Production files
- trainworld/sim/src/demand/kernel/access.rs#build_access
- trainworld/sim/src/demand/kernel/tests.rs#st_part_is_the_same_with_other_stations_before_it
## Estimate
25 minutes for Sonnet, most of it the test (T-8626, the same function, took 16), then the landing's checks. It can ride with any other sim landing.
