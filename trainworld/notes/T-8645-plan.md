# T-8645: a city's far stations start their search where the last one ended

For after 0.6. Builds on T-8626 (`ring_buckets` in `sim/src/demand/kernel/access.rs`), which was being landed when this was written: read it as landed.
**Worth doing, but small:** about 4 lines in one function, the same figures. It takes an estimated 6 to 7 s off one demand worker at a big save's opening, and again after each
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
- The task's 11 and 14 s fit the same work on a busier computer (I found no log of that run).
- **In the browser it is less than that,** since the app sends Dakhla 2,188 stations: by buckets, about 3.3 s each, 6 to 7 s together. Worked out, not timed in the browser.
- **Other cities with the same shape:** only Dammam, and as the app sends it that is about 0.3 s a time. All other cities of this save together: 2 million buckets, under 0.1 s.

## The rule
**A station's search starts at the first ring that can hold a cell.** Two stations d buckets apart (the larger of the x and y difference, after both are moved onto the grid) have first
rings at most d apart. So the search may start at the last station's first ring minus d, never below 0. Every ring it skips is known to be empty.

| Buckets looked at | Today (T-8626) | This rule |
|---|---|---|
| Dakhla, as the app sends it | 204 million | 12 million (about 0.2 s) |
| Dammam, as the app sends it | 19 million | 3 million |
| Dakhla, whole network | 519 million | 19 million |
| All 34 cities with land parts, as the app sends it | 225 million | 16 million |

**Riders stay the same to the byte.** The skipped rings hold no cell, so the first ring found, the one more ring after it, the order of cells and the strict `<` are as they were.

**Not taken:** a table of each bucket's distance to the nearest cell (4 million buckets, but a second grid in memory and a pass over 1.2 million buckets for Dammam, for a saving
nobody would notice); comparing each station with every cell (slower for dense cities, and it must copy the ring search's ties); fewer stations for Dakhla (moves riders).

## Changes
`sim/src/demand/kernel/access.rs`, `build_access`, only the `a.st_part` block: keep the last station's bucket and first ring beside the loop, start the ring loop from them, and
store this station's. The first ring is the one where `found` is set, so a cell that is an attraction (`c >= real`) doesn't count, as today. A station whose search finds nothing
(a city without real cells) stores nothing, and the next one starts at 0. One comment line with the rule.

**Readers of `st_part`:** `access.rs` (the two walk loops), `kernel/subzones.rs` (`ride_ok` and the copy), `trip.rs`. None changes. `station_lands` in `intercity/market.rs` has the
same walk but stops at 20 km, at most 10 rings of 2 km buckets: left alone.
**Edit time:** less work per edit, no new scan. **Derived state:** none; what is kept lives inside the one call. **Deletes:** none.

## Proof
- **Test** in `kernel/tests.rs`, `st_part_is_the_same_with_other_stations_before_it`: a city with land parts, and stations far off, near, off the grid on each side, in a corner and back again. The
  parts of all of them together equal each station's own part in a network of that station alone, where the search starts at ring 0. It must fail if the start is one ring too late.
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
20 minutes for Sonnet (T-8626, the same function and bigger, took 16), then the landing's checks. It can ride with any other sim landing.

## From the check (wins over the text above)
- A station on an island of its own (T-8614: `island_at` gives a finite start) searches from ring 0 as it does today, and leaves the last station's ring unchanged. Only a station without one starts at the bound and updates it.
- The comparison against the plain search also holds a station with an island start and one whose nearest cell is an attraction's.
- Built only once T-8614 is on master.
