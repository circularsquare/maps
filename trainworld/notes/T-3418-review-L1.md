I read the patch, the tree and the worker code that will call it. I ran nothing, because this session is read-only. Passenger figures are safe. The main problem is which network the station times are computed on.

## Must fix

**1. After a small edit, the times come from the network before the edit.**
- **Where:** `travel_time.rs:27-43` uses the market's installed network, through `midday_graph` at `exports.rs:106-109`.
- **Cause:** when an edit counts as a "city edit", its solve ends at the local result and the market is left as it was. It "keeps its routes" (`demandWorkerSolve.ts:520-528`, `demandWorkerPlan.ts:142-148` and `479-482`). The trip figures are final at that point, which is exactly when plan call 3 sends the request.
- **What a player sees:** they add a short line or a stop, "Updating travel times" ends, and the map doesn't include the edit. It stays that way until the idle refresh, 2 minutes or more later (`REFRESH_IDLE_MS`).
- **It can be worse:** the city side is already on the new network. If stations were added or removed, station numbers no longer match between the two. Times then land on the wrong stations, or finding 4 happens.
- **Not detectable:** `travel_stations` takes and returns nothing that would show the mismatch.

**2. With intercity trips off, there is nothing to ask.**
- **Where:** `travel_stations` and `travel_walkable` exist only on `IntercityApi`.
- **Cause:** with the setting off, no market is opened (`demandClientPacks.ts:487-489`), so a cluster's `part` is null. Off is the default on phones (`ui.ts:246`). The same gap exists while a save's market packs are still loading.
- **What a player sees:** no rail times at all, only the walking circle.
- **Cities can't fill in:** `DemandApi` has no station query, and its own network is cut to the city's reach, so it would miss long trips.
- **Neighbouring cities:** there are no walk flags either, so `walkable[i]` at `travel_time.rs:78` panics if the page passes an empty list for a pin in another city.

**3. The transfer fare is ignored, so routes differ from a local rider's.**
- **Where:** `demandWorkerTools.ts:134` skips `set_transfer_fare` for the market, so its `xfer_fare` stays 0. `popFares(m, null)` also gives it the market's fares and not the city's.
- **What a player sees:** with a transfer fare set, local riders may stay on a slow direct line. The map takes the quicker route with a change and shows a shorter time than the trip explorer for the same two points.
- **Against the doc:** the new text says "use the passenger route's expected real minutes" and that fares influence which departures are taken.

**One simpler model removes 1, 2 and 3.** Don't borrow the market's installed state. Make the station query a function that takes the cluster's current network (`c.net`, which every cluster has with or without a market) and the pin city's fares, including the transfer fare. It builds its own `Service` and midday graph, runs the searches and drops everything. `Service::build`, `FareInputs` and `station_minutes` can be reused as they are. The cost is one extra network build per request. The cross-city walk flags still need a source that works without a market.

**4. Mismatched input panics instead of answering empty.** A panic replaces the worker (`demandWorkerQuery.ts:469-471`), and its solved periods go with it. The player would see trips recalculating after a click.
- `travel_time.rs:17`: `svc.st_map[snapshot]` has no bounds check. Nearby code does check (`exports.rs:46`).
- `travel_time.rs:26`, `:69` and `exports.rs:107`: `svc()` assumes a network is installed. Non-empty times sent to a city with no network panic.
- `exports.rs:318`: `comp_of_gid` is `u32::MAX` for a zone that isn't open in this market. `everyday_apart` then indexes `zones[u32::MAX]`. It handles that case for the pin (`market.rs:120-121`) but not for origins, so a visible city whose market pack isn't open triggers it.
- `travel_time.rs:78`: `walkable` shorter than `cells`.

Return empty when station counts differ or there is no network, and treat an unopened origin zone by its place's land, as the pin side does.

## Lesser

**5. A populated cell can show "No route" beside a station.**
- **Where:** `travel_time.rs:53-54` and `:81-82` use the commute subzones. `subzones.rs:415-417` gives no subzone to a cell with no commuters at either end.
- **Which packs:** those with `commute_home`/`commute_work` arrays can have residents or jobs in a cell and zero commute weight. The pack check allows it (`read_pack.py:447-453`). I didn't count how many such cells exist.
- **What a player sees:** a grey cell among coloured ones. A pin placed there loses every rail time, although outings from that cell do use the train.
- **Fix:** fall back to the cell's own station walks when it has no subzone, or use the everyday layer's subzones.

**6. The tests miss the risky parts.** `travel_time.rs:101-114` compares `travel_stations` with `skims`, but both call the same `station_minutes`. Nothing covers two populations that merge stations differently, a mismatched station count, a pin in another city, or a transfer fare.

## Checked and fine

- **Passenger figures (your 1): unchanged, bit for bit, by reading.**
  - `station_minutes` (`search.rs:859-865`) reads every walked-to station's value before writing any, then adds the same two numbers. Only the order of one two-term addition changed, which gives the same float. Rounding, the `u16` cap and `walk_max` are untouched.
  - `free_flow` keeps the same steps in the same order, and both early exits still come first.
  - In `explain`, the distance, walk factor and land-part test are the same expressions at the same precision.
- **Direction (your 2): correct.** Each search runs toward the pin's station and is read by origin. One-way lines, board-only and alight-only stops, first wait, changes, start walks and the final walk are all counted the right way round. Leaving out crowding matches the plan.
- **Station numbering (your 3): sound when both sides hold the same network.** Converting through snapshot stations is right. A pin more than 600 m from any cell returns empty.
- **Cost (your 4): small.** One graph build and normally at most eight searches, against hundreds or more in a solve. It changes no solver state. It does hold the worker for that long, between solve steps.
- **Unreachable shown as reachable (your 5): none found on a matching network.** Lines with no midday service are never boarded, infinities carry through, same-station pairs are excluded, and walks stop at 10 km and at land parts. Finding 1 is the exception: a deleted line can still look usable.

VERDICT: FIX 1, 2, 3, 4, 5
