[Back to the spec](../SPEC.md) | [Demand rules](demand-rules.md)

# Demand: workers, zones and clusters (4.4)

Start with [who holds each period](#split-zones-and-the-holding-plan). For an edit, follow [the solve](#solving-clusters)
and [when a newer edit can interrupt it](#a-solve-runs-to-its-end). For a load or pan, see
[the zone in view](#the-zone-in-view-first) and [the first bubbles](#the-first-drawing).
The figures on screen can belong to several solves. Each question must reach the holders of the figures it asks about.

## Split zones and the holding plan

**The pool.** Auto starts with 3 solving workers from 12 threads, 2 from 6, else 1. At most 2 if desktop
memory is unknown, 1 on a phone, tablet or device reporting at most 4 GB. A picked count replaces Auto
(up to half the threads, at most 5). A lighter load can cap either, and a 32-bit browser gets 1.
`?demandWorkers=N` (1–5) overrides these limits (`demandClientCores.ts`).

One more worker (aux) draws bubbles, answers travel times and opens bare zones without solving network periods. On a phone or tablet
with one solving worker, it doubles as aux (`auxShared`, no `Holding`). This saves memory but bare figures and
even the first bubbles can wait behind a population. The figures are identical to the bit (notes/T-4103.md).

**A worker restart.** Keep the figures on screen. Reopen the lost packs and send the newest network again.
A replacement has no solved periods, so local figures can become whole before the idle refresh. On a memory
failure with several solving workers, end focus and halve the solving count for the page (round down), even
if aux failed. With one left, ordinary panic recovery applies. See [architecture.md](architecture.md#loading-panics-and-memory)
“A Rust panic in a demand worker” for retry limits and [ui-panels.md](ui-panels.md) “A game that stops” for lighter loads.

**The holding plan** (`workers/demandPlan.ts`, `Holding`). A unit is a zone or the regional market.

1. Reserve one copy of each. Deal costliest first to the least loaded worker with room. Each extra worker
   adds 0.2 GB for JS and WASM before copies. Auto budgets 25% of `memBudget` (2 GB on a reported 8 GB).
   The 3.5 GB refusal judges the largest worker.
2. Split a guessed unit costing at least half an even worker's share over as many holders as fit, at most five.
   Balance its periods alone first, giving the largest share to the lightest worker. Drop this precaution if
   it costs the plan its fit. Guesses use city trips, 40% market share and period weights 126, 125, 120, 120, 67.
3. While the busiest worker exceeds the mean by more than 15%, try copying its most expensive units first,
   dealing periods by cost. Keep a copy only if it lowers the peak. Holding everything everywhere wins if it
   fits and costs less including opening. Match workers to keep the most bytes in place.

A copy costs held bytes plus working memory (heap peak over the heap after solving, charged to the costliest
pass's unit). In steps 2 and 3 Auto copies a unit only once a solve or the save supplies the size of a
whole copy (`Holding.capped`, `PlanUnit.unsized`). A picked count can copy without that measurement and
bypasses Auto's share, subject to available room. Measured pass times, opening times and copy bytes
are saved in the save header (`demandCosts`) so a reloaded save plans before packs open. Only whole-solve pass times on the
game's own network supply costs. Each of the five periods saves at least 1 ms. A row with a zero or untimed period
loads as a guess.

Between solves, `maybeRedeal` needs a peak over 25% above the mean and a saving **over 8%** on that peak
after paying the slowest worker's new openings once. Defer closes until a newer non-rough final is published
so questions still reach the old holders.

With a holding plan each solving worker receives the `SplitPlan` (zones in registry order with their boxes and holders, the
market's holder(s), and any per-period `solver` maps), solves only the `(population, period)` pairs assigned to it,
exchanges per-round loads (`loads`) and local-edit facts (`facts`) through the page, and sends one `result` part per
period (`addParts`). Questions go by the shown solve's plan (`demandQueries.ts` `splitRoute`): a zone's own questions
to its holder(s), the market's to its holder(s), transfers to every solving worker, and `covered` accepts a set of
answers only when they cover every requested population and period once. The periods an edit calculates locally are
dealt evenly over the workers that already hold the zone (`evenOut`), since the plan's deal balances them against a
market the edit leaves frozen. A whole calculation uses the planner's deal.

**Exact sums** (`workers/exactSum.ts`). Every cross-population sum (round loads, capacity-fit inputs, riders coming, per-node result
arrays, purpose blocks, summaries, `fareRaw`, `addParts`, and transfer pairs) rounds each term to a whole number of
power-of-two steps held in a `Float64Array` (`2^-20` of a rider for loads, boardings, transfers and summaries; `2^-24`
of a dollar for fare extras; `2^-32` for `load_of_crush`), adding exactly in any order while totals stay under `2^53`
steps and rounding once to f32. Figures are therefore identical to the bit across worker counts, holding plans and
population orders.

## The cells

**Cells** are the unit of local demand: H3 resolution 9 (about 0.1 km², 170 m edge), only cells with people or jobs. Resolution 8
(about 0.74 km²) is too coarse for walking to a station: half a cell is about 4 minutes. Each census block is spread over the cells
its polygon covers, by land area (T-013). Grain matters most in city centres (Anita), so cells are res 9 where it is dense and
**res 8 where it is sparse** (T-044, `pipeline/merge_cells.py`, the last pipeline step). Trip ends are commutes and everyday outings a
weekday, both ends, on the res-9 pack:

- A res-8 parent under 2,500 trip ends becomes one cell, sitting at its cells' trip-end-weighted centre with the parent's index and
  every weight summed.
- In a busier parent, the children under 1,250 that touch each other merge into one cell with their busiest child's index;
  the busy children stay at res 9 (T-466).
- A cell under 1,250 that neither rule merged joins, across its parent's edge, the touching merged cell with the fewest trip
  ends; such cells that touch only each other merge among themselves (T-510). It is one pass (no cell joins a joiner), and no group a
  lone cell joins reaches more than 700 m from its centre: past that it gives up its farthest joiners.
- A group stays unmerged if its centre falls on water or outside its zone square.
- Last, any cell still under 50 trip ends joins the nearest cell of its zone at or over 50, which keeps its index and its
  place; a zone with none becomes one cell at its busiest (T-850b).

Cells merge only inside one 2 km zone square, so every zone's sums, the gravity and the routes are those of the res-9 pack, and a parent
cut by a zone edge gives two cells with one index. A walk part (`walk_part`, a zone's cells split by river bank, T-700) and a land part
(`part`, T-2213) each count as a zone in all of this: no merged cell spans two, every zone keeps all its parts, which the walk
table's layout needs, and a parent merged in two parts of one zone gives each its busiest child's index (T-725). The pack carries each
zone's res-9 cell count (`zone_cells9`), which the sim takes as the zone's land. Enrichments and routes run on the res-9 pack, kept in
`data/built/res9/`.

## Gravity between zones

In `sim/src/demand/` a gravity zone means one square or block in one administrative region.
A region boundary can give one square several zones at the same position. A cell belongs to the
region holding most of its people and jobs. Commutes balance between zones once, independently of
the player's network, then spread to cells by commuters at each end (M1, M6–M11).

The pack's gravity block gives the curve. At distance d in km its weight is exp(−d / reach) / d.
Across regions the first applicable multiplier wins — a named pack pair in `pipeline/border_pairs.json`
(also used for outings and airport trips), the stored border factor in a fixed pack holding both regions,
then `cross::border` from `pipeline/borders.json`. Solved packs write 1 in the header.

**Grid and curve.** In thin country `coarsen` can group an aligned two by two square block
(even lower-left indices) by region. At least two squares of that region must be present and each
must have fewer than 1,000 weekday trip ends. Without `zone_size` all zones are single squares.
A block has at most 16 km² of land. Centre distances set drive, trip length, walk estimates, bands
and ride eligibility, with 0.52 of the side within a zone. For commute and outing decay average
over constituent square pairs with equal weights. The lookup table has three runs per row for
square pairs, mixed pairs offset by half a square and block pairs. Near searches test whether any
two constituent squares are near. Route windows start at the lower left.

Old curves with `decay_flat_km` use the value at that distance for shorter pairs (historically 2 km),
before averaging. Absent means zero. Runtime and pack checks read the header, as do coarsening and
`pack_gravity --keep-zones` by default. A fresh build or joint balance uses current country reach
with no flat portion.

**Balance.** The native Furness solve ships each cell's zone and two factors per zone.
`joint_gravity` balances groups of packs connected by pairs within the cutoff. Each scales to
its own jobs, with exact worker rows and Anderson mixing to column tolerance. Each step also sets
one factor per solved pack so that its commuters in and out agree. Compare each column
factor divided by jobs to its pack's job-weighted geometric mean under the same curve (M7).
Capped zones can leave jobs empty or take surplus workers. All uncapped columns in that pack
share the resulting fill ratio, keeping net exchange zero. The gravity header records the band,
fill and fraction held. See [zones.md](zones.md) "Commutes between zones" for the separate
long commutes and cross-pack pairs. Only internal flows remain locally, with `zone_home` and
`zone_work` giving the retained totals used to scale each zone's cells.

At open, rebuild trips from the uncut factors. `Gravity::drop_short` multiplies decay by
`LenKernel::kept` for uniformly distributed points in each pair of squares, reducing the city total
and both end counts. Cutting before balance would move the removed trips elsewhere.

## Routed walking and driving

Run `pipeline/routes.py` for the city after changing its zones. Its `--check` lists missing and
stale routes. Runtime checks zone count and `zones_check` (position, region and block size).
Missing or stale tables leave the straight-line defaults of M61 and M74. No local lookup spans
packs.

**Walking grid.** A 50 m pixel blocks walking at ordinary cost where three of four mask pixels
are water. Walkable OpenStreetMap bridges restore land, excluding motorways and requiring explicit
foot permission on trunk roads (yes, designated or permissive). Islets under 0.1 km² become water.
Search eight neighbours from each station within M87, starting from nearby land for a landing
on water. M70 applies on entering water and cutting a blocked corner diagonally. Multiply straight
distance by path cost divided by unobstructed grid cost. Unreachable cells have no walk.
`station_walks` caches exceptions by position for the worker, shared between commutes and outings.
Edits search new or moved stations only. The map reads `walk_row` and `walk_x` separately by range
for immediate hover and inspector answers. Its copy in `app/src/game/walks.ts` keeps the same
search as `routes.rs`, even using a stale barrier without the zone check.

For whole walks, split each zone by bank into at most four walk parts. From the cell nearest the
weighted centre take cells reachable within 1.5 times straight distance plus 500 m, then repeat on
the remainder. Within two squares, average factors from each representative to the other part's
cells in both directions. Each cell uses its own bank, a subzone its dominant bank. Outside the
window the factor is one. Transfer walks bypass the raster so populations can share a graph.

**Land parts** determine whether a road could connect two places, separately from walk parts.
Start with the water grid before footbridges. Restore land under any way usable by some motor
traffic, including private roads, service ways, tracks and restricted bridges allowing buses or
lorries, excluding emergency access (`way_flags`). Remove interior islets below 0.1 km² except
those of at least 0.02 km² holding a cell and at least 150 m from other land. Keep eight-connected
components holding cells. Join components reaching the grid edge on the same world landmass.
The header records people, jobs, cells, edge access and the busiest cell's landmass. Across packs
both components must reach the edge and share that landmass. Build with `routes.py --stage parts`
or `parts_run.py`.

Cells use land under their centre or nearest to it. Stations use the nearest cell, ports their own
shore. Split a commute pair by home and job shares on each part (`Parts`), outings by sample.
M72 uses a straight-line bridge times the unrouted detour, with local speeds, ownership and parking.
There is no walking comparison between parts. The regional layer uses the main part of each 6 km zone.

**Road lengths.** Public driving roads exclude service ways. Keep components with at least 200
junctions. Join the nearest road point reachable without crossing water on the same part (any
part if none there), allowing the straight-line detour for that connector. Within six squares
use zone factors weighted over destination cells by commuters. Beyond, use regional supercells
four squares wide, eight in countryside packs. A missing path between supercells, or no joinable
network within the 20 km margin, stores 1.210 (`NO_PATH_FACTOR`), which M74's scale makes 1.3 times
the straight line. Within the window a road over 50 km, or none, counts as 50 km. The scale preserves the New York speed fit. For density D the open-to-dense speed difference in M76 is
multiplied by 1 / (1 + D / 5,000) and added to the dense speed.

Both windows store factors as exp(byte / 64), ordered by x offset, y offset then existing region.
The sim expands to fixed region slots. Far supercells follow first occurrence. See `routes.rs`
for layout and [Road inputs](country-data.md#road-inputs) for the separate world road lattice.

## Access and walking samples

For commutes within three squares each way, `set_walk_fine` takes six cells at each end where
cumulative home or job weight in pack order crosses the odd twelfths. Compare their 36 centre
distances, using 0.52 times the square root of represented land area within one cell. Exclude
different parts and M11 distances before applying bank factors. Use zone centres farther away
and where every same-part sample was too short. The drive remains between centres.

Average the no-transit walk shares over retained samples. Against a driver parking free, invert
the mean share to one equivalent walk cost for choice with transit and for M63. Outings use
sampled cell distances and the pair mean for grouped choice. An outing crossing a zone boundary
recovers the walk from the pack share already reduced for M63. Sum no-transit walking once by
commute zone pair or outing sample. Subtract the share taken by transit using the pair's
no-transit walking proportion. Both parking groups use the damping scale of the free driver's
door-to-door cost including fixed charges. Apply the purpose's M84 weight before damping,
including paid parking in the weighted cost. University trips and station rides retain ordinary costs.

**Access groups.** Scatter stations over nearby cells, ranking by routed walk. Bus-only stops
enter only through their corridors, appended after stations. An automatic stop covers the route
halfway to each neighbour including station stops. Use the nearest station for M90, the nearest
bus stop if there is no station. Keep region and land part separate. For each candidate in the
union of member lists, weight cells by home plus activity weight. Take −ln(mean exp(−0.10 × cost))
/ 0.10 for perceived walks and mean distance for real time. Keep the cheapest within the separate
station and bus limits. Each cell retains its own cheapest walk for [selections](demand-views.md#selections).

`access_options` prices rides from the home-weighted centre using the local road calculation.
M91 uses commute zone centres or the outing's mean sampled distance. The other end walks. The explorer labels a ride as driving.
Deduplicate stations after choosing lines, then keep rides on the right land part. Beyond all
walks group homes by three-by-three square, region and land part. Use their weighted centre and
the most populous zone for decay, preserving each zone's total. Only groups with an eligible ride
form subzones. Rebuild access and subzones on edits.

**Merged stops.** Use mean positions for merged stations. Complex membership alone keeps
separate positions and catchments, with walks even for a separated pair reconnected via a
building, passage or third station. A connected bus stop (links up to 1 km) joins the demand
complex only. For M101 take bus-only places in line order, skipping connected or already grouped
places, stations, stops with a different reverse place and any stop marked under M128.
Never group both ends or reduce another line to one stop. Each line visits the group once at its centre, giving half
its internal running time to each adjacent hop. A ride entirely within the group disappears.
Walks use actual stops. See [Selections](demand-views.md#selections) for redistribution.

## Station search

`kernel/search.rs` runs one reverse search per destination, using stations and a node for
each line stop in each direction. The snapshot supplies line kinds and each run's platforms.
A continuing end links its last node to the next run's first at the cost of the stand, boarding
only on the departing node. A circle links back to its first stop. A one-way loop has no service
in reverse. Offer boarding at the cost of riding the next hop even where riders already aboard
would leave. Assignment, distances and the explorer follow that forced hop.

**Long stops.** Run times hold each stop's whole time, for crowding, capacity and delays. `stayS` names the
seconds of it past the normal stop (M211), per period and route node. Ride edges leave them out, so boarding is
offered without them, and riders staying aboard pay them through the same step as a stop surcharge
([Calls](#fare-calculation)).

**Service span.** For each stop, direction and period the clock integrates M126 against arrivals
in the boarding account's local-time shape on a repeating day. Round the share to hundredths,
omitting the array for unrestricted full service. Apply M127 alongside the wait for room.
Recompute on pattern or stop-time changes, including changed spans in period invalidation and
cache keys. The shared `stop_span` decodes −1 for passing the wrong side of a platform, −2 for disembarking only and 2 plus share for boarding only.
Respect each run's line setting. No disembarking also bars walking off. No boarding removes the departure.
Neither restriction by itself removes dwell. Planned first waits and the tolerance exception for longer
trips are in [Between cities](demand-rules.md#between-cities) M202–M203.

**Independent departures.** Offer lines in increasing cost from boarding, including extra waits
for room. Take the earliest of their worst arrivals (cost plus weighted headway) as cutoff.
Only lines costing less before waiting can win. Each has an independent uniform wait over its
spread. `pool_cost` integrates both M121 groups over intervals, with up to two Gauss points,
exact through three useful lines. Keep expected cost plus fixed change and each departure's
probability. A slow addition can raise that cost. The bus headway floor affects boarding shares
and expected wait, leaving running minutes and capacity unchanged.

**Shared departures.** Match station and platform positions at both ends of the hop, including
different runs of the same line. Use the disembarking station and remaining stop count as a
second key. Skipping a stop or riding past a branch can keep lines independent.
`merge_even` adds lines cheapest first. For ordinary waits let H be the existing service's
weighted headway and h the combined one. A new line retains its full frequency share up to
extra cost h/2, fading linearly to zero at H − h/2. Price the lesser of that extra and a gap
uniform between these limits. For planned waits use the corresponding spreads and centre the
interval where accepting all new departures costs as much as ignoring them.

For M124 the clock uses weekday timetable gaps, including moved trains, independent of map holds.
Use the departure nearest mid-period and its pattern, or actual departures for a moved pattern.
Wrap one common headway for unmoved patterns of equal frequency. Otherwise use gaps
inside a period-length window centred on the first pattern's reference departure. Send the wait relative to even spacing
(n times sum of squared gaps divided by squared sum) to hundredths. Divide pooled frequency by
the largest participating factor for the wait only. The line split retains scheduled frequencies.
The gap approximation can include runs outside the accepted subset.

## Changes and walking connections

A change within a demand station walks between platform centres. Between stations walk from
the arriving platform to the other station position, then to the chosen platform. Use M108–M110,
including the extra bus minute in real time. Shared islands use the same nonzero platform id.
Compute the expected walk and island saving over accepted departures by share, keeping the
departure pool independent of the arrival platform. An island margin keeps the queue monotone.
Building membership comes from the live snapshot. The explorer uses the actual platforms on
each route.

At a station with departures barred to an arrival (M114–M116), give it a change node with
its own pool over eligible departures. Group by incoming line, barred next stops (up to two,
otherwise the whole line) and shared services. With no alternative that change leads nowhere.
On a circle test the nearer direction back to the stop walked from. An indirect return on a
different line remains possible. Once every arrival has settled elsewhere the change node
closes without further offers.

A useful late offer may join a settled station. Bar it to arrivals from that line, discard
cyclic returns and rebuild settlement order with each node after its successors. Earlier
settled costs stay as calculated. Change nodes take no late offers, so a slower line that
might occasionally win can be missing.

After each search `start_walks` compares the origin pool with a single walk to another station
and its boarding pool, including the walk to that platform. Ordinary first boarding has no
platform walk. The destination itself cannot be reached by this shortcut. Use the winner for
cost, time, fare distance and display. Fold starting riders into the boarding station before
loading, keeping the original entry. This step is unavailable during changes.

## A way back

`way_back.rs` puts stations in one group exactly when riders can get from each to the other at some time of the day.
The groups are the strongly connected components of one graph for the whole day, on the merged stations, route nodes
and walks the search uses (`kernel/layout.rs`). Riders board only in a period when the line has trains and the
share within their tolerance is over 0, and ride at least to the next stop. They get off where the stop allows it in a
period with trains. They can walk once before boarding and once after a ride, and a walk alone is never a ride. Trains that
carry on take their riders along. The largest group of each connected part is 0, the others 1 and up, and the
list is empty where every station is 0.

Commutes, and outings between zones, never take a station pair in two groups (`rides_back`, M41): it weighs nothing in
their mode choice, so its riders use other stations or other modes. Outings inside a zone and longer trips choose each
way alone and don't read the groups. The demand worker works them out once for the whole network, before it cuts the
clusters (`withWayBack`): a one way loop that leaves a city's reach has no way back in the city's own part. Each part
numbers its stations' groups from 0 in the same order (`slicedOf`), and has no list where they are all one group. So a
group made or gone in another part changes nothing here, while a change in who is grouped with whom calculates all five
periods again. Where a part merges stations with different numbers, the smallest wins, so a doubt never takes riders
away. The Trip panel says "No transit route back at any time of day."
where a route runs there in the period but no station pair has a way back.

## Destination tables

Search only towards possible ends, including rides home and the required ports. `with_skims`
extends shared tables for identical graphs and parameters within a worker, period and round.
Coordinate rounding alone can separate graphs. Keep two tables, evicting the one with fewest
searched destinations (oldest on ties) only for at least as much work. A cheaper call leaves
one spare reusable by the next matching caller and discarded on mismatch. Solve outings right
after commutes, then clear the cache after the period's stage.

Keep station costs and real times, successors and settlement order by destination, accepted
boarding bits at stations and changes, change stations and shares for multiple departures.
Use short indices where they fit. Planned entry costs and departure lists are needed only
with a live market. Cached tables drop expected waits. The explorer searches again for them.

**Leaves.** Pop by cost then id, skipping stale copies after improvements. A single-line
station with no walking links and every arriving rider barred from every departure is a leaf
unless it is the destination. Settle interior route nodes along the line as their successors
settle, queuing the ends. After the queue drains, combine leaf offers in the same cost and id
order up to when the station would have settled. Include through departures even where only the
arrival permits leaving. This preserves strategies and downstream-first order. Native
`set_plain_search` supplies the comparison.

## Fare calculation

[Track and service](track-and-service.md#fares-and-the-ledgers) defines the curve, stop prices,
fare zones, multiples and limits. Use actual track length in each direction. Average first and
last stop scales for the base and adjacent stop scales for each stretch, using the nearest city
outside all zones. Convert money at the pack country's weight (M66, `FareIn.weight`).
National income has a floor of 2% of the US figure (`pipeline/world_field.py`, `floor_income`).

**From route to station pair.** Search prices distance at the first slope, using the average
first-to-last slope instead for stop discounts. Correct the station pair to the curve at expected
kilometres, distributing the difference to ridden lines by weighted distance. Crowding multiplies
ride time alone. For the base, `trip_base_mul` takes the larger of the line's own multiple and the
remaining multiple along a ride, averaging alternatives by the strategy's departure shares.
This is exact along one route. Taking a maximum after averaging at a later split can understate
the mean of route maxima. The base correction affects station and mode choice, outside the
departure search. Likewise `trip_ends` adds expected M117 costs by departure share after search.

**Base income.** `app/src/game/moneyRules.ts` (`baseTrips`) adds the signed base corrections
to the network pool, flooring it at zero. It does not trace which line set each trip's maximum.
Each line's own multiple scales both sharing weights and the one-base-per-boarding cap in
[the ledger](track-and-service.md). A zero multiple takes no base.

**Calls.** In `kernel/stop_fares.rs` give a discount on arrival and reverse it when the rider
leaves. At a through call combine both nodes, offering only the arrival exit where both allow
disembarking. For a surcharge price staying aboard separately from boarding here. A bend or zone
price can exhaust the remaining discount. Working back from the destination, `ZoneWork` limits
each hop to the distance fare left on the most discounted continuation. Floor the net distance
charge at zero before the trip limit, then add transfer fares. Apply the same held amounts to
choice, payment and display, including splits at entry or a change. Merged bus groups use the
midpoint for demand and the selected endpoints in the explorer.

**Transfers.** Include the transfer fare at the trip country's scale in each boarding cost,
undoing it on first boarding. Complex changes count, through running does not. Search prices
every change. For M69 subtract expected exempt changes from the station pair and reverse their
charge on the boarding node in assignment. Count other transfers on the line boarded. The
regional market changes free. It normalizes the search curve by the most common stop multiple
and converts charged amounts by origin and income group for mode choice ([Fares and choices](demand-market.md#fares-and-choices)).

## Mode choice per subzone pair

**Station pairs.** For M86 take the midpoint of each straight-distance band (18 km for the
open band), using zone centres for commutes and mean sample distance for outings.
With T = 25 + 3 × km, use 20 / min(T, 60), multiplied beyond 60 by sqrt(60 / T).
Regional trips use the unsoftened band scale then soften by car minutes. For school and airport
trips across zone lines, use ordinary car minutes for this scale. Apply M84 only for
the final choice. Transit costs
−ln(sum of pair weights) / scale. Offset station costs by 60 / scale before exponentiation,
restoring it afterwards to keep roughly 0 to 129 / scale minutes representable in single
precision. Exclude same-station pairs and treat summed weight below 1e−30 as zero.
Floor transit cost at 0.01 for the ratio. Apply M60 to the cubic share and give
the balance to the cheaper way.

For each origin combine access weights with each station's onward weights once per band.
Keep separate totals with and without rides. Multiply these rows by destination walk weights.
Sort destinations and their zones by cheapest access to stop at M97. Within each origin and
eight-by-eight block of destination squares, sample small commute pairs in zone order by
trip weight, with the starting offset fixed by origin and block. Use the period's fraction
of one daily commuter, at least 0.1 trips (one in coarse mode), as the chunk. Preserve block
totals exactly. With the same grid, service and cost changes alone leave the sample fixed.

Process eight pairs at a time in `kernel/mode.rs`, padding with zero weights, retaining scalar
operation and summation order. Calculate station cost, driving, choice and destination shares
together, then distribute back over access stations once per origin. Keep station pairs only
over stations in access lists, plus counts by subzone and station at each end. Outings and
the explorer call the single-pair `in_zone_choice`.

**Walking comparison.** For M64 measure mean access distance or real driving time, expected
station time and final walk in equivalent walking metres (`walk_eq_m`, station time stored
as u16). `walk_column` includes expected waits, rides and connecting walks by departure
share. Exclude fare, weights, crowding, wait for room and fixed boarding and change costs.
Compare against the water-adjusted distance between subzone centres for commutes, mean sample
distance for outings. This check stays local. No surviving pair leaves no transit for the
people making that comparison. M63 uses the unfiltered cost even then.

Keep a bit per pair in the scalar path. Commute lanes bypass testing outside walking reach or
when even the longest possible trip passes. Otherwise cache real times up to each destination
station and rejected weights by band as needed. Skip negligible rejected weight under M65.
Remove the rejected share before taking the logarithm. Subtract those loads after assignment,
or load survivors directly where subtraction would lose precision.

## Ferry fans

Ports work as stations, with sailing times including acceleration, ordinary transfers and
crowding, and the boat size's fare multiple. `kernel/fans.rs` uses existing searches. For each
station pair compare the ordinary cost with ordinary access to a port, one sailing on one
line and the ordinary onward strategy. Include a change at each intermediate port. Use the
cheaper option whole, mixing the resulting transit shares by M129 without adding trips.
Across zone lines there are no fans.

Use ordinary real times for the walking comparison and ordinary costs for M63. Where most
fan weight but little ordinary weight would be lost to the commute walking test, use ordinary
choice to avoid cancellation. The sailing weight applies to crowded ride minutes too, after
subtracting fare. Reapply the full fare including stop charges, limiting discounts per incoming
hop and to the sailing's distance fare overall. Curve corrections apply by leg. Port changes
are absent from transfer counts and transfer revenue.

Commuters reverse the legs home, using the ordinary way between ports without a reverse sailing.
A return requiring an unsearched destination rules out that fan option. Load feeder legs as
ordinary station pairs and sailing riders directly on the ferry, correcting port counts to
one entry and exit per trip.

## Loading and crowding

Load each destination in reverse settlement order. At stations and change nodes divide flow
by accepted departure shares, counting segment loads and each stop's boardings, disembarkings
and [transfers](demand-views.md). Start with free flow. Freeze combined loads across populations
for each subsequent round and average successive assignments, including the estimate. Scale
period totals to M42 and compare with hourly seats and rated capacity for M135–M137.
For M139 sum absolute segment changes against the previous total. The first comparison needs
a previous round. A pass with unchanged costs throughout can reuse its answer, including waits.
Skipped passes still count in reported rounds.

**Wait for room.** `left_behind` and `capacity_fit` use the boarding account's arrival shape
([track-and-service.md](track-and-service.md) "6.6 Boarding"), independently by period, line
and direction, with even headways at timetable frequency regardless of the bus wait floor.
Each vehicle lets the stop's share disembark before boarding. For the cost in the next round,
let everyone queue without diversion or carry from the previous period. Clear any final queue
at mean spare capacity. Divide extra rider-minutes beyond the first departure by boardings,
applying M140 in plain minutes. The free-flow pass has no such wait.

**Who fits.** Averaging retains some free flow, so the rounds alone can overload a line.
After the final round use the greater of free-flow and averaged boardings at each stop as
arrivals. Limit admissions by M141 after subtracting the existing queue. Retain averaged
boardings up to the admitted count. A line within its room stays unchanged. A line full
throughout can show a busiest-hour estimate above crush.

Each population applies `cap_loads` by route node to loads, boardings, disembarkings and
transfers. Deduct first-boarding refusals at their station and spread refused changes over
all entries. Scale commute trips by entries retained at the departing end, mixing home and
work by period, outings by pair and market trips by overall retained share. Restore lost
walking or unserved trips (M73), leaving the balance to cars. Fares use retained loads.
The clock's boarding account starts from boardings before this limit. Weekend figures scale
the limited weekday result (M48). Explorer chances precede the limit.

## Kinds of day

The rules and their figures are in [demand-rules.md](demand-rules.md) "Calendar"; this is how the days are worked out.

For longer trips, the stored market keeps the units used to fit a week's trips. A weekday takes
`LONGER_WEEK / (5 + Saturday rate + Sunday rate)` times the stored trips, about 1.061. The solve and
corridor totals include this in `intercity.rs` `SHARES`. Queries starting from stored trips apply it
in `days.rs` or `marketRule.ts` `longerShare`. Both rush days take 2.0 times the stored trips directly.

**Only a weekday is solved.** Each period is solved on its own schedule level's trains, with its own shares and busiest-hour factor, so the
three periods of high demand are three solves on the same trains. The solve has no clock: demand's period q is every region's own
period q. Without crowding a trip's mode and route depend on its period's service only, and the solve keeps each period's loads, boardings and
alightings and each city's trips, rail and walking by purpose (T-158). So any other day's riders of a purpose in period q are the weekday's times
`rate x (the day's outward + return share) / (weekday outward + return share)` (`sim/src/demand/days.rs` `load_factor`). The page builds
views from those results. Every query (bubbles, catchments, selections, longer trips, transfers) weighs its
periods the same way in the workers, by direction where it reads directions.

**Which trains a day's riders meet.** The boarding account works out each kind of day's crowding from its scaled riders on that kind's trains
(`Boarding::kind_row`), and running cost follows them. The solve stays on the weekday trains.

**Lean and touristy pairs.** A superholiday's going-out and coming-back days and the weekend's trips to touristy places change place pairs
unequally, so the market's loading pass fills columns for them: the longer trips' loads times their pair's lean, and times its
touristiness (both ends' added), on the same routes and modes (`IntercityApi::lean_loads`, whose third column, the holidays', no day
reads). A going-out day's longer trips are the weekday's plus the lean's, a coming-back day's those less it, and a
weekend's those plus the day's tilt times the touristiness column, before the day's factor. Queries (selections, a station's far zones,
the trip explorer, the trip counter's long trips) weigh each pair by the same weight (`Market::day_weight`; the counter by the tilt
alone, as the lean cancels over a pair's two ways). The rules for a pair's lean and touristiness: [demand-market.md](demand-market.md)
"A superholiday's lean and the zone pairs". A city's and the market's day totals keep the plain rate.

**The average day** (T-464) is taken on each purpose's rate and period shares (`days.rs` `AVERAGE`), so every figure linear in them is the
same blend; it takes the weekend's share of the touristy tilt, so its daily total is exact and its timing is the average's. It is the demand
views' default; the clock, the money and the boarding account know only the six kinds of day (`DAY_KINDS`). Demand days are
weekday 0, Saturday 1, Sunday 2, away 3, going out 4, coming back 5 and the average 6. Saturday and Sunday bubbles are asked for only while shown.

## Which packs a worker holds

**Which cities are open**. The game needs the viewed city and every city with a built station inside its
footprint or within 4.5 km of it (the 3 km walk plus a margin for edge cells and pack frames,
`app/src/workers/cityReach.ts`). The ride's 15 km does not widen it: a pack's trips run between two stations of its
own pack and the work or activity end walks, so a station only a ride from the pack carries none of its riders (the
regional market carries riders between zones). Any other city has no subzone with a station, so all its trips walk or
drive and it adds nothing to any line's load, fare or crowding: leaving it unloaded changes no number elsewhere
(notes/T-149.md). An inactive city (track-and-service.md 6.5) opens no pack at all, full, bare or market, even in view
or with an active city's station in reach, and its stations are left out of the network demand gets. Packs arrive in
`open` messages after WASM starts, viewed city first. The solve waits for the needed packs in their holders
and covers the full cities open at dispatch. If a pack starts opening during it, the figures can show but
the network waits for another solve once the pack opens. A city only viewed or on screen normally opens
[bare](#bare-zones). Most opening work is in the everyday purposes.

**Market packs.** With intercity trips enabled, the market holders open `<id>.market.json` for reached
zones, a station within 30 km of the box, or a selection (city, bubbles or a trip leaving the zone).
Viewing alone doesn't warrant the memory. Batch downloads into one `open` once all are in, and compose
waiting market packs together (`MarketPacks.market`). While a load's network is on its way, don't dispatch
the old network on packs opened ahead. Its final would end the new game's focus pool.

**Packs close when nobody needs them**: a zone that is neither viewed, beside the view nor reached by a station (nor a
market's) closes in every worker that has it (bare or not) once it has been so for 60 s, or at once when more than two
such zones are open (the least recently needed first); a zone's market pack closes 60 s after the zone is in none of
those sets and no station is in its reach. A closed zone carries no rider on any line, so the shown figures stand (a
bare zone's city figures stay shown); the next solve leaves it out, and a worker solving with it closes it when that
solve ends. It reopens as it first opened (download, mostly from the browser's cache, and opening). The helper
applies the spare limits separately to bare and full copies, even during a load when solving workers keep their
packs. A bare copy no reader needs closes once a shown solve covers it. On a phone, whose one solving worker holds the
bare copies too, it closes as soon as a shown round of the load covers it, before the next round. WASM memory never
shrinks, so closing bounds a worker's peak (the freed space takes the next pack) rather than lowering it.

A recomposition (a market pack opened or closed) frees the old composition before composing, unless a market part
still holds it, and a part composed of the same packs serves again without composing. A composition holds its open
places' pair rules and zones, and shares the world's corridor figures (fetched as one file, worked out at the worker's
first composition only where a build has none, and kept, [demand-market.md](demand-market.md)). A new game opens only
the zone it starts in, bare. A save with construction in several cities pays each of their openings once, in its
holders.

**Airport reach (M22, M28–M29).** For local trips `everyday.rs` groups terminal cells linked within
4 km. Add each site's `outside_outings` to the group of its nearest terminal within 4 km.
Multiply daily outings by 732 to recover yearly passengers starting or ending flights.
`air_far` divides by ten million and clamps to 1–3. Multiply both 20 km decay and 80 km reach by
that factor, cap reach at 150 km and fade over its final 40 km. The [pack build](country-data.md#airports)
uses the same scales per airport before grouping.

**What an open pack holds.** Only the cells with a budget for a purpose hold its destination samples and their pair
indices: one per 8 daily trips rounded up, 2 to 16 (T-397); a school's or university's homes one per 30 rounded down, 2 to 100 (T-1874);
airports, medical visits and attractions 2, being a handful of places. A zone opened
coarse (`DemandApi::at_level`, notes/T-1206.md) holds one per 64 rounded up, 1 to 8 (airports, medical and attractions 1), and
deals its commute pairs under 1 trip a period in chunks; the same model at a lower sample density, each cell's
expected trips to each destination, and so its rail, on average its fine figure's. Which zones are fine is "Levels of
detail" below. A city's everyday layer is opened beside its commutes (`EverydayApi::beside`) and shares their cells,
zone grid, gravity and routes; its own are the zones' sums of residents and jobs, and the station access and subzones
built on those weights (not the commute weights), so each network sets up the two layers' subzones separately. `twin` of
either makes a second set for a network of its own: it shares everything opening worked out (`EverydayPack`, the largest
part, holds the samples) and has its own subzones, pairs and solved periods. The
long loops of the opening and of `set_network` run in functions called once per zone or per 16k samples, because a
browser optimises a WebAssembly function only between calls (a single long call stays in the baseline compiler
throughout).

**How the samples stand for the draw** (the rules: [demand-rules.md](demand-rules.md) "Who travels and where to"). A cell's samples are
stratified over the zones by draw, the dense centres' part last, then each picks a cell in its zone by attraction; same-zone distance is 1.04 km.
A sample's share is not equal: it takes a factor uniform in 0.5-1.5, seeded from the cell's H3 index, the purpose and the
sample's place, scaled so the cell's total holds (T-1874). It is then weighed by its own cells' distance over the zone pair's
(T-5953) and divided by its part's mean weight over 8 draws of its own (T-5984, T-6007), so trips end nearer home and the cell sends as
many on average. Draws under 500 m count in that mean, then drop, so the kept ones gain nothing (T-6031). The mean never comes from
the cell's own samples, so a zone opened coarse only adds noise. Airports and attractions are not weighed: each site keeps its
own total exactly. The samples are the same across networks and reloads. The draw runs over the home's own pack, and each zone's budget is multiplied by the
share it keeps (`everyday_kept_<purpose>`, [zones.md](zones.md) 4a). Local and longer trips overlap at
25–80 km, though few local outings go even 20 km. The market places no trips at airports (T-276).

**From samples to subzones.** After station access is rebuilt, eligible cell edges aggregate into purpose-specific subzone pairs, keeping weighted
length and walking shares. Each period's outward and return choices run on its own directed graph with the fares, access, road costs and
frozen combined crowding of all other demand. Bubbles count **trip legs** (a commuter is two); commute station catchments count commuters.

**A pack without a purpose's sites.** The layer runs for any pack that carries the arrays (`errand_jobs` and the rest); one without them opens
commute-only. A purpose whose arrays hold no sites (a school or university pair with either side zero) is an empty slot with no trips;
with no leisure sites, social uses residents (and parks) alone. Residents must be positive, and a pair with only one of its two
arrays is an error. Attractions are not in the pack: the page sends every worker those in or near a zone's box with its pack
(`zoneAttractions`, `DemandApi.at_level`). One near a zone line is in the list of the zone on each side, each with its
share of the visitors (M37a), and a zone with no share gets no cell for it. The shares come with the list, and a list without them gives
every zone near all the visitors. The key of the kept results covers both. Each within reach of a cell of the
pack's (M36) gets a cell of its own after them: at its own spot, with no homes or jobs, in its nearest cell's zone and land part. `real_cells` is the count of the pack's own, the only ones that
share out a square or zone of trips with other places.

**An attraction on an island of its own.** An attraction within 600 m (`NEAR_CELL_M`) of a cell of the pack's, or up to about
740 m off diagonally where neither has land drawn near it, keeps that cell's land part, so the Statue of Liberty has Liberty Island's stops. At opening the land round every other one is searched on the walking raster
(`islands.rs`). If it ends within 5.5 km without meeting a cell of the pack's, the attraction gets a land part of its own,
shared with the others on that island. Where the raster has no land within 500 m (Alcatraz), its island is its own 50 m pixel.
One off the raster, or on land that leaves the raster without meeting a cell, draws nobody: it may be
across the sea. A station takes the part of the nearest of the pack's cells and the island's land within 500 m.

## Bare zones

An unreached zone in view or beside it on screen above zoom 7.5 opens **bare**. The aux worker solves
every period's commutes and everyday trips once on an empty network. Every trip walks or drives, exactly
as on the built network. The bare opening itself starts no network solve. The `opened` reply carries each
period's summary and purpose parts for the city view. Bubbles and clicks ask aux (`bare`, `bareFlows`).
Outside the zoom threshold or over empty space a picked zone can still open (`viewedSet`).
A click's longer trips and commutes between zones come from the workers holding the market (`icSel`), which take the
selection as the market's 600 m squares (`bareSquares`). `checks/t325-bare-check.mjs` finds every one of these equal
to the bit to the same zone solved with no station in it.

- **At startup** download the viewed pack before the network and footprints establish reach. Send it
  bare if already known to be unreached, otherwise full. Waiting would penalise every save that reaches
  its viewed zone. A new game knows at once it has no stations. Bare figures release the card and clock
  and stay out of network totals, as after a pan.
- **Switching games.** A solve covers all full opens, and the ordinary sweep spares them during a hold.
  Once reach is known, close full zones neither reached nor viewed, unwanted markets and unrelated bare
  copies (`closeOldGame`, `closeStrays`). This includes the previous location when loading from a file.
  An early cache needn't cover strays. Startup order mustn't change the figures.
- **The first station.** With no stations, picking track, station or blueprint prefetches the viewed
  bare zone into its holders without solving. That saves the first line a wait.
- **A station reaches the zone.** The solve waits for a full open. Download again unless the page still
  has the pack. On a multi-worker planned load keep headers and packed binaries through the first
  re-deal so moved zones can use them.
- **Bare first.** Outside a load, with a final showing, give a newly reached zone with no figures or bare
  copy a bare opening from that download (`bareFirst`). If figures arrive before dispatch the solve can
  take the shorter edit path. Loading saves already use the barrier. Until focus, a published cluster or
  the shown solve covers the zone, its bare copy answers and the market holders supply trips with other
  places from the last final at their next break.
- **Retiring a bare copy.** Once a solve shows figures and bubbles have their full answer, close the
  redundant copy at the next sweep or final. Spare limits still apply. A failed extra copy drops alone,
  leaving the full pack open. Retry after 10, 30, then 60 s.
- **Zones track crosses** (`openCrossed`): a zone built track crosses (game/trackZones.ts) that no station reaches
  opens bare too, outside a load's card and only while no other bare opening is under way, one at a time, nearest the
  view's centre first. Nothing keeps it open: it closes as any spare zone does, its figures still shown (`bareKept`).

## Levels of detail

Each full zone opens fine or coarse in its solving holders. Dedicated aux keeps fine copies for the view,
nearby zones, the selected city and the travel destination. It sets up subzones on demand from
recent solve networks for `cellModes`. For [travel times](ui-demand-views.md#isochrone-map)
it uses the latest network sent for this game, restoring it if a bubble query installed an older one.
Track the game stamp, service and version together. Compare the service with the submitted one
to detect a pending edit, including a fare change that keeps the world number. After a game
change the new snapshot must confirm unchanged service before the sent version can be reused.
An idle network without stations can answer walks alone (version −1).
The destination and its own cells always use the same copy. Release that copy as soon as
the destination moves away unless another reader needs it.
If a helper copy fails, retry after the pack back-off while the city is still wanted.
Keep one retry timer per city and cancel it when the game changes.
During and after a load it closes spare full copies after 60 s. If more than two are spare, it closes
the excess immediately, least recently needed first.

The page checks the fine set when the view settles, on a click or edit, when the load card goes and every 30 s
(`demandLod.ts`, notes/T-1206.md). The priorities are

1. the zone in view, once in view 2 s (a pan refines nothing); on a phone or tablet (`phoneLoad`) only a zone already
   fine: looking at a coarse zone leaves it coarse (a selection or an edit there still refines it), since the refine
   takes far more memory for a minute than its detail is worth;
2. the selected zones: a zone, a bubble selection (the zone in view), a station's zone, a trip's two ends;
3. zones edited in the last 15 minutes of wall time (stations added, removed or moved; a line's stops added or
   dropped, or its trains or cars changed: the zone in view if the line stops there);
4. other zones with bubbles on screen (`nearbyZones`);
5. every other zone reached.

Zones in 1-3 are always wanted fine. After a local edit result, an edited zone already open coarse
waits for the idle refresh 2 minutes later to go fine. Its coarse figures include the edit. It goes
fine at the next check if it enters 1 or 2 or if no local result remains. A newly reached zone
still opens fine. Further edits restart the idle wait. The end of the 15 minutes alone never
starts a solve, and waiting to go fine never causes a refresh by itself.

A fine zone in none of 1-3 for 10 minutes is no longer wanted fine, whatever the memory;
past the budget the lowest fine zone goes first (5 before 4, the least recently in 1-3 first); never one made fine
within 5 minutes. **Nothing is solved again only because time passed**: a zone open fine and no longer wanted so waits
(`leaving`) and goes coarse in the next idle refresh (below), or at once, with an ordinary solve, when the zones
really open fine are over the budget. Looked at again before that, it needs no solve. The save's list is the wanted
set, including zones waiting to go fine and excluding those waiting to go coarse.

The zones of the last two builds (a station placed or a stop added; one edit's zones are one build; `builtKeep`) are
spared both, however long ago: they stay fine however long left alone, and go only when nothing else droppable is left
over the budget, the latest build's last of all. The save keeps them (`demandBuilt`), so a reload spares the same
zones. A coarse zone goes fine only by entering 1-3. While the player's edits settle for the edit note
(`editsSettling`, [ui-map.md](ui-map.md) "Edit note") no check runs and every fine zone counts as just looked at, so
the held changes go at the next check after and a zone's ten minutes left alone start from then.

A zone reached since the last check opens fine (a station was just built there); in a game load's hold, a zone an edit
reaches opens fine too, while the other zones the load reaches stay coarse. A zone selected before the load's solve is
sent opens fine, or opens again fine if it opened coarse, so the solve covers it fine (`selectedInLoad`); one selected
after the solve is sent is refined by the first check after the hold.

The budget covers the zones each solving worker may hold. Count 0.0012 GB per million local trips a day
for a fine zone (the rate in `memoryCheck.ts`) and 0.7 of that for a coarse one.
The limit is 1.5 GB at 8 GB or on an unreported desktop,
less in proportion below (a phone or tablet that reports nothing counts as 4 GB, `deviceGB`; 0.6 GB in a 32-bit
browser). A game's first fine set is the save's (`demandFine` in its header, kept current by the page), else every
zone that fits the budget, the zone in view first, then the zones on screen, then the nearest.

A level change is a close and reopen: the pack downloads again (the browser's cache) and each holder opens it
at its new level (the aux worker keeps its copy, so the zone's cells are kept and asked of it meanwhile), one whose
solve in hand covers the zone once that solve ends; the shown figures stay until a solve covers it at its new level
(`flush` sends one as for a zone newly opened), the zone counting as open for the loading bar meanwhile. Zones changed
in one check reopen together, so one solve covers them.

Outside the idle refresh, that solve can be a **local refine** (notes/T-1609.md): in a solve without the barrier, a
cluster whose network its other populations hold solved and whose only new populations are zones opened at another
level (at most half its populations, never a market part, leaving a city frozen) solves those alone, each period through its rounds and the
capacity fit, crowding on the other populations' loads round by round as their last solve was priced on (`trail`;
without one, as that solve left them before its capacity fit) plus their own; the others keep their figures, so lines
carry the new zone's riders beside the others' as they were, and `plan` names only the refined zones; when every
cluster solved is one, the other zones' bubbles' sums are the last solve's, sent again. Its periods are never kept as
a whole solve's: an edit that goes on to a whole solve (an intercity one) solves the cluster whole at once; a city
edit ends at its local result, and the idle refresh (below) solves the cluster whole 2 minutes later. Every solve
records which of its zones were coarse (`Solve.coarse`); the zones shown from a coarse solve are `roughZones` (stars
and goals count them as any other), and the zone in view shown rough while fine is on its way is `refiningZone`
([ui-demand-views.md](ui-demand-views.md)). The demand cache's key marks each coarse zone's pack.
`?lod=fine` opens every zone fine and `?lod=coarse` every zone coarse, and neither changes them after.

**Calculate trips in less detail** (`display.coarseDemand`, [ui-panels.md](ui-panels.md) Performance): every zone
coarse, the zone in view, the selected and the edited ones too, so none is ever refined. Per browser, on by default on
a phone or tablet (`mobileDevice`), off on a computer. Faster sampling adds noise, most visible at small
stations (measurements in notes/T-4117.md). The memory estimate before a load
(`memoryNeed`) counts the biggest zone coarse too. Changed mid-game, it takes effect at the next check (at once, or
once the edit note or a load's card is done): on, every open zone opens again coarse; off, the fine set is made afresh
as a game's first (the save's `demandFine` while this game has made none) and those zones open again fine. Either way
it is a level change as above.

## Warm-up and the worker pool

**Everyday warm-up**. With several solving workers, worker 0 opens a synthetic 150 × 150 everyday layer
first. `demandClientPacks.ts` holds the others' city packs until it is ready. Workers share compiled code,
so they avoid competing to open big layers on baseline WASM.
To get the map on screen sooner, those city packs and the market packs also wait for the clock worker's
first whole state, at most 20 s (`STATE_HOLD_MS`). An early cache hit can hold worker 0's city packs too.

**The bubbles' chain.** By the time the page draws a round, a worker may have left it. Send the visible
cities' subzone sums ahead of the last result, once all periods have reached the round. The page adds them
at publication and keeps them until dispatch. Send the displayed day (default average) and weekday for the
view and nearby zones. Update `view` when either the zones or day change. Sending every zone would fill
the page's buffers, so keep the others in the worker (`keepSums`, notes/T-3493.md).

- Aux can map sums to cells or spread a selection's far ends (`flows`) at any round with a matching layout.
  Workers answer one question at a time. Give `flows` a head start before asking for slower longer trips
  (`icSel`), up to 1 s while updating or 5 s idle. Drop the request if the selection goes.
- Live station, trip, transfer and selection answers need all the worker's periods at the same round.
  During a barrier solve ask ahead (`wait`) for the round after the published one, starting at 0, even
  over a cache of that network. A worker queues the question until that round. If already past it, it
  returns nothing and the page asks again. A click can run one round ahead of the bubbles.
- At publication the page sends `go` to start the next crowding round for that group. This barrier costs
  a little time but prevents faster workers outrunning questions without changing figures. Ordinary edits
  skip it. A worker may already hold a network the map hasn't shown, so most questions there wait for
  the final. See [the whole solve](#the-whole-solve-after-an-edit) and notes/T-327.md.

The bubbles of a zone on screen at that final don't change meanwhile (notes/T-4265.md). Asked for again, or for a zone
first shown, they come from the solving workers, which answer at their next break from the last final each keeps
(`KEPT_SELECTION`): the sums, the trips by one purpose, and the trips with other places (`regLegs`, `airLegs`, the
airports' across the zone line included). The aux worker maps the sums onto cells while the zone's network has the
subzones of that final (every network it was set on since its layout last changed, `demandLayoutSpan.ts`, Rust
`layout_kept`; a span stretches over skipped versions only from the network of its newest, so a zone the aux worker
set up for an older version is set up again). The trips with other places are asked of the one solve whose market is
on screen (`marketVersion`, else the view's), since an edit's local result and the focus pool solve no market. A
worker answers them from every market part of that solve or not at all, never from some parts or from two solves. A
zone's legs are whole or there are none: when the workers can't give these trips, a zone on screen keeps its last
bubbles, and one first shown its first drawing, until they can. That is so after an edit that opens another market
pack (which frees the old parts), while some of a solve's market clusters are final and others not, and over a kept
result. Until the view is final, estimated bubble colors count local trips alone, even when the market's cluster
finishes early. This applies to totals and every purpose so the parts agree with the whole. The final asks again with
trips to and from other places. The station and trip tools also replace their estimates even if the view's version,
round and day stay the same. Networks on screen are not dropped from the workers however many newer ones follow
(`onScreen`, `pruneVersions`). After a kept result, a worker restart or a refused solve there is no last final, and
the train share waits for the next.

For a bubble selection, each population keeps its last final's selection figures until its next final. At a pass's
yield the worker answers from them when both the commute and any everyday layer match the final on screen. An
untouched city can still answer directly from its own final during another city's local edit in the same cluster. This
covers the local far end and purposes (`flowRail`, `purposes`, `flows`). Longer trips (`icSel`) use each market part's
rail figures and pair tables for that final. Airport squares come from the matching everyday layer, on the zone's
holder (`bareSquares`) for a split solve. A missing part or zone causes a retry. Split solves use the shown version's
holders and require coverage of all periods as for a live answer. A station's riders and a zone's trips by length
still wait.

## The first drawing

(`game/cityBubbles.ts`, Anita 2026-12-23) The first drawing of a city's bubbles never waits for a solving worker,
whatever the workers do and whatever it costs in memory. The full answer (`cellModes`: train share, trips with other
places) is asked for at once, and again (after 1 s, doubling to 8 s) while it comes back empty.

For each city and purpose filter drawn, including nearby cities, `LastBubbles` keeps the last full final trip legs in
this game. Matching version, day and source give the full answer immediately. Otherwise the last colours stand in at
once, even across a change of day. Under Purpose the bubble worker rebuilds each end from its last work and school,
errands and leisure, and other trips per cell. The split, sizes and hover stay together until the new split arrives.
An end without a saved split starts gray. Switching back to mode colours uses the latest available legs by mode.

If the cells are still loading, the drawing retries. A different cell count invalidates the entry. The oldest entries
go first at the [byte limit](memory-breakdown.md#major-in-memory-caches).

Without those legs or bubbles on screen, if the full answer is still missing after 1 s, `firstModes` asks the aux
worker alone for the city's trips with no train in them, from its bare copy, opened for this beside the zone's other
opens if it must be (`bubbleCopy`): the city in view's at once, then those of the cities beside it one at a time; one
that can't be had holds up no other, and one no longer wanted when its download arrives is not opened. The full answer
replaces that drawing. Where the newest network reaches the city, or its reach isn't known yet, the train share is
unknown, not 0 (`CellModes.noShare`): those bubbles are gray under every color scheme, their hover says the share is
still being calculated in the mode bar's place, and a selection's totals stay empty. A first drawing
(`CellModes.first`) is never cached or kept for a return, and never replaces full bubbles. Both the city in view and
nearby cities can have it before any figures are published, even after a worker fails (with no published days
`addBareViews` adds nothing). During a load, nearby bubble and full helper copies wait for both the save's city and
market downloads and the first frame with the viewed city's bubbles (`afterPaint` after `setBubbles`). The wait
follows the camera. It ends if no local drawing is needed or possible, including a failed first attempt. The viewed
city can retry while the helper starts nearby copies. The helper uses the bytes from a city download already underway.
A full copy waiting for other downloads is discarded if the city leaves the view. Solving workers can still be opening
their packs when the helper starts those copies. A copy no reader needs closes once this game's network is in and a
shown solve covers the city, even during the load. On a phone one worker solves and draws, so copies wait for a kept
result or the end of the load (`phoneLoading`). `cityBubbles.test.ts` holds the rule: its solving workers never
answer. The recorder's `dm-tag` entries say how far the bubbles in view are drawn (`demandTrace.ts`).

The station and trip tools use the same first drawing and retry rules as the bubbles, for all purposes
(`map/cellLegs.ts`). The station count sums both ends across the zones its circle touches ([Placement
help](ui-building.md)). Trip snapping uses only the focused zone. The helper copy stays open until the last reader has
its full answer or stops. An attraction's hover says its transit share is still being calculated while it waits for
its zone's, including when a bare answer has no share. One that no zone on show reaches has neither visits nor a share in
its hover.

## Whose figures they are

The figures shown belong to one numbering of one game's lines. As the lines are numbered again (a load, or a repair after
a crash; never a side switch), the figures in hand are put away in the same moment, so what reads them checks nothing.
Their network comes a moment later: if it is the one they were worked out for, they come back; otherwise they go, and
their solve is stopped. A game's kept result shown before its lines are numbered is in the new numbers already and stays
for that one numbering (the next load or repair drops it); the last game's figures and solve go as it shows. It is not
shown for the network in hand, whose figures come back. All of it is in `workers/demandClientPublish.ts` (`putAway`,
`judgeAway`, `forgetFigures`). The clock worker gets the figures shown again under each new `gameStamp`.

## Clusters

(`workers/demandClusters.ts`) Each worker splits the network into clusters that share no rider and solves each on its
own sub-network: the cluster's stations (in snapshot order) and its lines, with their own route nodes, mapped back to
the whole network's in every result and answer. A cluster is joined up from populations, stations and lines: a line
joins its stations; a station complex joins its stations; stations within 1 km join (merged platforms are 100 m,
walking transfers 300 m); a city joins every station within 30 km of its cells' bounding box (the 3 km walk and the 15
km ride from a home group's centre); the regional market, when open, joins each of its own 6 km zones to every station
within 30 km of the box of that zone's sites (its rides reach about 17 km; `MARKET_REACH_M`,
`IntercityApi.zone_boxes`), one node per zone, so every station in a zone's access lists is in that zone's cluster,
and two networks meet through the market only where one 6 km zone reaches both. Clusters are worked out afresh for
every network, so a station or a population that reaches two of them merges them.

Each cluster the market reaches holds a part of the market of its own (`IntercityApi.beside`, sharing the
composition's sites and zones, kept by the cluster's market zones' world ids; a part keeps the composition it was made
from while its key lasts, so a pack opened elsewhere re-solves nothing), set on the cluster's network alone: its pairs
are those between zones its own stations serve, and a pair whose ends lie in two clusters is in neither, its trips
fixed in the pack's totals like any other pair with no rail path. The market's figures are its parts' added up: rail
from each, the trips, pairs and corridor trips (which need no network) once, from the composition of every open pack,
which is what a reload composes every part from: a part of it if one holds it, else the composed market itself,
answering as on no network (`bare_summary`). A part of an older composition carries no rail to the places opened
since.

The corridors (place pairs with longer trips or commutes) are a table no network or period changes: each pair's
places, its longer trips and commute legs a day, and its shares by plane and by car. Nobody holds it whole, since it
grows with the square of the places (notes/T-2136.md). The page has each market's book (game/demand.ts `CorridorBook`:
each place's totals with every other place, and its own row), sent once by the worker holding period 0's market (after
`corridorsAgain`, any worker's next result sends it again); a view that needs one place's or a few places' rows (the
zone inspector, the city view's selected zone, the trip graph's far end, the trip panel's pair, the selection's own
modes, achievements) asks every solving worker (`rowsOf`), takes the first answer and keeps the last 48 asked; the
zone in view's and up to 16 built zones' are asked as a market's book comes, since a worker solving answers only at
its next break. Each period's result carries the key, the period's factors of the trips and legs and the rows with
rail, each with its two places and share by plane. A kind of day's corridors are the book times the day's scales plus
its rows with rail, so no publish or view walks every zone pair. A cached result brings the rows the page held when it
was written (the zone in view's first, up to 16 places); any other place's wait, as a loading zone's figures do, until
a worker sends the market's book (`rowsCanCome`). Rows asked when a worker is replaced, grown or shrunk end empty at
once (the ask may be lost), and are asked again when a replaced worker's first result comes.

A market zone no station reaches is in no cluster; with none reached the market is a cluster of its own with no lines,
solved once and kept. Lines and stations no population reaches are in no cluster and carry nobody. Under the split
pool, the page sends every open zone's box with the plan and relays the market holder's zone boxes at solve start so
every worker splits clusters identically without holding every pack.

Every population of a cluster crowds on the cluster's own loads, which are the whole network's there, since no other
population puts a rider on its lines; so the figures are the same as one solve of everything. A worker keeps what each
population last solved, and a cluster whose sub-network, populations and rounds are unchanged since keeps its result
untouched: after an edit only the clusters it touched are solved, and the others' figures are read from their
populations as they stand. A cluster whose lines moved only by noise keeps its result too: the same `shape` (the
cluster's stations, complexes, upgrades, passages, bus stretches, fare multipliers, stops, cars and hop km, its
cities, market key, rounds, fares and frame), the same population objects each holding this worker's periods from a
whole solve (none from a local refine), every run time within 0.5 s and trains an hour within 0.2% of the network the
cluster was last solved on (not the network before, so drift cannot add up), and its span exactly that network's. The
settle moves lines no edit touched by about that much; one train more on a line is past 0.2%. Such a cluster is
re-keyed to the new network unsolved (`held`, `heldQ` and its capacity-fit ratios under the new `sig`).
Every worker splits the same way from the same inputs.

## Each population on its reach

(`reachView` in `workers/demandClusters.ts`) Within a cluster a city's commutes and everyday layer are set on their
own network: the stations within 30 km of the city's cells' box (`CITY_REACH_M`, the test that joins it to the
cluster: past the 15 km ride from a home group's centre up to 9 km off its cell, and the work and activity ends walk),
and each of the cluster's lines with a stop among them from the stop before its first such stop to the stop after its
last, every stop between kept (a line that leaves the reach and comes back needs no change of trains). The stops
outside are those pads alone, where none of the city's riders board. The regional market's part solves on the whole
cluster, since its longer trips ride across it. Every round each population is given the cluster's loads, all
populations' summed on the whole network's route nodes, on its own route nodes; at a pad its boardings are the riders
already aboard (the line's load leaving the pad), since the left-behind model runs each train from its run's first
stop. So a city's search, tables and passes grow with its own reach, not the cluster's. Each population's crowding
rounds stop when its own loads settle.

**The market's pass by a window of zones** (`IntercityApi::pass_window`). A zone pair's logsum reads the route costs
from its home stations to its destination zone's stations, and fills those stations' columns of trips (a commute's or
outing's trip home fills its home stations'). So the pass goes through the destination zones in the order of their
centres' x. A station's route costs, the same with the planned first wait and its fare km are held from the first zone
that reads them to the last; its columns of trips (longer trips, their lean, commutes, each everyday purpose) from the
first zone that touches it to the last, when they are assigned along its strategy and dropped. The strategy, searched
at the first read, is kept to then within 192 MB (`WINDOW_STRATEGY_BYTES`, the stations assigned soonest first), else
searched again. No station x station table is held (measured on all of Japan: notes/T-1169.md). A station's loads are
its column's, added in the window's order (rounding apart, the figures of one table of every pair). Each destination
is searched as the window first needs it (`pass_searched`), the cities' cached tables dropped first (the market solves
last in its cluster). The longer trips' zone pairs are dealt in chunks ([Access and sampling](demand-market.md#access-and-sampling)), so the
logsums and the far-zone table shrink with the pairs; the far-zone table a station click reads (`station_flows_day`)
holds only the entries a station's zones can fill (`StPattern`), and the zone pairs are counted before their table is
made, so it is never grown by doubling. While a pass runs, the table's start half (trips starting at a station, by
destination zone) is filled one zone's column at a time and copied back to row order at the end, the same to the bit
(notes/T-2653.md). The commutes' and outings' trips home look a station's entry up once a pair.

## Solving clusters

Each cluster decides what it can reuse. A normal edit takes this path.

1. [Keep unchanged periods](#what-an-edit-leaves-as-it-is). If eligible, [solve locally](#the-local-solve-after-an-edit)
   on frozen loads. Show [periods as they finish](#period-by-period). A [city edit](#a-city-edit-ends-at-its-local-result)
   can end here.
2. [Solve whole](#the-whole-solve-after-an-edit) where needed, replacing local figures cluster by cluster.
3. [Refresh](#the-idle-refresh) remaining local figures quietly after 2 idle minutes.

Loads and zones still missing figures use [the barrier](#a-solve-with-the-barrier). A newly opened zone with
bare figures can already take the edit path. [A newer network](#a-solve-runs-to-its-end) may wait or interrupt.

### What an edit leaves as it is

A period reads its own trains and times in each direction. Even trips home use that period's station
pairs. Money, purpose and weekend figures combine the five periods afterwards.

- With layout unchanged, keep station access and subzones. `Service::same_periods` requires identical
  trains per hour, times both ways, span, gaps and extra stop times for that period. Missing span or gaps
  means all ones, missing extra stop times all zeros.
  Setting unchanged fares preserves the results too.
- Crowding belongs to the cluster. Keep a period for a whole solve only if every population kept it
  from a whole solve on those inputs (`psig`). Restart the others at free flow. A change confined to
  one schedule level affects three periods at high, one at medium or low. A served station added or
  a fare change can affect all five.

**Stations on no line** are left out of the network demand solves (`serviceFromSnapshot`; passages with an end among
them too), so building stations ahead of their line changes no key and starts no solve; their positions still reach
zones, whose packs open ahead of the line. The line then comes as one edit against the last solve, solved locally like
any other.

### The local solve after an edit

Solve the changed city populations through their rounds and capacity fit (notes/T-1733.md).
Station or stop changes and changes to trains can touch a city's view. Ignore run times within 1%,
trains per hour within 5% and service span within 0.06 (one daily train's step). A line clipped to
at most three stops with a pad at either end only crosses the view. Ignore its trains, times, span,
gaps and extra stop times until a whole solve.

Keep a period's figures and `trail` if all populations hold it on the same inputs, even locally,
and each touched view still matches its last actual setup (`setOn`). A skipped zone can be marked
current without setup. Next setup drops periods changed in its view, preserving those changed only
elsewhere. A following whole solve can reuse whole periods, so changing one level costs its periods
twice at most.

**When to skip local work.** Split holders exchange `facts` and decide together. Otherwise one might wait
for loads another never sends. They need the frozen populations' complete trails for changed periods and
the market's solved periods. Without a market they need at least one untouched population.

For an intercity edit, skip local work if nothing local changed or the touched populations took at least
35% of the changed periods' pass time in the cluster's last whole solve. A dominant city would only delay
the final. Sum times across holders. Missing timings (e.g. after changing detail) disable the cost test.
A city edit keeps its local solve because it can finish there. Split workers use the first dev `?localShare=a,b`
override.

Each round crowds on the others' loads as that round of their last solve was priced on (kept per population, period
and round, `trail`), plus their own, so with
nothing changed it repeats the whole solve; the market's are read through its old route nodes, mapped from the network
they were made on to the new one by line and station ids (`solve.ids`), never through the networks between (`Kept`,
demandWorkerNet.ts). Each is sent as a cluster result marked `local`, its cities the touched zones, after those zones'
subzone sums (marked `local`, kept apart on the page until the whole solve's of the same round are all in), so their
bubbles follow the figures: the page puts its lines (except those shown at other fares), their stations and those zones'
views in (never the market's own figures). At the completed local result those lines leave `linesPending`, releasing
their clock and payment holds and ending their contribution to `behindDays`. On an intercity edit they stay in
`linesCalculating` until the whole result arrives ([ui-inspectors.md](ui-inspectors.md)).

### Period by period

(notes/T-2624.md) Each period runs through two crowding rounds first (`EARLY_ROUND = 2`) and sends that early result
as each period finishes (the page shows it without clearing the pending label or settling `cityVersion`), then refines
through round 3, the market window and the capacity fit to the final (bit-identical to running all rounds at once).
Each period's result goes as its period is solved, the periods whose trains an hour changed on one of the cluster's
lines first (an edit's trains can change nothing at a level, a line at its most trains an hour) and the others
together with the last, else in period order, the morning peak first (the order changes no figure); the last goes
after the zones' sums as above. While every solving worker solves locally and `whole` has not gone, the page shows
each step before the last (`localStep`, workers/demandSteps.ts): the cluster's lines take the solved periods' figures;
an unsolved period keeps the figures shown before the first step, except on a line the edit changed (its stops, trains
or cars), where it gets the change of its level's solved periods in proportion, gaining at most as many riders an hour
as they did; riders a day and boardings by stop are summed from the periods and the lines' stations move by their
change. Zones, purposes and bubbles wait for the last step, which is the completed local result above.

For an intercity edit, send `whole` 8 s after showing the local results. That lets a following edit
build on them locally. A worker waits at most 5 minutes for permission to proceed or finish locally
(`WHOLE_WAIT_MS`), in case a peer never sends its result.

### The market's pairs in a window

(notes/T-1735.md) When the edit's longest changed run (between the unchanged stops either side of a line's changed
ones: a stop added or dropped, or a hop's run time past 1%, trains an hour not counted; the edit diffed against the
network the market part last solved on, measuring the span in the first
period's forward times) is at least 20 minutes, the local solve also re-solves the market's pairs with
an end in a window of zones, in a population of their own beside the frozen market (`IntercityApi.set_window`): the
zones with a changed station in an access list, then the zones whose nearest station is within that run's minutes by
rail at free flow (at most 180), ranked by demand per new station decayed by distance (`(pop + 2 * jobs) / ((d +
20)^2 * new_stations)`), while the window's stations stay within 9% of those the market searches or 800, whichever is more
(zones whose stations are already in the window are included free). A line whose trains at some level go to or from
none (switched on or off) opens the window too, its stations counted as changed, with no reach past the zones that
have one of them in an access list unless a 20-minute run also changed (notes/T-3600.md).

Each pair is searched towards its end in the window alone: a pair starting there and ending outside is priced on the
route costs the other way, a leg ending outside (a trip home, or the trip out of a pair kept under its home) is
assigned as the leg the other way turned around onto the same lines (with longer trips boarding at planned waits in
both directions). It is solved against the rest of the network (the touched cities' last round plus the frozen
non-window market, less the window's old loads from `window_loads`) over up to 2 crowding rounds (skipping when
uncrowded), then held to the trains' room with them; the result's loads are the frozen market's less those old loads
plus the window's, each purpose to its own. Whatever is counted on the market's riders (fare extra, base extra, load
of crush, lean) keeps the share of them the window leaves at each route node, and riders it adds bring none until the
whole solve (`applyWindow`, workers/marketWindow.ts). A shorter edit (a city line, a train count) leaves the whole
market frozen, and so does a city edit, whose result is final. The window's pairs are taken from the market part's own
tables when the new network serves the same zones and joins them by track the same way (`set_network_ll_beside`), else
dealt from nothing.

**After a market recompose** (notes/T-4640.md): when an edit opens new market packs so the market is composed again, a
solved part of the old composition whose 6 km zones are exactly those of a new cluster is kept through the local stage
(`spareParts`) and freed before the whole solve begins. The local solve freezes that old part while running the window
on the new composition, matching zones by their global ids. It never ends at the local stage (`ends` is false), so the
whole solve on the new composition always follows.

### A city edit ends at its local result

(notes/T-2188.md) An edit is an intercity one when, against the network the market part last solved on, it changes
what the market's trips pay (the fares, a line's own multiple or distance fare, a station's fare zone), switches a
line on or off at some level, adds or drops stops where the run between the unchanged stops either side is 20 minutes
or more (one far stop is enough; at a line's end, to that end), or moves an unchanged stop list's end-to-end time by 3 minutes or
more either way in any period (`RUN_SHIFT_MIN`, usually beyond a train-count edit's dwell and shared-track effects). Any other
edit is a city edit. One that touches no population past the views' tolerance (more trains on a line at its most
trains an hour) ends at once with nothing solved. A worker whose edited clusters are all a city edit's says so in its
`plan` (`final`), and its local solve opens no window (the market stays frozen). Once every solving worker has said
so, the page sends `endLocal` instead of `whole`: each edited cluster keeps its local result as solved on the new
network (every population's periods solved locally marked `LOCAL`, the market read through the route nodes it last
solved on, mapped straight from that network to this one, so a line or stop gone for a moment and back still has its
long trips' riders), the solve's final goes at once, and the zones it did not touch keep their bubbles' sums. A split
worker can report the agreed local stage even with no touched city of its own.

The lie: until a whole solve, the zones the edit did not touch and the market keep the loads they last solved, so they
do not react to the edit's crowding, and the market keeps its routes. A later local solve takes a period held from a
local solve as it is when its inputs are unchanged (`keptOf`); the whole solve's period keeping never does.

### The whole solve after an edit

Solve changed clusters one at a time, the zone in view first, then the selected city's cluster, then the
rest. The first can run period by period when several periods remain. They share no rider. With no local
result shown (including a restart), show early periods as in [Period by period](#period-by-period).
Lines priced at other fares keep their figures until the final.

Only **without a holding plan** can the first cluster send an edit's free-flow preview. It must include
the viewed zone, have no local stage and have a reason to preview (a new line or changed stops since the
shown solve, `noPreview`). This gives those lines figures over older estimates.

A zone still showing bare figures can get estimates before the final (`fillNewZones`). With a holding
plan it takes the cluster's early result once all five periods are in. Without one, finished periods can
also combine with the preview's remaining periods. Stars wait, focus can take the zone and bubbles stay
bare until focus or a final covers it.

Each cluster but the last is sent as soon as it is done, as one result per period with that cluster's figures alone
(`result.cluster`), and the page puts its lines, their stations, its zones' views and, if the market is in it, the
regional market's into the shown result at once. Network totals wait for the final. After an edit the
worker reads final figures once and sends them for every round. Only the final shows.

Set up a cluster when its turn comes. Until then it can answer from its previous network. Keep six recent
versions where possible, always protecting the current and on-screen versions. A question can use a retained
version immediately while the cluster still holds its final. Published clusters answer on their new version.

The top bar's faded split and "before your last change" speak only for a zone still being solved (`plan`,
`demandSolving`). The status tag says "Calculating trips…" through the whole wait, including changes queued behind
a load or an edit and consecutive calculations of the same network. The same pack and detail check that decides
whether a final needs another calculation also counts that wait before the final and through any gap before dispatch.
A market pack already on its way counts even after the player moves on, since opening it can require another
calculation. The edit note holds the level check until the edit settles. The bar stays through that check and
any city it reopens, ending on the next tick if nothing follows. The bar and hover use the same time left
(docs/ui-panels.md "Status and busy tags"). The recorder
tracks the local and whole stages after an edit and the rounds with the barrier (`demandStep`).

### The idle refresh

A local final (city edit or local refine), zones waiting to go coarse or a twice-refused ordinary
solve owe a refresh. A cached local final starts the same wait. Allow 2 minutes after the later of
the last edit and solve end (`REFRESH_IDLE_MS`). Wait for no pending work and a running game or
recalculation while paused.

Reopen waiting zones at their wanted levels, fine or coarse. If a zone reopening fine is in view
or selected when the packs are ready, send an ordinary solve. Otherwise solve the same network
whole in the affected periods, including
periods held locally. Keep it quiet, without status or clock cap, and replace the figures on completion.
An edit follows the [whole-solve restart rule](#a-solve-runs-to-its-end). If it must wait, show the
refresh as an ordinary whole solve.

### A solve runs to its end

Keep the newest waiting network on the page until the current final shows, then solve on top of it.
An edit before dispatch joins the load. A waiting edit doesn't extend the load's own clock hold.
A previous game's solve, a rough solve or a dead worker's solve cannot block dispatch. Wait only for a
ready pool and the required packs (notes/T-1734.md).

**During local work** (`firm`). A network arriving in the 8 s gap before `whole` goes immediately.
One already waiting goes at the local result if at most 60 s have passed since the first dispatch in
this chain of local solves. Beyond that it waits for the final, so rapid edits cannot starve whole solves.
For the first 10 s, within that same 60 s, assume a quick handoff. Count no second solve in the time left
and do no refinement aside (notes/T-3616.md).

**A newer edit stops a whole solve under 40% done** (notes/T-3925.md). Whole work starts at dispatch
with the barrier, when all workers report no local stage, or when the page sends `whole`.

- A changed border table always interrupts whole work. A pack or detail change alone never does.
- For another edit, compare elapsed time since dispatch with elapsed plus estimated time left. Use pieces
  for a barrier solve (`wholeLeft`), work units otherwise (`unitsLeft`). Wait if unknown. Restart only
  below 40% **and** while the chain without a final is younger than one estimated solve (`restartFrom`).
- Workers stop between population passes. The edited cluster already moved to the interrupted network,
  so a restart can lose its local stage. The progress bar resets. Final figures match a single solve
  bit for bit (`checks/t3925-restart-solve.mjs`). Later in a solve a local result on top of its final
  gets the edited lines there sooner. The chain limit aims to land a final within about two solves even
  during steady building. Meanwhile only focus can work on the held edit, in the viewed zone.

`gameSolved` starts when the first non-rough last round arrives, before its view is ready. An edit in
between counts as an edit. Achievements, stars and goals use `settledDemand`, the current network's
average day before zone overlays. A city edit's local final qualifies.

### A solve with the barrier

Dispatch with a barrier for load estimates, an unsolved load under hold, the cached network being solved
again, or a city missing from both the shown views and the latest finished solve.

1. If at least two clusters need work and one has priority, solve the highest ranked alone through
   every round (`plan.ahead`). Show each round where estimates are allowed, alone on an empty view.
   Over other figures see [the selected city](#the-zone-in-view-first).
2. Solve the rest together round by round, reading the first cluster's final from its populations.
   Without a priority cluster all step together from the start.

Each group counts rounds separately. `go` names the group. Route questions by zone so the first
group can answer at its final while the second still waits for a round. As loads arrive, `rests`
identifies passes that can be skipped for progress estimates. Add cities in registry order so pack
arrival order can't affect the bits (notes/T-326.md).

When a whole load shows estimates, each worker starts each group with the cities whose morning it owns, after the
holders agree which periods to keep. As soon as a city's commutes and outings have their morning, it estimates
the remaining periods from it, leaving kept periods alone. It sends the city's figures and bubble sums to the
page and drops the temporary periods before answering questions. If any estimate fails, the city waits for the
ordinary round. The morning itself counts as that city's first pass, so the worker skips it in round 0.

### Figures with a hole never replace finished ones

(notes/T-7606.md) They are never cached either. A worker reading out a period says so when a population it counts
holds no solve of it (`holeIn`: those riders would read as 0) or a total is not a number. The market's period another
worker solves is no hole, nor is a city that was solved and has no trips. The page also refuses a complete set of
periods in which a zone is in some and missing from others; a zone absent from all five is
omitted and reported on twstats without blocking publication.
A refused network is asked for again once with nothing kept (`fresh`: every cluster, every period). If that has a hole
too, the last finished figures stay, "calculating trips" ends and a waiting edit goes; the page counts that solve as
over, lets its workers run to its end (`go`) so nothing waits for their job, and schedules one quiet refresh 2 minutes
later if the refused solve was not itself a refresh (a twice-refused refresh owes no other). On a first load, with none of this
game's to keep, the solve goes on and shows what it has: whatever is missing or not a number counts and pays as 0
(`holeAsZero`), until a later solve. A hole in a rough solve waits for the whole solve that follows, one in the focus
pool ends the pool. Each solve with a hole sends twstats one line (`figuresHole`). A cached result with a total that
is not a number is a miss.

## The zone in view first

For a load showing estimates, the city in view at dispatch and then the other requested cities go first within
their cluster. The page collects the cities' morning estimates as they arrive, so panning to one already calculated
can show its trips and local bubble colors even while its worker calculates trips between cities. These estimates
have round -1 and no line or station figures. They never release the clock or the loading card. Each group's
first round replaces its own estimates, including their bubble sums. A newer load or edit supersedes any
pending estimates from an older solve.

**Opening order** (notes/T-1533.md). Download the viewed pack at high priority ahead of markets and
other zones. Move it ahead of queued opens on each holder, even after queuing (`first`). City packs
open one at a time, markets together afterwards. A large composition can monopolise a worker, so city
downloads go first. Aux answers bubble questions between opens.

**A rough solve** (`roughSoon`). While packs delay the whole solve and no focus pool is alive, solve
the reached, open zone in view alone without the market. Queued opens wait for its free flow. During
the hold only a shown cache permits this, since filling its gap can release the card sooner.

- With no final, estimates can fill the view. Over a final, fill the missing zone's own view and keep
  existing line figures. A long line would read near zero with just this zone's riders.
- Even a zone with figures can run rough for new lines or changed stops. Round 0 can supply missing
  line figures, never replace an existing line's figures with rough ones.
- Rough rounds never count as the whole final or enter the cache. The whole solve replaces them.

**The city view's zone next** (notes/T-2453.md). A selected city follows the viewed zone in downloads
and opens. Selection reorders queued opens immediately, clusters at the next dispatch. In a barrier solve
it can go first if the viewed cluster needs no work or focus already has the viewed zone (`focused`).

**When the hold ends** (`checkHold`). A network with nothing to solve can finish on bare figures.
A cache of the latest network can release the clock once every viewed zone is cached or open with
figures. Otherwise the load can release at round 2 (`HOLD_ROUND`, two crowding rounds), with round 3
finishing in the background. The cluster ahead counts if it covers the view. If the selected city's
cluster goes ahead instead, focus finishing the viewed zone also suffices.

**Questions about the selected city.** Over other figures (focus or the previous game), `selectedRound`
inserts each available round of the cluster ahead for an unsettled selected city or viewed zone without
focus. Other zones and lines wait for its final. Ask focus about its own figures. Otherwise for an
unsettled zone during a barrier solve ask the next round even over a different version (`target`).
Workers can't answer a past round, so `lengthsAhead` asks at each round's start and the city graph
uses the shown round's answer when opened. Inserting a round without changing the view's version or
round bumps `demandAskTurn` so the graph and top bar hover ask again.

**The focus pool** (`demandAside.ts`, `demandFocus.ts`). To spare memory, skip it on phones, tablets,
devices reporting at most 4 GB and 32-bit browsers, or after an out-of-memory failure (`ranOut`).
One worker solves all periods. It handles
aux questions between populations. Before the network arrives only a cached viewed zone can need it for
questions. Under the hold it can also solve an edit held behind the load. Once the hold ends,
a viewed or selected zone needing figures can get its own solve. It runs like a rough solve (no market, the free-flow
round from one period, with estimates), but through every round and
the capacity fit, kept as solved (`solve.keep`). The main pool goes on solving and opening meanwhile, so the zone
takes about its own time, however big the save (notes/T-2045.md). Each round shows as the zone's figures and its
lines' (`onlyLines`): alone while nothing else is shown, else put in the shown result as a cluster solved ahead is,
and the load's own estimates keep them wherever the focus solve is as far on or done (`withFocus`). Its last round
ends that city's bar and wait (`focusZones`). Outside the hold, the load in hand counts only the viewed set, so other
zones and markets open in the background. The card and clock still follow the game load rules above.

**The city view's zone** (`focusTarget`). The pool solves the reached zone in view first, then a selected city that
has no figures or only an estimate. Moving the view can supersede the current solve. Questions about a zone shown from
the focus pool go to its worker (`ask`, `target`, `cellModes`). It holds at most three zones (`FOCUS_MAX_ZONES`),
oldest closed first. Figures survive eviction, and revisiting the zone reopens it for questions.

**With a cached result shown**, only zones covered by the cache keep its figures. For those zones the pool answers
questions from round 0 (`focusAsked`) until the main pool has a round of the zone. Other zones still get every focus
round, including when the cache arrives mid-solve. When neither view needs the pool, it finishes its current solve and
outstanding questions before closing (`retireFocus`). The main final replaces focus figures. A network change or
worker failure also ends the pool. The figures it shows leave out the regional market's longer trips and the riders
other zones put on shared lines, so the whole solve's final moves them a little (notes/T-2045.md); that solve itself
is untouched and its figures are the same to the bit.

**The zone in view aside** (`refineAside`). With automatic detail and a firm solve (`firm`), the zone in view gone fine waits for
that solve's final, which covers it coarse. A zone still shown coarse during an idle refresh can
also be refined aside even though the refresh covers it fine. Its final replaces the side result.
An edit of the zone in view held behind a firm solve waits as long. (While a
load's card is up only the edit counts: levels wait for the card.) If focus is available it serves that
zone alone (for a held edit, 1 s after the last edit, `REFINE_QUIET_MS`, so edits arriving together start it once),
solving it with the newest network (fine), each round shown as the zone's figures and bubbles, and as the figures of
lines the shown result has none at all for, or only an earlier round's or network's from this pool (new ones only; a
line whose stops changed keeps its shown figures, carried onto the new stops). Every other line and station keeps the
shown figures (`withZone`, `aside`): from the zone alone their riders read lower than the shown ones, a long line's by
far the most (notes/T-2793.md), whatever an edit held meanwhile did to them. Those figures stay over any solve that
covers the zone coarse or is of an older network, its final included, and the pool ends when a solve of the main pool
of that network shows the zone (its local result or final) or at a newer edit. They carry the same lie as during a
load; the main pool's solves are untouched. With nothing of the game shown yet they wait for the load's first figures
(`refineShown`).

### One period first

Free flow can be expensive five times over. For a rough solve, try estimating the other periods from
the worker's first. Each keeps its own network and graph but takes the first period's mode choice,
scaling loads and places by trip shares for commutes and by purpose for everyday trips. Solve any
market directly. Rough solves crowd on from estimates and leave nothing for whole solves to reuse.

An edit preview can estimate from the first period. Always replace edit estimates before refining so
the rounds and final match to the bit (notes/T-1538.md).

While a solve steps through its rounds, the bubbles' sums for a day not sent with the round or for one purpose, which
only the live state holds, are asked of the next round and answered on reaching it, and bubbles overtaken by a newer
round still show while the zone has none.
