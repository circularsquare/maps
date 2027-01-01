[Back to the spec](../SPEC.md) | [Demand rules](demand-rules.md)

# Demand: answers for the views (4.4)

Loads by purpose, transfers and the trip explorer; the interface side is in the ui-*.md files.

**Loads by purpose** (T-158, the map's purpose filter, [ui-demand-views.md](ui-demand-views.md)). Every period's result also
carries its segment loads, boardings and alightings split by purpose: work is the local city
populations together, then the everyday layer's six purposes, then the regional market as
longer trips. The everyday layer's purposes are kept apart inside its pass: its pairs are stored purpose by purpose, so one station-pair matrix is filled
by a purpose's pairs and then packed into that purpose's columns
(origin stations and trips, by destination), and the matrix reused for the next. One walk of each
destination's strategy then carries every purpose at once, a lane per purpose (T-433,
`assign_lanes`): each lane does the kernel's assignment arithmetic in its order, so a purpose's
loads are those of assigning it alone to the bit, and the total is the purposes' sum, which is
what crowding reads. Each purpose's loads are averaged across crowding rounds like the total, so
they still add up after every round. Nothing is solved again per purpose and mode choice never
sees the split. The kept purpose loads are 3 arrays per purpose per period (one float a route
node each), and each result message carries 8 purposes x 3 arrays. One purpose's local trip legs
per cell for the bubbles come from `EverydayApi.cell_modes_of(kind)`, asked of the solving
workers on demand (`purposeModes`) and answered only from a finished round, like stations; work
alone is the commute sums the bubbles already have.

**Transfers** (T-176, for the complex map, [ui-inspectors.md](ui-inspectors.md)). A station's flow is everyone there, so
loading alone forgets which line a rider arrived on. `kernel::assign_od` keeps it: when
a route node's riders leave the train at a station that is not the destination (at their own
station, or by a walking transfer under M100–M104), the riders and the edge they arrived by
are noted on that station's list for this destination. A station is loaded after every node that
feeds it (the walk goes farthest first), so when it splits its flow over its useful departures the
list is whole, and each arrival splits the same way as everyone there: riders x that departure's
share, added to the slot of (arriving edge, departure). Slots are laid out once per graph
(`xfer_index`; every edge from a route node to a station, then that station's boarding edges in
order), so a slot is a pair of route nodes, line, direction and stop in and out: platform to
platform, merged demand stations included. The loads are `assign`'s to the bit; the transfers are
counted beside them. Every population does it (commutes, the everyday pass with all its purposes
in one array, the regional market), each round, averaged across rounds with the loads' weights.
The everyday walk notes an arrival's riders summed over its purposes' lanes, so its transfers
equal the purpose-by-purpose count to float rounding, not to the bit (T-433).
Check: at every station the transfers leaving equal its boardings less its first boardings, and
the commutes' transfers equal all boardings less entries.
Query: `transfers(sel)` on each API gives (route node in, route node out, riders) for every
pair with either end at a route node marked in `sel`, for each period held; the worker adds every
population's and period's by pair and answers the `transfers` message with the route nodes of one
complex, on request only (never pushed with results). The client adds the workers' answers and
names each end by station and line, both runs together (`complexTransfers(members)`).
Counting costs nothing measurable, so transfers are counted every round rather than on the last
only; loads with and without counting are bit-identical
(`transfers_account_for_every_boarding_after_the_first`). Costs and memory: notes/T-147.md.

## Selections

**Market trips** (T-3509, Anita 2026-11-18). Trips within includes the place's own longer
trips and long commutes in its train share and goals. Before the first line only local trips
count. Bubbles count the end in view, both ends within the place. A selection or station
lists places and draws far squares, within its own zone from 50 km out. For selected fractions
of 600 m sites and station totals matching entries and exits see
[Distances and the regional API](demand-market.md#distances-and-the-regional-api).
Unopened places count by place only, exactly for far places and by the selection's departure
and attraction shares for near ones. Spread a selection's sampled rail over reachable destination
squares by trips. Station rows keep the samples.

Far totals retain even pairs below the [rail cutoff](demand-market.md#access-and-sampling).
The explorer prices them together per square and far place at centre costs (`Market::lumped`).
Place bubbles retain them too. Far squares with only these trips need at least 0.5 legs to show.
Even at zero rail share the explorer can show the best route. For "Not traveling",
`Market::apart` weights island pairs by departure and attraction shares, including unopened
places. Remove their share from car, assigning it to available flights. After rail, `corridorAt`
counts the stranded remainder including carless commutes. Use `apart().own` within a place
and `everyday_place_legs` for outings. Far-zoom bubbles use this correction for Trips within
only, leaving trips to other places uncorrected.

The workers answer on request from station pairs and the riders at each end by subzone and station.
`cellModes` and `stationRiders` spread a subzone's riders over all its cells by weight. The station's
catchment and far end are approximate within that group. Only commuters at home split into people
walking and riding to the station.

For commuters living or working in selected cells, `flows_day` starts with gravity trips by land part.
The totals match the cell counts. Transit follows the stored pairs, walking takes its remaining share
and driving the balance after trips with no way across (also counted separately by both local APIs in
`cell_unreach_day` and field 14 of their summaries). The smallest far cells holding up to the last 1%
of commuters go into separate omitted totals by mode.

Within each far subzone, `far_reach` puts transit riders only on cells whose cheapest access together
with the selection's passes M97, allowing eligible home rides. It falls back to all cells by weight
when none qualify, preserving the subzone total. It never retests the whole walk. Outings use
`selection_sparse_day` by sample, reading ranges indexed by the selected end or filtering before
weighing. Only far cells reached go back to `workers/selectionMerge.ts` for addition.

For merged bus stops, `busmerge.rs` divides boardings, disembarkings, purpose counts and riders among
actual stops by population and jobs within 400 m assigned to the nearest stop, after adding a quarter
of the group mean to each stop. Without any mass, shares are equal. Loads within the group follow those counts.
Transfers within a group use common stops and those weights. A commuter catchment query instead shares
each cell in proportion to 1 / (metres to stop + 50)² and scales the far end accordingly. Walks between groups use the nearest actual pair for transfers, bubbles and
platform crowds (`out_pairs`). The explorer uses the nearest actual stops for the selected endpoints.

## The trip explorer

The explorer includes ferry fans in the chances and shows an ordinary rider's routes and effective
time. Chances precede the final capacity limit. A walk beating every station pair
can give `WALK_FURTHER`, with the quickest pair's real minutes in slot 44. To explain riders
counted for a wider group it can still list a route with the access and walk limits lifted, leaving
the cells' own chances unchanged.

For a commute in one period, `DemandApi.trip(q, from, to)` in `sim/src/demand/trip.rs`
([interface](ui-trip-explorer.md))
takes the pack's own cell nearest each point (within 600 m, else the point is outside the city), or, opened from bubbles,
the two cells the bubbles name (`trip_cells`; the only way to an attraction's cell) while the zone they are from has the focus, reads the
trip as a commute from a home in the first to work in the second, and answers for **those two
cells** as one subzone per cell would (Anita, T-720; `cell_subzones`): each cell's own walk to its
stations and bus stops (M87–M89), the home's rides those of its subzone, the drive between the cells, and
otherwise `mode_choice`'s expressions ([demand-runtime.md](demand-runtime.md) "Mode choice per subzone pair"): the drive (real minutes, its parking, its perceived cost), the
rail logsum over every pair of access and egress stations and each pair's share of the trip's
rail riders, rail's utility against the road and the chance of walking (the whole way, by the
zone pair's equivalent walk cost), rail and driving, the ferry fans' share among
them ([demand-rules.md](demand-rules.md) M129–M130). The choice is `in_zone_choice`, which the outings'
pass calls too and whose steps `mode_choice` takes eight pairs at a time, so the figures are the solve's, on the
period's own graph (the costs of its last crowding round; the published loads are the rounds'
average). Riders split by station pair and then by departure (M121–M124).
The explorer follows the same strategies as assignment. It considers pairs carrying at least 0.5%
of transit riders and lists up to eight routes carrying at least that share of the whole, largest
first. It keeps one route even below the threshold and can show an unused route at zero share.
Each route gives its share, legs, waits, minutes aboard with and without crowding, distance fare
and fixed change costs.
Strategies are searched towards
the destination's egress stations only (each search is
independent, so they are the solve's), and while a ferry line exists towards its ports too (one the
solve itself doesn't search gives the fans no way). It changes no state and is answered between stages, like
the other queries: each solving worker answers for the periods it holds, only from a round that
all its periods hold (`trip` message, the cells' positions in world metres); a zone open bare is
answered by the aux worker from its copy solved on no network, every period (T-979). A trip whose end has
no usable subzone, or whose cheapest access costs pass `pair_walk_max`, or with no
connecting service in the period gets no rail; its drive is priced between the two cells.
The answer also carries the subzones' own chances of walking, rail and driving and their cheapest
walk at the home end (the head's last four numbers): what the demand views count for the trip,
which the explorer's hovers give where it differs from the cells' answer.

Checks: the explorer's walk to a station is the home cell's own, and with one subzone per cell
its chances equal the subzones' to 1e-4 (`t720.rs`). Over every destination subzone, an origin's rail trips from these pair choices add up to
the solve's own for that origin subzone, and the station pairs' shares to its station-pair
matrix, within 1e-6 (f32 summation order) on the synthetic city, free flow and crowded
(`pair_choice_reproduces_mode_choice`), and the WASM worker's answers equal the native
ones. Timings and example answers: notes/demand-measurements.md.

An everyday purpose's trip (T-586, T-201): `EverydayApi.trip(kind, q, from, to)` answers in the
same layout as the everyday pass chooses, on its own period graph and parameters (its rail and
walking constants): the two cells' own distance and walks price the drive, the walk and whether
the home end may ride (the subzones' answer, beside it, takes the subzone pair's mean distance over
the purpose's samples), and walking is the two cells' own no-rail share less the share rail takes
(the views' rule, T-558). The subzone pair's rail chance equals the free-flow solve's
for one sample of every pair (`everyday_choice_reproduces_the_pass`). The answer adds the whole walk's real minutes
and the subzone pair's trips a day. The explorer's headline is not this answer but the selection's
far end summed over the two places (ui-trip-explorer.md); this answer is its representative trip.

## Trips by length

(T-2365, for the city view's trip-length graph; `sim/src/demand/lengths.rs`).
`trip_lengths_day(day, mask)` on the commutes and on the everyday layer: a zone's trips over the
periods in `mask`, each purpose by the day's load factor, in 58 bins of straight-line length
(`trip_length_edges`: 0.25 km steps to 3 km, 0.5 km to 10, 1 km to 20, 2.5 km to 50, then wider to
300 km and over), as trips, rail, walking and not traveling, then the km of each; driving is trips less
the rest. Each block adds up to the periods' summaries, so the bins of all workers add up to the
zone's split. The commutes are counted between zones: each zone pair's trips are spread over the
distances between points spread evenly over its two squares (out to 24 km, then at the centres'
distance), less those under 500 m, which no count holds (T-5980), so the first two bins are
empty; their trips, walking with no rail and
not traveling are summed once per zone on the first ask, the rail in each pass (`ModeOut::len`).
Everyday outings take each sample's own distance, their rail its subzone pair's mean distance. The
everyday layer's `trip_lengths_kinds_day(day, mask)` (T-2790) answers the trips again per purpose, one
block of bins per purpose in `purpose::KINDS` order, adding up to the trips block bin by bin; it reads the
sums made once per zone, so it costs the same in any zone. The
client's `tripLengths(zone?)` adds every solving worker's answer (a zone open bare: the aux
worker's), cached per zone, solve, round and day (`game/tripLengths.ts`); `purposes` there holds each
purpose as shown, work being the commutes' trips and university counted with school.
