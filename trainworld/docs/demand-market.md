[Back to the spec](../SPEC.md) | [Demand rules](demand-rules.md)

# Demand: the world market in the sim (4.4)

Implementation of [Between cities](demand-rules.md#between-cities). For the design reasons see [T-362](../notes/archive/t0001-0499/T-362.md).
Here a zone in the market is a 6 km market square.

## The world market

### Places and rows

Place IDs append and stay stable. Trenton (2) has no sites, with Mercer in New York's pack.
`pipeline/market_zones.py` groups 600 m sites in `data/packs/<id>.market.json` in each pack's
frame except the Northeast, which uses the market frame. Each pack carries its ground sums,
commutes and outings. `bin/market_pack.rs` reads it and its neighbours within M145's cutoff.
`app/src/game/market-rows.json` gives each zone ID a place row with totals, centre, country,
income, landmass, parking, airport drives, direct flights and near totals summed over square
pairs. Even without open packs this suffices for place trips and modes. After merging, revisit
every place's far rates and draw factors, even for unchanged packs (seven significant digits).
For opening and shared frozen loads see [Runtime](demand-runtime.md). Sizes and checks are in notes/regional-history.md, T-117, T-276 and T-377.

### Nearby trips and borders

Use `pipeline/longhaul.json` and M144–M164. The world field assigns country, PPP income and land
to Kontur H3 cells. Apply M148's floor before combining cells. Let `s` be the income factor,
`a` population times s (in packs use M150's rescaled attraction), `d` distance in km and `H`
the handover, `3x² − 2x³` with x the fraction along M151's interval in log distance clamped to [0,1].
With M147's linear onset, `G = onset × max(d,d0_km)^(-A)`. Directed nearby trips are
`population × R × s × b × G × (1−H) × destination draw / zone_nh`. Draw includes nearby extras
times s. Each origin square's `zone_nh` sums draw times G **before** the fade over the field.
With no positive sum its nearby rate stays zero.
Nearby extras enter the nearest cells of their country. Domestic cells weigh one, foreign ones
even across closed borders weigh `0.26 × min(origin GDP per head / US,1)^1.503` with a floor
of 0.5 within `open_area` (includes GB, distinct from commute borders).

At home `b` is the registry's `domestic`, 1.19916 after M152 and M157. Abroad
`b = n × near_abroad × near_open`. At the place's population centre `near_open` divides
that weighted sum by the sum with all neighbours at full weight. Read n from the origin
country's `registry.market.rule.border_table` row, a required square table of finite
nonnegative factors with columns in sorted country order. For M160 split shared inputs before
retuning abroad alone (income, handover, distance and trip cutoffs, ground curve, neighbour
weights, density and holiday draw). For sandbox changes the page supplies M165–M169's final
multipliers including named pairs. Apply the long ratio also to packed near totals.
`MarketPacks::set_borders` recomposes without the corridor file. A changed border table
interrupts work as described in [Runtime](demand-runtime.md).

### Faraway trips

For place centres outside M145's near range use `C = H × d^(-domestic_fall)`. Each site adds
`a × u^TH` to `ta`, with `u = max(r5 cell population,1)/100000`. Add faraway extras times s
without density weighting. Their share is `hh` (absent means zero).

- **Domestic.** Over the country's own fine H3 r5 cells (about 250 km²), F is the population
  share weighted by H. `P = far_w × s × F × makes` per resident. Q sums resident draw times C
  there plus each domestic holiday draw `hh × ta` times C at place centres. Set `fh = P/Q`
  (zero without draw), then apply M157. Send `population × fh × C × ta × th`, using the
  destination square's part of ta. `th` defaults to one.
- **China.** For `rich_draw` use D, regional relative income raised to `eps`, and its national
  mean M weighted by `own = ta × (1−hh)`. Set `th = (1−hh) × D/M + hh` throughout a destination,
  or one without resident draw. For each origin multiply fh by `S0/S1` when S1 is positive.
  S0 sums `C × ta` over domestic places and S1 includes th. This preserves departures and
  leaves the hotel component out of the income boost.
- **Abroad.** Compute `fx` as for fh over the world with cells spanning countries split,
  `makes_abroad` and no domestic multiplier. Scale each country's total own by k, its
  income-weighted population divided by resident density draw on the field. Within the country
  let `u = own + s × foreign room extras`. Start listed shares q at `u / sum(u)` and move
  toward `full_share` by M175. Divide the residual among unlisted places by u. Each place's
  draw is its resulting share times `k × sum(own)`. Correct Q at place centres by draw minus
  `k × own`. Set `tx = draw / ta` (zero without ta), substituting `n × fx × tx` for `fh × th`.
  Holiday fraction `hx = max(0, 1−own/denominator)` uses u as denominator, or `sum(own) × q`
  for listed places, and is zero with no positive denominator.

### Routed drives

[Road inputs](country-data.md#road-inputs) yield time and km ratios against M192 at place
centres. Multiply each by both squares' corrections toward the opposite place and apply at
the pair's distance. Corridors use centres alone. Within one place, beyond coverage, across
the Channel or Tsugaru Strait and without a table use the base drive. Airport access always
uses that drive, population-weighted across the place. For cross-zone commutes and outings
use only the km ratio because local streets already account for time at the ends. `zone_streets`
averages M74–M76 speeds by residents at home, jobs at work and residents plus twice jobs at
activities, with each 600 m site contributing 0.36 km² to its 2 km square's land.

`market-zones.bin` holds a ranged gzip block per place fetched with the pack (u32 group
count then groups as in the drive table). After the ferries `market-drives.bin` ends with
u32 zero, each place's u32 offset and length in order (zero length for none), then the zones
file's u32 length and SHA-256. Write the two together. An unreadable block fails its pack
for retry.

### Fares and choices

`routed_car` keeps perceived minutes and dollars separate (M194). Destination parking uses
`site_park`, the local mean over drivers in each site's 2 km square, then job-weighted.
For `site_park`, `park_by_cell` in `pipeline/intercity.py`
copies the parking and congestion calculations from `park_parts` and `cordon_by_zone`.
When M78–M80 or M83 changes, update that copy and rebuild the market packs.
The trip explorer's `app/src/game/marketRule.ts` mirrors the place rule (trips, drives,
crossings, flights and mode split, checked by `checks/t1148-market-rule.mjs`). The shared
strategy uses M191 even for single-group commutes and outings. Those choose modes at home
fare weight with car money at three minutes a dollar. For longer trips `incomeGroups` converts
World Bank quintiles (`countryIncome.json`, subregional medians in the source for missing surveys, India for an absent key and a single
group for unusable quintiles) to thirds.
Apply the player's fare curve and starting currency scale at actual stops (`FareIn.mul`,
`FareIn.base_at`), then reprice expected fare distance by departure and group (`set_fare_factors`)
without rerouting. The plane (`air_cost`, M198–M201) is priced per pair of
places (`PairRule`: car or not, the flight's minutes and fare, the crossings, the routed drive, and
the plane's share of the trips not by rail over the departing place's income groups).
The corridor's car and plane split averages the two directions before the adjustment for
islands (`corridor_mode_with`). Each place's row carries its income groups (`fg`, from
the app's `marketWorld`, T-1431), and each zone pair's
choice is worked out per group with every mode's dollars at that group's minutes a dollar
(`PairRule::alt`), added up by the groups' trips. Rail for every group comes from one logsum of the
station pairs at the groups' trip-weighted mean fare factor and scale (`RailMix`, T-1520): a
group's rail cost is that logsum moved to first order by its own factor (times the station pairs'
expected fare) and scale, and its rail trips go over the station pairs in the mean's shares. The
fares need the stations' expected fare km (`fare_col`) whenever a place has groups, in the pass only
at the longer trips' work-end stations unless a fare factor is set.

### Corridors

**What is kept per pair** (T-1204, T-1558): a composition keeps the rules of the pairs between two open places (a
table of the open places by the open places); any other pair's is worked out when asked, as
`corridor_modes`, the trip explorer and the rows' near lists do. The corridors' figures that depend on the places alone (each
place pair's longer trips and commutes a day, kept for the pairs with any, and the totals:
`Corridors`) are the same whichever packs are open, given the world's rows. A worker works them out at its first composition (about 1.2 s natively, 3 s in a
worker), unless the page sends it the market's corridor file, `app/src/game/market-corridors.bin` (T-4199:
`tools/corridor_file.mjs` works them and the book below out once in the demand WASM). The file is keyed by the
world as `marketWorld` gives it (rows, rule, frame, the fare weights and income groups it adds), the drives and the
sim's sources, and a load also works out 1,024 corridors' trips and modes against it; on any difference it is not
used. Each demand WASM build makes the file (app/package.json `wasm:demand`, `tools/snap_wasm.py`), as do `freeze.py
build` for the freeze's rows and drives and a world run's join (`@corridors`); it is gitignored. `marketWorld`'s fare
weights and income groups use JS `**`, whose last bits differ between engines, so they are `game/fareBits.json`'s,
worked out in Chrome (`tools/fare_bits.mjs`), wherever that is within rounding of the engine's own: every engine
gives the same world, and one file serves them all. `MarketPacks` keeps them for every
later composition; the market's parts and compositions share them (`corridors_id`). Each corridor's trips are
worked out alone when a view asks for a few rows (`Market::trips_alone`, the table's own sum to the bit), and the
whole table (48 MB) only for a caller wanting every corridor. The book the worker sums the corridor table up into
is the composition's (T-1354), since its shares flying and on two lands are the open packs' (a pair of open places
from the table, `apart` from the open zones). It is the book with no zone on two lands (the file's, made with no zone
open, or a walk of the table, about 3.6 s on the real save, 8,523 places), then each row whose modes the open zones on
two lands change (`apart`'s corridors, 22 on the New York save) moved to its own plane share, corridor
ascending: the same bits either way. It depends on the packs open, never on the order they arrived in. The table is the corridors with longer trips or commutes (`each_table_row`, 8.5M
of the world's place pairs on 2026-11-18), never made whole (T-2136): `table_summary` walks it once for the
page's book, `place_rows` gives a few places' rows when the page asks, `rows_at` the rows with rail; its
split by plane and car included, worked out for those rows alone: what a pair's two ways share (the car,
the flight, the crossings, the routed drive) once, each way's share that flies over its own income groups
(T-1849; the pass looks the airports' direct flights up in a bit table made for it, 2.5 MB, where
searching each airport's list was most of its time);
the worker keeps their corridor numbers alone and sends the columns to the main thread, making them
again if it asks (T-2122: the whole-world arrays it was made from, the kept copy and the dense trips
were 0.5-0.6 GB in each solving worker). Only the worker holding period 0's market makes the columns
(T-2485; the others work out the table's key from the arrays the WASM hands back; T-2495: every
worker reads those arrays where they lie in the WASM's memory, since the binding's copies, 190 MB a
worker, stayed until its next garbage collection, which a solve puts off for its whole length), with 16-bit place
numbers under 65,536 places and the commute legs only for the rows that have any: 118 MB for New
York's 5.9M rows, against 188 MB in full columns. The bubbles' split for the zone in view's place comes from its rows; a pair
with no row has no trips to split. Each period keeps its rail by corridor for the open places' corridors alone.
Before, every composition built all 6.6 million pair rules and dense corridor tables again: 450 MB
and 3-13 s in each solving worker, and 50 MB more for each period held. The figures are the same
to the bit; a composition now takes 15-90 ms and
holds 12-25 MB beside the 34 MB kept.

### Cross-zone loads

The home pack stores `commute_home` (its 6 km zone), `commute_place` and `commute_work` (the work place and its zone)
and `commute_trips` from `bin/joint_gravity.rs --packs` by way of its group's
`data/built/pairs/<group>.joint_commutes.json` (pipeline/market_zones.py). Merge by zone pair at opening.
`set_network` keeps served pairs (`cpairs`). Each period choose home-to-work station pairs
once per commuter (M191 and M203–M210). Send outward legs at `TO_WORK[q]` and the trip home at
`TO_HOME[q]` on the same pairs reversed. Their assignment (`c_avg`) is the work purpose's share of the market's
loads (`commute_loads`; the worker moves it from longer trips to work), with their own corridors
(`corridor_rail`), their row of the market's totals (`part_summary`, [zones.md](zones.md) "Totals by purpose")
and a tail on `selection_all_day` / `selection_rail_day` (legs of commuters living in the selection by work zone, of those
working there by home zone). A station's far-zone rows hold both parts and take the longer trips'
weekend rates (a known approximation: the commuters in them follow those too, T-296). Measurements on the real New York network: notes/T-276.md.

## A superholiday's lean and the zone pairs

For M51–M52 and M181–M185, `Market::set_tourism` assigns each attraction in attractions.json
to its nearest site within two 600 m squares either way across open packs. Add annual visits
from `hol` ([Holiday places](country-data.md#holiday-places)). Unopened places contribute zero.
`Market::day_weight` combines the signed rush adjustment and the symmetric
`1 + tour_tilt × (t_a + t_b)` for touristiness t. The average day's tilt is about 0.18.
Adding ends lets far totals use one plain sum per place and one weighted by touristiness.
Each pass fills the longer trips' station to station trips times their pair's lean, and times its
touristiness `t_a + t_b`, and times its holiday share ("The holiday share"), beside their own (three columns per station in the pass's window, T-1545;
left out on networks of more than 8,192 stations, `LEAN_OD_BYTES`, T-1503) and walks each on the
same strategies as their own assignment (`r_avg`, averaged over rounds and cut by capacity like
the commutes'); `lean_loads(q)` gives nine blocks, the lean's segment loads, boardings and
alightings, then the touristiness', then the holidays'. Selections, a station's far zones (the station's end: the zone
that reaches it most) and the trip explorer weigh each pair by `day_weight`; the trip counter
(`place_trip_bands`) by the tilt alone; the explorer's answer between two places with no station
(game/marketRule.ts `placeLean`) has the places' lean alone and no tilt.

**A composition opens without its zone pairs** (T-174, T-377). A market is the world (the
registry's frame, rule and every place's row) plus the packs of the places a worker holds
(`MarketPacks`, each parsed once). The figures that need all pairs (the day's trips, each
corridor's total) come from the rows, the same in every
composition, so opening one parses its packs and visits no pair.
`set_network_ll` takes stations as longitude and latitude; each place's sites see them in the
place's own frame for access and rides (each place on its own, so its figures never depend on which
other packs are open), the graph in the first place's.

### Access and sampling

From each site's 2 km square, `access_options` and `LineSlots` use local walks and ride prices
with M206–M209's reservations. At home take the cheaper of parking and drop-off.
A ride to a reserved line uses its cheapest station.
The explorer and assignment share these lists. A station covers all lines stopping there, independent of distant track joins.
Sum walks and rides separately at the longest band's 20/60 scale, weighted by the site's share
of homes or destination attraction (jobs for work, M179 for visitors). Adding a second station or
a more expensive ride this way never makes rail dearer. Rides alone can serve a square.
Raise each station weight to the pair's M210 scale divided by that base before M85.
`access_list` keeps the best station per reserved line, so at most 8 × 8 stations compete per
zone pair. Each pass goes through the destination zones a window at a time, holding route costs,
fare km and trips only for the stations the window's zones reach, never a station x station table
(T-1545, [demand-runtime.md](demand-runtime.md) "The market's pass by a window of zones").
All services and walking transfers form the shared graph. M202–M203 apply on entry in either
direction (`DestStrategy::entry`). With multiple lines use uniform waits up to twice each
planned wait and M121–M124. `EntryDeps` and `DestAssign::take_entry` load actual boardings,
including feeders. Only served squares sharing a track component compete. A station takes
its nearest site's land part. `zone_parts` uses the pack's most populous part for its place
land, by population majority. Other parts reaching the grid edge or on different land use
their world landmass, remaining islands get distinct IDs. `zone_rule` removes the car across
lands while retaining flights (M188). Cross-zone commutes and outings lose walking too.

Keep all eligible commute and outing pairs. Longer pairs below 0.01 daily trips each way
get no rail and drop out of near totals ([far display](demand-views.md#selections)).
`solved_pairs` systematically samples later destinations in zone order by trips, including
unserved destinations before filtering. Chunk size is one daily trip each way times distance
to the first qualifying square divided by 50 km, clamped to 1–16. Normally take the ceiling of total trips divided by chunk size
as the draw count. Keep all pairs if that many draws cover the run, otherwise divide the
total evenly among draws with a stable start from the origin and first destination IDs. For far places with that distance at least 250 km, deal
jointly in whole chunks from a start fixed by place IDs. A pair at least a chunk always
gets sampled, a smaller one gets a chunk or none. A served origin continues after earlier served
origins, so its total is exact only on average. One station can show twice its far riders
and the next none, even when line and city totals hold. Newly serving a destination leaves the
other draws intact. Mode and station choices within a pair stay the same.

All-mode trips
for a selection are computed row by row for its zones when asked, against every open zone and, by
place, every place not open (`selection_all_day`, over any periods: the worker asks it of the
composition of every pack it holds and adds each part's rail, `selection_rail_day`). Answers lay
out every place, then only the 6 km zones of the world they reach (global zone id, ascending,
each with its x, y and place; `station_flows_day` the same, T-2747), so the workers merge them by
zone; a zone not open has no figures of its own and sits at its place's centre. Positions the
app reads are in the market frame (the New York equirectangular one) whatever the place.

## The holiday share

For M180, `holiday_share` gives `b + (1−b)x` with base b and visitor fraction x at the
visited end. `Market::holiday_parts` combines both directions. An open zone uses `hol`. A place uses
its zones or, when only its row is known, `hh`. From abroad every zone of a place has the same `x`, the
row's `hx`, as `tx` is one number a place.

- **A selection** (`selection_all_day`, `selection_rail_day`) has the holiday part of its longer trips, all and rail,
  per place and per far zone. `zone_legs_day` gives a square's holidays alone or the rest alone (`LONG_HOLIDAYS`,
  `LONG_REST`), and the trip explorer's answer ends its head with the share, a pair of places' from the rows where
  no trips are worked out.
- **A line or station** has its riders times their pair's share (`lean_loads`), the weekday's on every day: the
  weekend's lean towards touristy zones is not in it.
- The app shows the part as **Holidays** and the rest as **Long trips**; the sim keeps one long-trip purpose. A
  line's and a station's split comes from `lean`'s holiday blocks over the weekday's long trips (`demandSums.ts`
  `holidayShares`), a selection's and the trip explorer's from the answers above, and the trip length graph's and
  the explorer's rows answer from `marketRule.ts` `holidayShare`, the same rule (`checks/t1148-market-rule.mjs`).
- A line with long trips and no Holidays was not split (a network over the station limit, or figures kept by an
  older build): under Holidays it counts all its long trips and says Long trips (`splitFilter`).

## Distances and the regional API

**The market's distances are on the ground** (T-128). Each zone centre goes through its pack's
frame to the unit sphere and zone pairs are measured by great circle (`zone_km`; the same as
`track::frame::great_circle`); far places by their centres'. The decay and the drive time follow.
The nearest zone to a click uses the same great-circle distance after converting the click
from the market's output frame. For station merges, walks and line lengths, the first open
place supplies the coordinate origin. East-west distances take the short way across 180 degrees
and use the cosine of the pair's mean latitude in place of the origin's. North-south metres
need no correction. Local trips keep the pack's own metres.

For access, each zone uses the copy of a station nearest its central meridian. A bus
stretch starts in that same frame. Each following point uses the longitude nearest
the previous point, so a route on the opposite side of the world stays there.
An old single pack (`sites` with a market column, the tests' fixtures) opens as a
closed world over its own zones with the ground curve alone.

Longer-trip queries (T-118, [Selections](demand-views.md#selections)) come from the regional API. Each period
keeps rail trips per directed served zone pair (T-174) and, per station, rail trips starting and ending there by
far zone (T-120; one f32 per station, direction and served zone, the only zones a rail trip reaches, T-398;
the market's whole period is about 7 MB on the real save), both from the same
assignment pass that loads the lines. `selection_all_day` and `selection_rail_day` sum the market's zone pairs (each
selected zone's row computed when asked, T-174) for the 600 m
squares a selection of local cells lies in (a partly selected square counts its selected share;
homes by population share of the zone's departures, destinations by attraction share of its arrivals,
the longer trips' with hotel rooms mixed in, M179, `Market::square_shares`).
A pair's trips are held each way, so a selection splits them by whose they are (`Market::residents`,
the directed share): the starting end gets its own people's, the ending end the other places' [T-5624];
`station_flows_day` reads the per-station row. Both answer by market (the inspector's places) and by
far zone (all modes and rail, starts and ends; the bubbles), then every zone's own x and y, which
are the same on every worker and so are not added up by the client. Both answer over the periods a
worker holds, versioned and round-aware like `flows`. Tests: place and zone totals equal the
selection's trips, rail never above all, zone positions are the zones', station rows equal entries
and exits.

