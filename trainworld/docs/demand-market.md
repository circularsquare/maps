[Back to the spec](../SPEC.md) | [Demand rules](demand-rules.md)

# Demand: the world market in the sim (4.4)

How the regional layer's market is held and measured; its rules are in regional.md.

## The world market

**The world market** (T-377, [regional.md](regional.md) 5.1, docs/zones.md 4-5). Longer trips
use the world field. The ground curve hands over to faraway trips via a log-distance smoothstep
over 300-700 km. Each 6 km zone stores the ground sum before that fade. At home the ground factor is 0.9993 and the far rate `fh` in the place's row already
includes the regional income adjustment for the people leaving that place.
Both implementations use d^-1.4 in the tail at the places' centre distance, with no far part
under 250 km. Each zone sends far trips by population (T-7600). At home the faraway part is population times the origin's
`fh`, the distance curve and the destination's `ta x th`. Only in China does `th` adjust the
resident part of the draw by regional income. The row pass rescales `fh` to keep each origin's
total fixed. Far trips abroad use `fx`, `ta x tx` and the directed border number.
The car's perceived minutes add its country's fuel and tolls a road km (`carUsdPerKm`) and the destination zone's parking
(`site_park`: the local parking rule's mean over drivers at each site's 2 km zone, job-weighted), both halved for two occupants
(`routed_car`, a `Cost` of minutes and dollars). For `site_park`, `park_by_cell` in `pipeline/intercity.py`
copies the parking and congestion calculations from `park_parts` and `cordon_by_zone`.
When M78–M80 or M83 changes, update that copy and rebuild the market packs.
T-378: the plane (`air_cost`, [regional.md](regional.md) 5.1) is priced per pair of
places (`PairRule`: car or not, the flight's minutes and fare, the crossings, the routed drive, and
the plane's share of the trips not by rail over the departing place's income groups). T-1431: a
place's row carries its income groups (`fg`, from the app's `marketWorld`), and each zone pair's
choice is worked out per group with every mode's dollars at that group's minutes a dollar
(`PairRule::alt`), added up by the groups' trips. Rail for every group comes from one logsum of the
station pairs at the groups' trip-weighted mean fare factor and scale (`RailMix`, T-1520): a
group's rail cost is that logsum moved to first order by its own factor (times the station pairs'
expected fare) and scale, and its rail trips go over the station pairs in the mean's shares. The
fares need the stations' expected fare km (`fare_col`) whenever a place has groups, in the pass only
at the longer trips' work-end stations unless a fare factor is set. **What is kept per
pair** (T-1204, T-1558): a composition keeps the rules of the pairs between two open places (a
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
holds 12-25 MB beside the 34 MB kept. A served pair's rail share is `sum / (rest + sum)` against its zones' car time (or the
plane's, with no car), per income group, and the split of the rest by plane and car is the pair's
(`corridor_modes`), which the client applies to every figure it shows. Commutes between zones: in the home place's pack,
`commute_home` (its 6 km zone), `commute_place` and `commute_work` (the work place and its zone)
and `commute_trips`, from `bin/joint_gravity.rs --packs` by way of its group's
`data/built/pairs/<group>.joint_commutes.json` (pipeline/market_zones.py); at opening merged by zone pair, at `set_network` kept between served
zones (`cpairs`), and in each period's pass chosen
once per commuter on its home-to-work station pairs (rail against the car on the cost ratio as in
demand-rules.md M59–M60, T-918; drive x 1.33 + parking at work; access weights at the damped logit's scale; the home
end with rides, [regional.md](regional.md) 5.3), outward legs at `TO_WORK[q]`, the trip home at `TO_HOME[q]` on the
same pairs reversed; their own assignment (`c_avg`) is the work purpose's share of the market's
loads (`commute_loads`; the worker moves it from longer trips to work), with their own corridors
(`corridor_rail`), their row of the market's totals (`part_summary`, [zones.md](zones.md) "Totals by purpose")
and a tail on `selection_all_day` / `selection_rail_day` (legs of commuters living in the selection by work zone, of those
working there by home zone). A station's far-zone rows hold both parts and take the longer trips'
weekend rates (a known approximation: the commuters in them follow those too, T-296). Measurements on the real New York network: notes/T-276.md.

## A superholiday's lean and the zone pairs

**A superholiday's lean** (T-1373, [demand-runtime.md](demand-runtime.md) "Kinds of day"). On a
going-out day a pair of places' longer trips lean towards the smaller: those from place i to j are
times `1 + lean(i, j)`, `lean(i, j) = 0.4 (s_i - s_j) / (s_i + s_j)` (`LEAN`, `Market::lean`), and
j to i's times `1 - lean(i, j)`; a coming-back day takes the opposite sign. A place's size `s` is
its people times the square root of its people per 6 km zone (`Place::lean_size`), so a sparse
countryside zone or a small town counts smaller than its people alone (Anita: home trips by
population, with a boost towards rural areas, small towns and smaller cities; no birthplace
tables). A big city against a small town runs about 70/30 outward, two like places 50/50.
**Touristy zones** (T-1374) lean further: a zone pair's lean is its places' plus
`0.5 (t_b - t_a)` (`TOUR_LEAN`, `Market::rush_lean`), at most 0.8 either way (`LEAN_MAX`, 90/10),
where a zone's touristiness `t` is 0 below 3 attraction visits a year per resident and 1 from 30,
by the logarithm between (`touristy`, `TOUR_FROM`, `TOUR_TO`). Its visits are those of the
attractions (attractions.json, which the app hands `MarketPacks` with the world) whose nearest site
within two 600 m squares is in it, of any open place (`Market::set_tourism`), plus, in Japan, its
resort towns' annual visits from the zone file's `hol` (docs/regional.md "Holiday places"); a place with no pack open counts as not touristy. So going out, trips into Kyoto's or Nara's zones from an ordinary one
are up to 1.5 times what they would be (on top of the places' lean), and their residents' trips
out as much fewer; coming back the opposite. A pair's trips in all are kept.
**On a weekend, a public holiday and a day away** (T-5958) a zone pair's longer trips are also
times `1 + tilt (t_a + t_b)`, the same both ways, `tilt` the day's (`days::tour_tilt`: the longer
row's `day_tour`, 0.5; the average day the weekend's share, about 0.19 of a weekday's trips; 0 on a
weekday and the rush days). Ends add up rather than taking the larger, so a zone's far trips by
place stay one sum per place plus one weighted by the far places' touristiness. The whole weight
of a pair on a day, lean and tilt, is `Market::day_weight` (exactly 1 on a weekday).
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
other packs are open), the graph in the first place's. Each zone end's access list holds up to 8
stations: its 6 best, up to 2 line slots for the longest uncovered train lines, and the next best
for any place left (`access_list`, `LineSlots`, T-6875, [regional.md](regional.md) 5.2), so the market's station-pair loop is at most 8 x 8 a
zone pair. Each pass goes through the destination zones a window at a time, holding route costs,
fare km and trips only for the stations the window's zones reach, never a station x station table
(T-1545, [demand-runtime.md](demand-runtime.md) "The market's pass by a window of zones"). Its rides use the same rule one level down: of 6 lines, the 4 cheapest, up to 2 line slots for the longest uncovered train lines, and the next cheapest for any place left (`access_options` with `LineSlots`, T-6875, regional.md 5.3). It builds pairs only between zones some
station serves whose stations share a track component (T-409: the rail graph's, every line and
walking transfer at any frequency; the commutes between zones follow the same rule) on one
landmass, in the composition's zone order, so every rail figure is the same sum; the longer trips'
pairs dealt in chunks (T-780, [regional.md](regional.md) 5.1), the commutes' all kept. All-mode trips
for a selection are computed row by row for its zones when asked, against every open zone and, by
place, every place not open (`selection_all_day`, over any periods: the worker asks it of the
composition of every pack it holds and adds each part's rail, `selection_rail_day`). Answers lay
out every place, then only the 6 km zones of the world they reach (global zone id, ascending,
each with its x, y and place; `station_flows_day` the same, T-2747), so the workers merge them by
zone; a zone not open has no figures of its own and sits at its place's centre. Positions the
app reads are in the market frame (the New York equirectangular one) whatever the place.

## The holiday share

Some of the longer trips to a zone are holidays (T-7842). This only labels trips: no trip count reads it. A
destination's draw is partly holiday extra (hotel rooms beyond the usual, or a listed holiday place), and all the
trips that extra draws are holidays. Of the rest, a flat part is too: `HOLIDAY_B`, 0.25 inside a country and 0.40
across a border. So with `x` the extra's part of the trips one way, their holiday share is `b + (1 - b) x`
(`holiday_share`), read at the end they visit; a pair's is both ways' together
(`Market::holiday_parts`). An open zone's extras are its `hol` ([regional.md](regional.md) "Holiday places"), a place's
its zones' or, known by its row alone, the row's `hh`. From abroad every zone of a place has the same `x`, the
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
An old single pack (`sites` with a market column, the tests' fixtures) opens as a
closed world over its own zones with the ground curve alone.

Longer-trip queries (T-118, [regional.md](regional.md) 5.2) come from the regional API, not the local ones. Each period
keeps rail trips per directed served zone pair (T-174) and, per station, rail trips starting and ending there by
far zone (T-120; one f32 per station, direction and served zone, the only zones a rail trip reaches, T-398;
the market's whole period is about 7 MB on the real save), both from the same
assignment pass that loads the lines. `selection_all_day` and `selection_rail_day` sum the market's zone pairs (each
selected zone's row computed when asked, T-174) for the 600 m
squares a selection of local cells lies in (a partly selected square counts its selected share;
homes by population share of the zone's departures, destinations by attraction share of its arrivals,
the longer trips' with hotel rooms mixed in, [regional.md](regional.md) 5.2; `Market::square_shares`).
A pair's trips are held each way, so a selection splits them by whose they are (`Market::residents`,
the directed share): the starting end gets its own people's, the ending end the other places' [T-5624];
`station_flows_day` reads the per-station row. Both answer by market (the inspector's places) and by
far zone (all modes and rail, starts and ends; the bubbles), then every zone's own x and y, which
are the same on every worker and so are not added up by the client. Both answer over the periods a
worker holds, versioned and round-aware like `flows`. Tests: place and zone totals equal the
selection's trips, rail never above all, zone positions are the zones', station rows equal entries
and exits.

