[Back to the spec](../SPEC.md) | [Demand rules](demand-rules.md)

# Demand: mode choice and catchment (4.3)

The generalised cost, the ratio curve between rail and the car, walking, driving, parking and
access to stations.

### 4.3 Mode choice and catchment

#### Cost and the rail-against-car curve

Per OD pair and period, rail, driving and walking the whole way (below) compete by
**generalised cost** in minutes. Everyone can drive:
there is no car ownership in demand (Anita, 2026-10-21, T-854). "Car" in every view stands for
the car and taxis, walking also for cycling.

- rail = walk to a station + the boarding cost (below) + wait (for the first
  train that gets the rider there first, docs/demand-kernel.md 4) + ride + walks between platforms + walk from station + fare / value of time (a
  change costs a fixed 2 perceived minutes, its wait
  and the walk between the two platforms' centres: T-717; onto the line just left only where it
  passes the station again towards other stops, as at a lollipop's junction, T-1268, or after a
  walk to another of its stops, away from where the rider rode, as across the bend of a line
  that loops back near itself, T-3295: demand-kernel.md 4)
- driving = door-to-door road time (below; a few constants, real road travel times are not a
  priority) + its cost

**Rail against the car is a curve on the cost ratio** (Anita, 2026-10-22, T-918;
`Params::ratio_share`): of the trips not walking, rail's share is 1 / (1 + q^3), q being rail's
perceived cost over the car's. Equal costs split half and half; rail twice as dear as the car gets
1 in 9, three times 1 in 28; half as dear, 8 in 9. The curve is symmetric: the car's share at q is
rail's at 1 / q. A ratio rather than a difference in minutes, so it spreads with the trip's length
by itself (10 minutes slower is 30% on a 30 minute trip, 44% on a 2 hour one), with long tails
(a slow suburban line keeps a few riders). **The fade**: from 3 to 4 times the car's cost rail's
share falls linearly to nothing, and the car's the same where it costs 3 to 4 times rail's, so a
useless detour line cannot be farmed. Drivers parking free and those paying for a space take the
curve apart, each on their own car cost (below). One rule for commutes, everyday trips, the trip
explorer and the regional layer's commutes between zones; the regional market (rail, car and air
between regions) takes 1 / cost^8 (docs/regional.md 5.1). The ceiling tests pass with room
(T-918, notes/T-918.md). **No train slower than walking** (Anita, T-1059, T-2265 in real minutes;
`Params::walk_rule`, docs/demand-kernel.md step 5): the curve alone never compares the train with
walking, so within walking's reach a station pair whose real minutes (walks or drive, waits, rides;
no fare, crowding or weights) are more than walking the whole way's is no option, and a trip with
none left has no train. A trip with a quicker pair keeps its whole share; refused pairs carrying
at most 1% of a trip's station-pair weight are let be (T-2307). **No rail propensity**:
`asc_rail` is 0 in every country and does not enter the ratio, so rail and the car are judged on
time and money alone (`everyday_asc_rail` and `api::COUNTRY_ASC_RAIL` remain, at 0 and empty,
moving only the walking share). The game aims at sensible, with a clear effect from building a
line, and the real cities are loose checks (T-636, notes/T-636.md).
**Walking's share** (T-558, below) still comes from a logit among rail, walking and the car at
`beta` 0.10 a perceived minute, with **cost damping** (T-495, `Params::mode_beta`): past 60
perceived minutes of the car's trip T the scale is 0.10 x sqrt(60 / T) (0.058 at 3 hours, 0.028 at
13), T the car's perceived minutes door to door including parking. Rail and the car split the rest
by the ratio. **Catchment is soft** (T-090): there
is no circle the player sees. A farther station makes the walk, and so the whole trip, worse, and
the station loses riders where that trip gets worse than driving. **A fare dollar weighs by
national income** (T-1277, with T-1166, T-1521; T-2670): 4.4 x (GDP per head / $90,000)^-0.5 perceived
minutes, GDP per head at market rates (at least 2% of the US figure), by the trip's country (each zone population's pack country, `Params::fare_w`, set by the
demand worker through `set_fare_weight`; `app/src/game/income.ts`, `countryIncome.json`): the US
4.4, Japan 7.0, China and Mexico 11.2, India 25. Since T-2670 (Anita, 2026-11-06, notes/T-2668.md
option N; 0.7 before) the power is 0.5, the same as the fare scale's, so a default fare weighs the
same everywhere and riders in cities did not move (a Tijuana test line -2%, a Mumbai one -0.3%, from the
default fares' rounding); the plane's fare and the car's money on the longer trips weigh less in
poorer countries than before (below). The car's money stays at `FARE_MIN_PER_USD`, 3 minutes a dollar ($20 an hour),
except on the regional market's longer trips, whose riders come in income groups that weigh every
mode's money alike (T-1431, docs/regional.md 5.1). The
fare is the player's curve of trip length (T-883, T-1112, T-1143, track-and-service.md, fares;
a new game's matches real fares, T-1521), charged once per trip including transfers on actual track
length: the base times the mean of the fare scales of the first and last stops (`set_base_at`,
`base_pair`), and each stretch times the mean of its two stops' fare scales (`set_fare_mul`,
`meanScale`), so both directions cost the same and riders weigh the exact fare income charges
(T-6525; a stop outside every city zone takes its nearest city's). **Fare per stop** (T-3744) applies on staying aboard at a served call.
Each call uses its station's fare scale. A discount is limited to the incoming hop's distance fare.
With a discount, search uses the average slope from the first to last point. The station pair still
pays the curve on its distance. Search gives the discount on arrival and takes it back on alighting.
At a through stop where both route nodes allow alighting, only the arrival offers a way off. For a surcharge it distinguishes
riders staying aboard from riders boarding here. A zone price or a bend can leave less to discount
than the hops allowed. Outwards from the destination, `ZoneWork` then holds each hop's discount to the
distance fare the rest of the trip has left on its most discounted route. Riders weigh, pay and see those
same amounts, so the three agree where riders split, at the start or at a change. The base floor
precedes the trip limit and transfer fares.
Merged bus groups use the midpoint for demand and the selected endpoints in Trip Explorer.
Ferry fans pay the stop charge at full money weight, with the same limit on each hop into a call, and
never more off than the sailing's distance fare.
**A transfer fare** (T-1801, `Params::xfer_fare`, $0 in a new game) is paid on each
boarding after a trip's first, a change within a station complex included and a ride through an end
where the train carries on not one, in the curve's units times the rider's country's (or city's) scale, at `fare_w`.
It is in each boarding's cost with the change's fixed minutes (`Params::change_min`), which the
trip's first boarding takes off again, so route choice sees it on each strategy's expected
changes and mode choice on the skim; fare income counts it at the route node boarded after the
change (`fare_extra`, from `transfers_in`). A change between two zone rides of one fare zone run
pays none (T-3784): `ZoneWork` counts each station's expected such changes on its strategy, the
route cost takes the fare off for them, and the assignment takes it off the route node boarded
there; route choice still sees it on every change. The regional market's trips change free: its fares
weigh by origin's value of time and income group on the base and km, which a cost inside the skim would miss. The regional market sets its base curve at the stop multiple most common in its network (`own`, `marketFareWeight / own`), with each country's `fareFactors` scaling charged dollars to that country's minutes a dollar (T-2670, T-6525), times each income group's factor on the longer trips, and the plane's fare at the group's weight. Route choice sees its first stretch as a base plus a rate per km on each ride; mode choice
sees the whole curve, each station pair's cost corrected to the curve's fare at the expected km of
its strategy (the riders' split over lines by their departures), and the assignment counts that
correction on the lines the trips ride, by their km on each, for fare income (T-1516). Crowding multiplies ride time
without multiplying fare (T-067).

#### Walking and land parts

**Walking** (Anita, T-558) is a third mode: its share is that of a logit among rail, the car and
walking at `beta`, damped on the car's minutes (above), drivers parking free and those paying for a
space choosing apart; rail and the car split the rest by the ratio curve (T-918). The walk's real minutes are its distance at 6 km/h along a path 1.3 times the straight
line (13 minutes a straight km); every minute weighs 1.5 (`walk_trip_w`, one rate), so 500 m costs
10 perceived minutes, 1 km 19.5, 2 km 39 and 3 km 58.5. **No head start** (Anita, 2026-11-20,
T-3888; 10 perceived minutes before): walking, rail and the car meet on their minutes alone
(`walk_bonus_min` 0, the logit's `asc_walk`). One rule for commutes and everyday trips alike, and
for every country. Walks over 10 km straight line are not offered (`WALK_REACH_KM`, a
computational bound).

**People who won't walk far** (Anita, T-3888, option A of notes/T-3888.md): a tenth of every trip's
people (`walk_tier` 0.1) never walk it the whole way once its walk costs more than 800 straight
metres' (`walk_tier_m`, by the walk's cost, so a detour round water counts). They choose between
the network and the car alone (the ratio curve), and the walking rule refuses none of their
station pairs, so a trip it refuses whole still has their riders, on every pair
(`Params::tier_choice`); walking with no rail is 0.9 of the logit's there (`walk_no_rail`). A
commute zone pair between cells takes the tier by its one walk cost (`set_walk_fine`), and so does
an outing across a zone line, its one walk worked back from its pack's walk share, which the tenth
is already off (`Params::walk_for_no_rail`).

**The boarding cost** (Anita, 2026-11-20, T-3888; every level 2026-11-20, T-3910): a trip pays 2
perceived minutes at its first boarding (`train_in_min`) and 2 where its last ride leaves
(`train_out_min`), on a train or a tram, whatever the station's level; never at a change (which keeps
its fixed 2), never on a bus, ferry or cable car, and not at a tram stop on the street (Anita 2026-11-22, T-4041:
"we can also drop 2+2 boarding cost for street stops"; `Network::pays_ends`, the snapshot's
`SnapshotStation.street`: a stop on street tram track at ground). The minutes are each
station pair's expected over the departures its strategy takes, by their shares
(`search::trip_ends`), added after the route search as the fare curve is, so the choice among a
station's lines does not see them; they are not in the walking rule's real minutes. The trip
explorer shows them as "boarding".

Commutes walk between cells (T-587, `Gravity::set_walk_fine`): each zone's homes and its jobs are
six cells (`walk_samples`), those where the zone's cumulative weight in pack order crosses 1/12,
3/12 ... 11/12, and a zone pair within 3 squares each way (`WALK_FINE_R`) is its 36 cell pairs,
each walking its cells' centre distance (a cell to itself 0.52 of its square's side). Its
commuters walk with no rail at the cell pairs' mean share; its walk in the choice
with rail is the one cost whose share against a driver parking free is that mean. Farther pairs,
whose cells are at least 6 km apart, use the zone-centre distance, and the drive between them
stays at the zone centres. Everyday purposes walk the sampled cell-centre distance (a pair of
subzones its samples' mean distance). Every walk's distance is times the walk factor of its ends' parts
of their zones where water lies between them (T-275, below), so a home across a river from its job is as far as
the walk by a bridge or across the water at its cost. Walking with no rail is summed once (`Gravity::no_rail_by_zone` over
zone pairs for commutes, over the samples for everyday trips); a pair offered rail takes from walking rail's share times walking's share with no
rail, as the logit does (`ModeOut::rail_walk`, `Params::car_choice`). A good station near a short
trip can take walkers, and a long walk loses to the train.

**Between two land parts** (Anita, 2026-11-03, T-2214; design notes/T-2207.md 3; `kernel::Parts`;
the parts are the pack's, "Land parts" below) there is no car and no walk, neither the whole way
nor to a station. A station's part is its nearest cell's (a ferry port's, its own shore's); a cell
walks, rides or drives only to stations on its own part, so each subzone is on one part. A zone
pair's commutes split over its zones' homes and jobs by part (a zone's cells on one part are a
slot): those between slots of one part choose as above, walking at the share of the pair's cell
pairs on one part; those between two parts have the player's network as their only way. There
rail's share is the ratio curve's fade alone against a car on a bridge that is not there (straight
x `road_detour` 1.3 with the local speeds and parking): all of them up to 3 times its cost, none
from 4 times, linear between (`Params::bound_share`). Neither Anita's walking rule nor "no train no
quicker than walking" applies, having no walk to compare with. What rail does not take **no way
serves**: those trips keep their place in every total, in no mode (`DemandApi::cell_unreach_day`,
`EverydayApi::cell_unreach_day`, the summaries' 14th number; driving is the rest), and of their
riders the trains' room turns away, all stay home. Car ferries are no road (Anita, 2026-11-03): the
player's ferry or train is an island's only way, and a rail bridge the player builds joins nothing.
The everyday layer applies it per sample (a pair of subzones is on one pair of parts), and both
local layers apply it to a selection's far end (`DemandApi::flows_day` by slot,
`EverydayApi::selection_sparse_day` per sample; T-2256). The regional market applies it by 6 km zone
(each zone on its main part's land, docs/regional.md 5.1, T-2216).

#### Weights, ferry fans, driving and parking

Weights (perceived minutes per real minute), from published transit-model constants (research/) where they
exist: riding 1.0, the walk to and from stations 1.5 (below), walking between platforms on a
transfer 1.39, waiting for a train 1.0 (half the headway, plain minutes: Anita, T-585), congested
driving 1.33 (2.66 on a ride to a station, below), plus parking (below).

**Ferry fans** (Anita, 2026-11-03, T-2196; 2026-11-20, T-3892; design notes/T-2177.md 3.6 and notes/T-3892.md 3;
each purpose's `fan_share` in `sim/src/demand/purpose.rs`; `FAN_RIDE_W`, `FanCosts`, `CommuteFans` in
`sim/src/demand/kernel/fans.rs`). 15% of every everyday trip (errands, visits, school, university, attractions)
and 7.5% of airport and medical trips and of commutes, weekend and holiday days alike, find ferries fun: each
minute aboard a ferry counts 0.1 of a minute for them. Their walks, waits, changes, fares and
crowding count as anyone's, and they choose as everyone does (rail against the car and walking above), so a fan
still drives where the port is far or the boats rare. No trips are added: fans only move the trips there are.
Their station-to-station cost is the lower of the
ordinary one and, over every ride on one ferry line from port p to port q, the ordinary way to p, the
ride at the fans' weight and the ordinary way on from q (a change at each port, none where the trip
starts or ends there); one ferry ride a trip, the cheaper way taken whole. A pair whose station pairs
have no such cheaper way chooses as before to the bit; one that has gets the fans' rail share beside
everyone else's (0.85 and 0.15 of its trips, 0.925 and 0.075 for airport, medical and commutes); the walk
tier (T-3888) rides on everyone's costs. A commute's trip home takes the ferry back from the port it
left (where the line runs only one way round, the ordinary way between the two ports); a commute whose way
back would end a ride at a station no trip ends at (a port past every home's and job's walk) has no fans' way.
Their rides to and
from the ports are assigned as any trip between those stations and the ferry ride on its line, the stations
counting one entry and one exit a trip. The lies: the fans' walking rule (T-1059) is the ordinary station
pair's; on a commute where the rule refuses most of the fans' station pairs and not most of everyone's, the
fans choose as everyone does (f32 would lose the rest); the fare curve's extra is each leg's, not the whole
trip's; their changes at the ports are not counted as transfers (the complex map, the transfer fare). The trip
explorer's chances count the fans; the routes it lists and the effective time it shows are an ordinary
rider's. Trips across a zone line (the regional market's commutes and outings) have no fans.

**Driving** (T-090, T-275; `place_min_per_km`, `drive_min_f`, `drive_factor` in
`sim/src/demand/kernel.rs`). The road is the straight line times the two zones' routed factor
(below) times 1.074, or 1.3x the straight line in a pack without routes. From each end it runs 2 km
on that end's local streets, then 8 km on that end's main roads, and anything left in the middle
is open highway at 110 km/h (T-370, T-938); a road too short for all that splits it evenly between its two
ends (at most half each for the local streets, then half the rest each for the main roads). Each
place has a speed for its streets and main roads, by its density (commuters living and working per
km² of land in its 2 km zone): local streets 44 km/h and main roads 88 km/h in open country, both
falling towards 16.5 km/h where it is dense, half way at 5,000 per km² (T-090's fit with every
speed 10% quicker, T-938). So a dense end slows only its
own last 10 km: 3 km inside Manhattan takes about 12 minutes, Brooklyn to Midtown (10 km) about
27, 25 km between suburbs about 25, and 60 km from a suburb into a 30,000/km² centre about 65.
Commutes and everyday outings across a zone line drive the same way (T-4721): each end's speeds are the mean over
its 6 km market zone's sites, and the road is 1.25 times the straight line times the zone pair's routed road km
ratio (docs/regional.md 5.1).

**Parking** (T-380, T-372; `Params::park_parts`). At the destination every driver pays `park_min`, 7
perceived minutes (T-636, T-637; the base of every car trip, with the ownership cost below), to park and any congestion charge there; a paid space costs `15 x ln(d / 3,000)` more per
one-way trip, capped at 50, with `d` the jobs per km² of land in the destination's 2 km zone (none
below 3,000: 18 at 10,000, 40 at 42,000, 50 from 85,000), times the pack country's income factor
`Params::park_income` (T-2278, `kernel::park_income_of`): (GDP per head at market rates / $35,000)^0.5
below $35,000, 1 above (India 0.28, Vietnam 0.38, Mexico and China 0.63; notes/T-2278.md). The power
is 1 minus the fares' power of income (`PARK_INCOME_E` = 1 - `MONEY_E`, game/income.ts `FARE_E`, T-2677);
the parking at home
takes it too. A share `1 / (1 + d / 8,000)` of the
drivers to that zone park free (80% at 2,000, 50% at 8,000, 16% at 43,000). Rail's share is the mix
of two choices, one against the free driver and one against the paying one, weighted by that
share, not one result at the mean price. Congestion charges (`kernel::CORDONS`, a place's
charging area and its charge, half the day's charge at 3 minutes a dollar) apply to the share of a
zone's jobs inside the area: Manhattan south of 60th Street 13.5 minutes ($9), central London 35.1
(£18); nowhere else. A ride to a station pays the mean over drivers there. **At the home end**
(Anita, 2026-10-21, T-854; `Params::home_park_at`) every car trip from a home pays 0.4
(`home_park_f`) times the paid-space rule on the home zone's residents per km² of land (the pack's
`pop` over the zone's land, as jobs are measured at a destination): none under 3,000, 3 minutes at
5,000, 7 at 10,000, 13 at 25,000, 16 at 40,000, at most 20. It stands for finding and paying for a
space where people live densely, and replaces a car-free share by place: where homes are dense,
fewer drive. Every driver pays it, in the commutes, the everyday layer (both ways of the round
trip, the car being kept at home), the zones' choice with no rail and a ride to a station (the
household keeps a car either way); the regional layer does not. Owning a car adds
`car_own_usd_trip` dollars a car trip (`car_own_min`, in `park_parts`' fixed part) plus
`car_own_usd_km` a km of the car's own road (`Params::car_drive`), at 3 minutes a dollar; a drive to
a station pays both on its own road, parked or dropped off; the longer trips (`market_params`)
pay none. The shipped values are $2.10 a trip and $0.1365 a km (T-621,
T-636, T-938), so a typical trip pays $3.05-5.50 and a driver's day about $14. The same rule serves all
three layers: the commutes and the everyday layer call `park_parts` (both take the mix of the two
drivers' choices per pair, `Params::car_choice`); the regional layer's market pack holds each
site's mean over drivers (`site_park`), written by `pipeline/intercity.py park_by_cell`, which
mirrors `park_parts` and `cordon_by_zone` and is used for every zone's pack.

**Driving to school** (T-3624, Anita 2026-11-18; `purpose.rs` `car_mul`). A school trip's car, all of the above
(drive, ownership, parking at both ends, a paid space's extra), counts `SCHOOL_ROW.car_mul` 2 times in mode choice,
before the logit's damping reads it: pupils are driven by a parent who makes the trip too. The everyday pass, its
walking share with no rail, the trip explorer and the outings across zone lines (`intercity/pass.rs`, whose
station-choice softening keeps the plain car) read it; university, commutes, the longer trips and the drive to a
station keep 1 (docs/demand-worldwide.md "Driving to school").

#### Routed walking and driving

**Routed walking and driving** (T-275, notes/T-275.md). Drives go over bridges and tunnels,
walks over bridges or across water at a cost, from data that exists for any city: OpenStreetMap roads and bridges (Geofabrik
extracts) and the pack's own water mask. `pipeline/routes.py <city>` adds them to a finished
pack, in place, and must be rerun whenever the pack's zones change (`build_city.py`, a gravity
re-solve); `routes.py --check` lists the packs whose routes are missing or stale. A pack without
them, or with them made for other zones, has every walk and drive straight x 1.3, as before.
- **Walks.** A barrier raster at 50 m (`walk_row`, `walk_x`, header `routes.walk`): a pixel is a
  barrier when 3 of its 4 water-mask pixels are water, every OSM way a person may walk on that
  crosses as a bridge (footways, paths, streets; not motorways, trunk roads only with `foot=yes`)
  is land, and islets under 0.1 km² are water. Stations are the player's, so the walk to them is
  searched in the game: from each station over the raster's pixels within its 3 km bound
  (eight neighbours). A step onto a barrier pixel, or a diagonal past a barrier's corner, costs
  `WATER_COST` 3 land steps (T-1164; it stands for the bus through the tunnel, the bridge just
  out of reach, the ferry, the bike), so a river or canal under about half a kilometre is
  crossed and wide water stays shut. A cell's walk is its straight line
  times how much longer the search's path is than the free path between the same two pixels,
  exactly the straight line where nothing is in the way, and none (no access) where the water
  is too wide to cross within the bound. The cells whose walk differs are kept per station position for the
  worker (`routes::station_walks`), shared by a city's commute and everyday populations, so an
  edit searches only the stations it moved or added. The walk to and from stations, the
  access subzones and the trip explorer all use these distances. For walking the whole way, each
  zone's cells split by bank into at most 4 parts (`walk_part`, T-700): a part is the cells its
  representative (the cell nearest the part's weighted centre) reaches by a walk of at most 1.5
  times the straight line plus 500 m, the next part starts from the cells left. The walk's factor
  between parts within 2 squares (`walk_zone`) comes from the same search run from each part's
  representative over the other part's cells, both directions averaged; a cell's walk takes the
  factor of the two parts its ends are in (a subzone the part most of its people are in), so a
  walk along one bank of a zone astride a river goes straight.
- **Drives.** Per zone, the routed factor (road metres over straight metres, commuter-weighted
  over the other zone's cells) to every zone within 6 squares (`drive_near`), and between
  supercells of 4 x 4 squares per region beyond (8 x 8 in a countryside zone, T-1084)
  (`drive_far`, `drive_super`). The roads are
  every public road but service ways; each place joins its nearest road point on its own land part
  (below; any road point where its part has none) whose straight line crosses no water, at 1.3x that line.
  Only roads in a joined piece of 200 junctions or more count; a pack with none within 20 km of its
  grid (an island such as Mapun, T-5718) drives every pair at 1.3x the straight line, as a far pair
  with no road does. The speeds stay the density model's above: only the
  road's length comes from the routes. The factor is multiplied by `road_routed_scale`,
  1.3 / 1.210 (New York's commute- and distance-weighted routed factor): the density speeds were
  fitted on New York with 1.3, so New York keeps its fitted level and other places their
  difference from it (and the longer, faster roads drivers really take are covered). Hoboken to
  Midtown is 7.5 km by road, St George to Wall St 22 km, Stamford to Huntington 83 km.
- **Land parts** (T-2213, `part` per cell, header `parts`; notes/T-2207.md). Land a car can reach
  from any point of it: the 50 m water as the walk raster has it before its bridges, every pixel
  under an OSM way some car may use made land (the drive's roads, service ways and tracks, private
  ones too: a gated island's bridge joins it; a road closed to motor traffic still joins when it lets
  some cars, buses or lorries through, as Rikers Island's `access=no`, `bus=yes` bridge does, unless
  it is an emergency access way: `routes.way_flags`), islets under 0.1 km² off the grid's edge made water
  unless one is 0.02 km² or more, some cell's land and 150 m or more from other land (T-2421:
  Liberty Island, Fjaderholmarna, San Servolo; smaller ones are piers and mask specks), then 8-connected
  land holding cells; all such land reaching the grid's edge on one world landmass is one part
  (joined beyond the edge: a river's two banks whose bridge is outside the grid). Ferries join
  nothing. A cell's part is the land under its centre, or the nearest. Per part the header lists
  people, jobs, cells, `open` (it reaches the grid's edge, so it may go on into a neighbouring pack)
  and the world field's landmass at its busiest cell: two cells of one pack are joined when their
  part is the same, two in different packs when both parts are open and on one landmass. `routes.py --stage parts` makes them for a finished pack,
  `parts_run.py` for every pack. Local demand reads `part` (T-2214, "Between two land parts"
  above); a pack whose cells are all on one part solves as before.
- **Not routed**: walking transfers between stations (300 m and complexes) stay straight x 1.3,
  because every population must build the same graph from the same stations to share its
  strategy searches (T-119) and none of the real New York network's 80 pairs within 300 m has
  water between them; ferries are no walk or drive (T-280); the regional market's drives, which
  are routed per pair of places round the water on a 1/60 degree lattice, each zone with its own
  detour towards the other place (docs/regional.md 5.1, T-279, T-2424).
- **The map's walking minutes** (T-312, `app/src/game/walks.ts`): the closest-stations lists of
  the station inspector and the bubble hover walk the same barrier raster, read on the main thread
  from the pack's `walk_row` and `walk_x` (a Range request, about 250 KB a city) with a TypeScript
  copy of `WalkGrid::field` and `Field::eff` (same constants, same search), so a hover never waits
  for a demand worker mid-solve. Minutes = routed metres x `walk_detour` 1.3 / 6 km/h, the model's walk. It does
  not check `zones_check`: a pack whose routes are stale still has its barrier here. Change the
  search in `routes.rs` and `walks.ts` together.

**The interface** (for other work, T-276 included). Byte tables, factor = `exp(q / 64)`. A zone's
window slot is `(dx + W) * (2W + 1) + (dy + W)` for the other zone's square offset (dx, dy), W 6
for driving and 2 for walking; the pack stores, zone by zone, a byte for each zone of its window
that exists in slot order then region order (a square cut by a region border holds one zone per
region), and the sim expands them to slot x region-count + region. `drive_far` is
supercells x supercells, supercells numbered in order of their first zone. The header's `routes`
block holds the windows, the supercell size, the zone count and `zones_check` (a sum over zones of
position and region, `routes::zones_check`; the tables are used only when it matches).
**Lookup**: `Params::drive_factor(i, j)` (`Routes::drive_factor` x `road_routed_scale`) and
`Gravity::walk_cost_pair(z, i, j)`. Across pack edges nothing is stored; the pipeline's
`routes.drive_factors(lon, lat, extracts)` gives the same factor between any list of places from
the same roads (unscaled).

#### Route choice and getting to the station

Route choice is not all-or-nothing shortest path: riders do not wait 50 minutes for a fast train
that arrives one minute earlier (research/rail-game-study.md). A wait counts its plain
minutes (T-585) and the crowding loop (4.4) spreads riders, from 70% of a train's rated load (160
a car). After it no line carries more in a period than its trains hold at crush (150% of rated,
240 a car, T-2186) in the busiest hour: the
riders over that go by car or on foot (T-1070, docs/demand-kernel.md step 7).

**Access and egress.** Riders spread over the ways they could reach a station (walking or riding
to each one) and the station to leave at, every pair of the two, by a logit on total cost, and
rail as a whole is priced at the logsum, so a second usable station helps a little and a slightly
better one does not take everyone. **The logit's scale follows the trip's length** (Anita, T-710):
what counts is a difference against the trip, up to a 60 minute trip; past that a minute counts
for less, as the square root (Anita, 2026-10-19, the mode choice's damping shape, T-495). The
scale is `rel_gamma` 20 over the trip's rough rail length T = 25 + 3 x its straight-line km
(perceived minutes, `rel_t0`, `rel_tkm`) up to 60 (`rel_tmax`), and past 60 it is 20 / 60 x
sqrt(60 / T) (`rel_soft` 1, `Params::soften`; 0 holds it at 20 / 60). The local layers take it in
four bands of straight-line distance (`REL_EDGES`: zone centres for commutes, the pair's mean
distance for everyday trips), T at each band's centre: under 3 km 0.68 a perceived minute, 3-7 km
0.50, 7-12 km 0.37, 12 km and over 0.29 (T 79). Of two options 1 minute apart the faster gets 66%
under 3 km and 57% from 12 km; 5 minutes apart 97% and 81%; 10 minutes apart 99.9% and 95%. Each
band's exp table is offset by 60 / scale perceived minutes, added back after the logsum, so every
band keeps station-to-station costs from 0 to 129 / scale minutes in f32 (444 from 12 km). The
regional layer takes the same rule with T the car's perceived minutes for the pair (T-718,
docs/regional.md 5.1).

**Walking to a station** (Anita, 2026-10-14, T-371). A true walk at both ends: **6 km/h along a
path 1.3x the straight line, by a bridge or across water at 3 times the cost where water is in
the way (above; 13 minutes a straight km), each minute weighing 1.5** (`w_walk`, fitted on New York in T-372;
notes/T-372.md). So a station 500 m away costs 9.8
perceived minutes, 1 km 19.5, 2 km 39. Between walks the logit above applies (a station 500 m
further gets 0.1% of the nearer one's riders on a trip under 3 km, 4% from 12 km). The choice
prices a group of cells at once, not each cell: the cells of a 2 km zone that share their nearest
station and fall in the same **15-minute band** of walking to it (0-15, 15-30, 30 and over; Anita,
T-720), their walk a logsum over the cells ([demand-kernel.md](demand-kernel.md) 4.4 step 3). The
trip explorer prices its two cells' own walks.

**Riding to a station** (Anita, 2026-10-14, T-295, T-371, T-389). Car, bus, bike or a lift are one
mode, the ride, called driving in the game. It is offered only at the home end of a trip of at
least 5 km (`ride_min_km`: shorter, the ride cannot beat driving the whole way), from the home
zone's home-weighted centre: for a commute, 5 km between its two zones' centres; for an everyday
trip, its own mean distance between home and activity cells, at the home end both ways (the trip
out boards there, the trip home leaves the train there). It costs **`p_ride` 15 + 2.66 x the drive
to the station (`ride_drive_f` 2 x `w_drive`, T-916) + the car's ownership cost on that road + the
cheaper of parking at the station and a drop-off, `d_drop` 10 + the home end's parking (Parking,
above)** perceived minutes: the drive is the whole-trip drive's rule (below), from the home zone to
the station's zone, and parking is a destination's mean over drivers (Parking, above). In a suburb
a ride to a station 1 km off costs about 32, 3 km 43, 10 km 64, so past about 2 km it is cheaper
than walking. The drive counts double a minute of driving the whole way, so short drives to a
station stay common and long ones are rare. The access bound below sees the drive at 1.33, not
2.66 (`Subzones::bound_min`), so the heavier drive prices long drives without cutting them off
where streets are slow (central Tokyo, T-916). Which stations: within 15 km straight line (`ride_max_m`), the
cheapest station of each line, then those of the 6 cheapest lines (`ride_lines`), so a rider
skips the local stop for the line they want. Homes beyond every walk (3 km) are one subzone per
6 km square (3 x 3 zones) with rides only, from its home-weighted centre, keeping each zone's
trip total but taking the most populous zone's distance decay; the work or activity end walks
only. Car parks are automatic and unlimited. `p_ride`, `d_drop` and `w_walk` were fitted on the real
New York network (T-372); `ride_drive_f` is Anita's call against park and ride from far out
(T-916, notes/T-916.md).
The regional layer's rides (commutes between zones, inter-city trips at both ends) come from the
same function, `access_options` ([regional.md](regional.md) 5.3).

Two **computational bounds** keep the work down and are set where little rail is left: stations
are looked for within 3 km straight line of a walk (`walk_cutoff_m`), and a pair of places is
offered rail only if its access and egress together cost at most 80 perceived minutes
(`pair_walk_max`; a 3 km walk costs 59; a drive to a station counted at 1.33 a minute, above).

Driving is the alternative for the whole trip. Roughly calibrated on the real New York network
(section 9, notes/T-078.md, T-090.md, T-371.md).
