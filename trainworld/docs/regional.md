[Back to the spec](../SPEC.md)

# 5. Demand: the regional layer

The regional layer carries what crosses zones or goes far [T-117, T-276, T-377]: **inter-city
trips** (visits, business, leisure, 25 km and more) within and between every zone of the world,
and **commutes between zones**. The design and its reasons are in [zones.md](zones.md) and
notes/T-362.md; the kernel's side (`sim/src/demand/intercity.rs`: compositions, served pairs,
queries) in [demand-market.md](demand-market.md) "The world market" and after. Every registered zone is a
**place** of the market (`place` in the registry); place ids are stable and new zones append;
Trenton's (2) is kept with no sites (Mercer is in New York's pack).

## 5.1 The total travel market, then rail's share

Generate **total** all-mode trips, then let the player's network earn rail's share.

### Sites, pairs and what is solved

- **Sites**: population- and job-weighted endpoint sites at 600 m grain from every zone pack,
  grouped into zones of 6 km, each zone's in its own pack, `data/packs/<id>.market.json`
  (`pipeline/market_zones.py`; the Northeast's in the market frame, every other zone's in its own
  pack frame).
- **Inter-city trips** (T-376, T-7600, constants in `pipeline/longhaul.json`). Each weekday's trips
  depend on the world field (Kontur H3 cells with country, GDP per head and landmass). Write `s = min(y / y_US, 1)^0.7`
  for the income factor (GDP per head at PPP, with each country at a minimum of 2% of the US figure
  before cells are combined), `u` for the people in a site's H3 r5 cell divided by
  100,000 and `a_j` for people times `s_j` (inside a pack, population plus twice jobs rescaled to
  the pack's people, times `s_j`), before holiday extras.
  - *Ground* trips start at `0.107 x s` per person, shared over the world field with weight
    `a_j x b_g x onset(25-50 km) x (1 - handover(300-700 km)) x max(d, 25)^-2.37` (T-1603 / T-6732:
    `handover` is a smoothstep `3x^2 - 2x^3` in log distance over `tail_onset_km`, so the ground is
    gone past 700 km; its normaliser is the plain curve, so the dropped trips are not given back to
    nearer places).
    At home `b_g = L = 0.9993` (`domestic`) after dividing by the 6 km zone's ground sum
    `zone_nh`. This sum counts domestic people at full weight and foreign neighbours at the border
    weights below, even behind a closed border. Trips abroad take nothing from domestic trips.
  - *The domestic multiplier* (`domestic_multiplier`, Anita 12-23 and 12-27) goes on every long trip at
    home, nearby and faraway, after every fit. The registry's `domestic` and each row's `fh` hold the
    product. It never touches `W`, which trips abroad share (theirs is `border_fit.py`'s `MULTIPLIER`).
    Comparisons with real take it off domestic trips first (`longtrip_fit.py`, `fit_board.py`,
    `survey_targets.py`).
  - *Faraway trips at home* run only between places whose centres are at least 250 km apart.
    A person makes `P = W x s x F x makes` trips, where `W = 0.00551` (`far_w`) and F is the share of the
    country's people living far away, weighted by the same 300-700 km handover.
    In `pipeline/place_income.csv`, `makes` starts with residents' mean income divided by the national
    average, limited to 0.5 through 2.2 and raised to 0.7. Divide by the national mean of that result,
    weighted by each place's domestic faraway trips before this adjustment, to keep the national total.
    The stored factors stay fixed when places are added. An unlisted place takes the nearest listed
    place's factor within its country, or 1 if there is none. A destination
    weighs `ta_j x th_j x handover(d) x d^-1.4` at centre distance d in km (power `domestic_fall`).
    Its `ta_j` sums each site's resident draw `a_j x u_j^0.75` and the faraway holiday draw below.
    Both F and the resident part of the weight sum Q use the country's own 250 km² r5 cells.
    Q also counts each domestic place's holiday draw `hh x ta` at its centre, with the same
    distance curve. The initial rate is `fh = P / Q` (zero with no far draw), so the leaving weight is
    population times fh. The destination factor `th` defaults to 1.
    In countries listed in `longhaul.json` under `rich_draw` (China alone, code CN), richer places
    draw more domestic faraway trips. Let D be relative income to the power 0.7 as above and M its
    national mean weighted by `ta x (1 - hh)`. Then `th = (1 - hh) x D / M + hh`, or 1 with no
    resident draw. This keeps the national draw and the holiday extras unchanged.
    For each origin, sum destination weights over domestic places with th set to 1 (S0) and
    with th applied (S1). Multiply fh by S0 / S1 when S1 is positive so each origin keeps its
    faraway trip total. The same th applies across the destination's zones.
  - *Faraway trips abroad* use the same 250 km cutoff and distance curve. Calculate `fx` like
    `fh` over the whole world, splitting cells that span countries and using `makes_abroad`.
    Each country's resident draw is the sum of `own = ta x (1 - hh)` scaled by the country's
    income-weighted population divided by its resident density weight on the field.
    Share this draw in proportion to `u = own + s x 100 x extra rooms x foreign guest share`.
    Move each listed place's share 70% toward its `full_share` and divide the rest among
    unlisted places in proportion to u. The result divided by ta is `tx`. Adjust the world
    sum for fx at place centres by the difference from the scaled resident draw.
    The holiday fraction `hx` is one minus own over u. For a listed place use its resident
    share over its adjusted share in that subtraction, with a minimum hx of zero.
  - **Trips across a border** use the number n from the origin country's row of
    `registry.market.rule.border_table`, a required square table of finite nonnegative numbers with columns in sorted country order. The ground
    factor is `n x 0.3 x near_open`. The foreign neighbours in the domestic ground sum
    weigh `0.26 x min(y_i / y_US, 1)^1.503`, at least 0.5 within `open_area`.
    The ratio `near_open` divides this ground sum at the place's population centre by the
    sum with every neighbour at full weight. Faraway trips use `n x fx_i x tx_j`
    in place of `fh_i x th_j`. Each zone uses its place's factors.
  - A retune of trips abroad must leave domestic trips unchanged. Give any shared constant its own
    value first. Shared inputs are income, the handover, 250 km and 0.01 cutoffs, the ground curve
    and border weights, the arriving density weight and the holiday draw.
- **Holiday places** (T-6846). For domestic trips, count the OpenStreetMap hotel rooms above
  the usual number for a place's population in its country, times the country's share of guests
  from home. Each such room counts as 100 extra people for faraway trips and 50 nearby. Where
  `pipeline/holiday_places.csv` gives a faraway number, move 70% of the way from the room estimate
  to that number. Use nearby counts in full for Jeju (6.3 million), Dalmatia (0.9 million) and
  79 Japanese resort towns (13 people per visitor a day from published annual counts).
  Share each extra by hotel rooms. For the Japanese towns use the rooms within 5 km of the
  listed points and leave them out of the surrounding place's nearby count. Without rooms
  use the listed point. `pipeline/holiday_places.py` applies the list to `pipeline/hotel_rooms.py`'s data.
  - In a zone file, `hol` holds [zone index, faraway people, nearby people, annual visits].
    Multiply each extra by s and add it to that zone's corresponding draw. Density applies only
    to the resident part. The row's `hh` is the holiday share of `ta`, omitted when zero.
    The annual visits go directly into touristiness ([demand-market.md](demand-market.md) "Touristy zones").
  - `hol_sq` holds rooms by 600 m square. Inside a zone they place the holiday visitors (5.2). The ground sum `zone_nh` and `near_open` count nearby
    extras in the nearest cells of their own country. After changing the rooms or list, refresh
    these fields with `market_zones.py --holidays` before rebuilding the rows.
- **Closed borders** have a commute factor of zero in `pipeline/borders.json`. Commutes
  and everyday outings stay at zero. Long trips get only the extra trips from the lift.
- **A border table** (`MarketPacks::set_borders`, game/borderTable.ts) applies a sandbox
  value v to both directions. Divide v by the pair's own number, the mean of its two
  numbers weighted by long trips at number one. Multiply long trips, including packed
  near totals, by this ratio without a cap. Commutes and everyday outings made at a
  positive factor f take the smaller of that ratio and 1/f below v = 1, and 1/f from
  v = 1 up. The page sends the final multipliers, including each hand-listed pack pair's
  own multiplier. A change recomposes every market without the corridor file and restarts
  trip calculations in every network.
- **Pairs**: places whose centres are under **250 km** apart pair 6 km zone to 6 km zone at their
  own distance; farther places pair at the distance between the places' centres, so their 6 km
  pairs add up to the places' trips exactly. Each zone contributes its leaving weight (population
  for far trips) and its attraction (T-377). Opposite totals are averaged.
  Pairs under 0.01 trips a day each way are never solved (no rail) and are left out of near places'
  totals; far places' trips keep them, and so do the trip explorer, which adds a zone's such pairs
  with a far place as one lump priced centre to centre [T-4720], and a selection's far-end place
  bubbles [T-4759] (`Market::lumped`); its far 6 km zone bubbles [T-4759] too, those with 0.5 trips
  or more. Distances are great circles [T-128]. Local
  outings taper over 40-80 km, so the two layers meet without a gap or double count.
- **Market rows**: each place's row (`app/src/game/market-rows.json` by zone id, T-776: its zones' sums, centre, country, income,
  landmass, parking, its airports' drive times and direct flights, and its trips with every place
  under 250 km, every zone pair added up) gives any pair of places its trips and modes with no pack
  open. `bin/market_pack.rs` reads the place's pack and its neighbours under 250 km (T-929).
  After merging those rows, `market_zones.py` computes fh and, where applicable, th to seven significant digits for every
  place, including places whose packs stayed the same.
- **Commutes between zones**: the cross-pack part of the joint commute gravity
  ([demand-runtime.md](demand-runtime.md) "Gravity between zones", [zones.md](zones.md) 4), solved over each group of packs whose
  outlines come within 50 km of each other (T-539), spread from 2 km gravity zones to the
  market's zones and kept where at least one a day travels between two 6 km zones (each home zone's
  dropped commuters given to its kept pairs). They travel at the local commute's timing (70/12/6/4/8%
  to work, the return 2/18/58/16/6% on the same station pair reversed) and at work's
  Saturday and Sunday rates ([demand-rules.md](demand-rules.md) "Day rates by purpose").
- **Everyday outings across a zone line** (T-1175, T-1176; [zones.md](zones.md) 4a): errands,
  social, school, university and medical outings drawn offline over the neighbouring packs' zones,
  by 6 km pair and purpose with each pair's walking share with no rail, kept at one a day or more.
  Built between served zones as the commutes are; each purpose's outward and return timing; the home
  end walks or rides from 5 km, the activity end walks. They choose as the commutes do (5.1). Their
  counts and loads are their purposes'; a weekend scales both by each purpose's factor.
- **What is solved**: pairs are built only between 6 km zones some station serves, whose stations
  share a track component. Rail competes with the car on one landmass (T-375's, fixed links joined)
  and with the plane between far places that both have airports. A pair with neither (two
  landmasses, near or with an end that has no airport) has rail as its only way [T-2216]: each
  income group's rail share is `Params::bound_share` against the car the pair would have over a
  bridge that is not there (all up to 3 times its cost, none from 4, linear between), the rest no
  way. Commutes and outings between two landmasses the same against their own car, with no walkers.
  Zones on two lands count as two landmasses (T-2216 stage 2, `Market::zone_rule`): a zone's land is
  its main part's (`zone_parts`; the pack's most populous part is its place's landmass, the
  landmass most of that part's people live on, another part its world landmass where it
  reaches the grid's edge or lies on another landmass than the main part, else an island of its own), so the pair loses the car, keeps its places' plane, and with
  none takes the bound. A zone's sites walk and ride only to stations on its land, a station's land
  being its nearest site's own part's (the local layer's rule, demand-rules.md "Mode choice").
  Where that cut-off leaves rail at 0 the trip explorer still gives the best route, at share 0 (T-5906). The city
  inspector's inter-city bar shows these trips as "Not traveling", not car [T-2216 stage 3]: per corridor
  `corridor_mode`'s car share is 0 between landmasses and the share of its trips between zones on two
  lands (`Market::apart`, island zones counted by their share of the place's departures and attraction,
  an unopened place's too) is taken out of the car, becoming the plane's where the places have one;
  what rail takes leaves the rest (`corridorAt`), the commute legs of a corridor with no car at all
  included; a place's own row likewise by `Market::apart().own` (the book's `apart`); outings between
  two lands come from `everyday_place_legs`. The far-zoomed bubbles take the place's own row's share
  (through the zone's Trips within) but not the shares of its trips with other places. The market's day and its
  corridors (place pairs) come from the rows, the same in every part of it.
- **Zone pairs in chunks** [T-780]: a zone's trips with the zones of each place that come after it
  in the market's zone order are dealt in chunks of about 1 trip a day each way (`MARKET_CHUNK`),
  by systematic sampling over that place's zones by their trips from a start fixed by the two
  zones' ids (`solved_pairs`). A pair of at least a chunk is always solved; a smaller one carries a
  chunk or is not solved. The chunk grows with distance [T-2641]: `MARKET_CHUNK` times the distance to
  the place's first zone over 50 km, from 1 to 16 times. Place pairs at least 250 km apart are dealt
  once over both places' zones: each served origin zone's run of the far place's zones follows the
  last one's, from a start fixed by the two places, so an origin zone with less than a chunk to a far
  place gets a whole chunk or none. A zone's trips with a place under 250 km away are exact; with a
  far place they are exact on average over the place's origin zones, so a far city's long-distance
  riders reach its stations in lumps (one zone's station can show twice its far riders and the next
  none), while totals by line and by city hold. The dealing runs over every
  destination zone, served or not, so a newly served destination zone adds pairs without dealing the
  others again; a far place pair's run depends on the served origin zones before it. Mode and station choice within a pair are unchanged. A
  selection's rail with a place is its sampled pairs' rail spread over the place's zones it could
  ride to, by their trips; a station's far-zone rows stay the sampled pairs'.

### Mode choice

**Mode choice.** Inter-city trips choose rail, car and plane together [T-378]: each weighs
1 / (its perceived cost)^8 and takes its weight over the sum, the ratio curve for any number of
modes, steeper (`LONG_POWER`, T-5573; docs/demand-worldwide.md "The long-trip power"). The plane is
weighed against the place pair's car (the place pair's split between car and plane) and rail against
the zone pair's car. **Income groups**
[T-1431]: a place's longer trips come from its country's people in three equal groups by income
(the World Bank's income shares by quintile, `countryIncome.json` `quint`, a country with no survey
taking its subregion's median); a group's income over the mean is 0.35-0.49 in the poorest third
and 1.6-1.9 in the richest. Each group's riders weigh every mode's money, the car's running cost and
crossings, the plane's fare and rail's fare, at the same minutes a dollar: the departing country's
(T-1277) times (the group's income over the mean)^-0.5, times 0.4 (T-1521: a longer trip's time is
worth more than a local one's, about US DOT's guidance, $14.10 an hour locally against $20.40 by
road and $47.20 by air or high-speed rail). A group makes longer trips in proportion to
(its income over the mean)^0.7, the rule's `eps`. A zone pair's choice is worked out for each group
and added up by their trips; the place pair's split between car and plane likewise. Rail's fare is
the player's curve as set (a trip pays it times its starting country's scale) [T-1277]. A curve
dollar costs a local trip's riders at their default scales `marketCurveWeight` perceived minutes:
India's 51 a dollar of India's units, over the start country's income scale in a game from T-1906 on,
whose curve is in that country's dollars (4.38 in a US start, 6.96 in a Japan start; T-3239). **The
route search charges fares at a longer trip's weight, 0.4 of that** (`marketFareWeight`, Anita's
option A, T-3239: every country's three groups average 0.40 by their trips), so a longer trip picks
between a high-speed line and a slower one at about the weight its groups choose rail at. Each
trip's fare is priced at the stops it rides (`set_fare_mul`, `set_base_at`, T-6525), then weighed
by its group's factor and its origin country's value of time (`set_fare_factors`) (on the expected fare km of each station pair's strategy as searched, so routes stay as the search
gives them) [T-1286]. Commutes and outings between zones keep one group, the car's money at 3
minutes a dollar and the fare at their home's weight in mode choice, but share the longer trips'
route search, so they too pick routes at 0.4 (the lie; notes/T-3239.md). Rail's cost covers the
whole rail trip, access included, and is chosen as in the local layers (T-718, demand-rules.md
M85–M86, T-710): the pair's riders spread over its station pairs (up to 8 access stations at each end, 5.2)
by their whole cost, access and egress included, at the station choice's scale for the zones'
distance (0.33 a perceived minute from 12 km, so nearly every pair), softened past 60 minutes by
sqrt(60 / T) with T the car's perceived minutes (`rel_soft`: 0.19 at 3 hours by car, 0.12 at 8),
so a long trip spreads over more of its stations, and rail is priced at that logsum before the
mode choice. Each zone's access weights (summed at 0.33, 5.3) are taken to the pair's
scale by raising them to the power of that scale over 0.33. Rail's resulting share against
air by hours on the train: notes/T-5573-stage1.md.

- *Car*: the rule is 15 minutes plus 1.25 times the great-circle distance at 85 km/h, plus the
  car's running cost a road km (T-1521: the two places' countries' mean of `countryIncome.json`
  `car`, gasoline at the pump at 8.5 litres a 100 km plus motorway tolls where they go by distance;
  the market row's `cu`, 15 cents where a row has none) and the destination's parking (the local rule, docs/demand-rules.md "Mode choice", baked into the
  market pack's `site_park`), both split over two occupants, the running cost at each income group's
  minutes a dollar (T-1431); no tolls at borders, distance tolls inside the running cost
  (T-270, T-1521), and North Korea's roads are open like any other's. Only within a landmass.
  *Routed drives* (T-279, `market-drives.bin` from `pipeline/market_drives.py`): per pair of places
  on one landmass within 1,500 km, a least-cost path on the world's 1/60 degree lattice, each cell's
  speed from GRIP4 road density (110 km/h with at least 25 m of highway a km², else 85 with 25 m of
  highway and primary road, 55 with 100 m of any road, 20 with less) slowed by GEDTM30 slope (divided
  by 1 + (slope - 3°) / 6, highways excepted), open water at 6 km/h within 12 km of a shore, Wikidata's
  fixed links as land (and Natural Earth's open ocean as water where the OSM coast has land, as in the Plata's upper estuary, T-3532); the drive is 24 + 1.252 x the path's minutes and its road 1.107 x the path's km.
  The table keeps each as a ratio to the rule's at the places' centres. T-2424: each place's search
  is read also at the other place's market zones, so each zone has its own ratios towards that place
  over the centres' (kept where 10% or more off; zones within 5 km of the other centre, or on a
  different number of ferries, keep the centres'). A place's zones' ratios are needed only while its market pack is
  open, so they sit apart (T-7520), in `market-zones.bin`: a gzip block per place (a u32 group count, then the
  groups as in the table), which the game fetches by range with the pack. `market-drives.bin` then ends, after its
  ferries, with a u32 0, each place's u32 offset and length in its order (length 0: none), and the zones file's u32
  length and SHA-256. A block that can't be read fails its pack, which is tried again. The two files are written together and only fit each
  other. Every longer trip's drive between two zones of the
  two places (each zone pair, the trip explorer) is the rule's at its own distance times the places'
  ratios times zone i's own towards j's place and zone j's towards i's, so zones at a lake's end
  drive round less and zones across its widest part more; the corridor split keeps the centres'.
  Commutes and outings between zones take the road km ratios alone, on the local car (below). Within one place, beyond 1,500 km, across the Channel or the Tsugaru
  Strait, or with no table, the rule. A car takes a *ferry* only where OSM maps a car ferry
  (`route=ferry` whose most specific of `motorcar`, `motor_vehicle` and `vehicle` says yes; with none of
  them set, one of 50 km or more not closed by `access`, T-2426): 90 minutes (check-in, the wait for a
  sailing, loading and unloading) plus the crossing at 30 km/h, and a fare of $80 plus 50 cents a
  km per car, shared by the two, so a ferry is clearly worse than a bridge (the path uses it where
  that costs less than going around; a gap of up to 24 km is swum at 6 km/h, which beats a ferry under
  about 21 km, and the Kii Channel's and Ise Bay's ferries lose to the road round them). Where the car is carried over water by the market's own
  crossings (T-712, `crossing_cost`) it pays the crossing's fare per car (shared by the two) and its
  minutes beyond the straight drive: the Channel, $150 and 60 minutes, between a place in Great
  Britain (the UK less Northern Ireland, which is on Ireland's landmass, T-2423) and one elsewhere;
  the Tsugaru Strait's ferry, $170 and 240 minutes, between Hokkaido (Japan north of 41.4°) and
  elsewhere. Commutes between zones pay them too. Airports' access drives keep the rule.
- *Plane*: between places whose centres are at least 250 km apart (the far pairs) and that both
  have airports. Door to door: the drive to an airport at each end (the car's drive time,
  people-weighted over the place's zones), 135 minutes at the airports (both ends together, T-1564), 25 minutes until the flight
  (its frequency is not modelled: rail's planned first wait at a flight every 2 hours, T-1430), the flight at 750 km/h on
  the great circle between the places' centres plus 30 minutes, 60 more with no direct flight, and
  a fare of $100 plus 5 cents a km (T-1521, published average economy fares at market rates, one world fare) at each income group's minutes a dollar (the corridor's split is the mean of its two ways); the best pair of the two places' airports. Not built by
  the player, no capacity, not drawn.
- *Rail*: the player's network. Fares, service, transfers and shared crowding affect it. An
  inter-city trip is planned, so its first boarding waits the least of half the headway, 5 minutes
  plus a sixth of the headway, and 30 minutes, with no tolerance penalty (T-1430; the same as the
  local wait up to a train every 15 minutes, 15 at an hourly train, 25 at one every 2 hours). A
  change of trains on the way waits half the headway as in the local layers, and commutes and
  everyday outings between zones wait as they do. With several lines, each line's planned wait is
  uniform over twice its planned wait and lines are taken as in a local trip (T-4041: three quarters
  the first to arrive, a quarter the first train that can still get there in time). The search costs
  each station as a trip's start both ways (`DestStrategy::entry`), and the longer trips' riders board
  their first train by those planned shares (`EntryDeps`, `DestAssign::take_entry`); the commutes
  and outings between zones board by the ordinary ones.

The car's and the plane's costs are by place (the car's at the places' centres and their mean
parking), so a pair's split of its trips not by rail between car and plane is the same whoever
builds what, computed once, and kept (`corridor_modes`); the solve weighs every mode but rail
against the zone pair's own car time with that split. The main thread holds a copy of the
place-pair rule (`app/src/game/marketRule.ts`, T-1148: car, crossings, plane, split, the places'
trips) for the trip explorer, held to the sim's by `checks/t1148-market-rule.mjs`. A place's airports (`pipeline/market_zones.py`):
OurAirports' large and medium airports with scheduled service within 150 km of its centre carrying
at least 1M passengers a year, the biggest eight; a route of 50,000 passengers a year is a direct
flight (both from the flights project's FR24 file, read offline only). Commutes between zones
choose walking, rail or the car as local commutes do: walking takes its part of the three-way logit (the walk's
weight against the car, the walk tier and the 10 km walk reach as locally, at the zones' centre distance,
T-4721), rail and the car split the rest on the ratio curve of their costs (demand-rules.md "Mode choice", T-918), the drive weighted
1.33 plus the work end's parking; their loads are the work purpose's [T-158]. Everyday outings between zones choose the same way
(`LineTrip::rail_share` for both), on the walk zones.md 4a gives them and the car at their purpose's weight. The walking rule (a station pair slower than
walking is no option) is not applied to them, nor to the outings.
Their drive, and the everyday outings', is the local car's (demand-rules.md M74–M77, `local_drive`) [T-4721]:
no 15 minutes to start, each end's first 2 km on local streets and up to 8 km more on main roads at that end's
speeds, the road 1.25 times the straight line times the zone pair's routed road km ratio (its minutes ratio stays the
longer trips': its fitted 24 minutes at the ends are what the street speeds stand for). Each end's speeds are the mean
over its 6 km zone's sites, each at its 2 km zone's homes and jobs per km² of land (a 600 m site counting 0.36 km²),
weighed as the access lists weigh the sites: people at the home end, jobs at the work end, people plus twice the jobs
at an outing's activity end (`Streets`). Inter-city trips' period
shares are 30/35/20/10/5%; their weekend rates are in [demand-rules.md](demand-rules.md) "Calendar".

Not modelled yet: coach, a car carried by ferry between landmasses (car ferries count as no road,
T-2216), flights within a place (Naha - Ishigaki is Okinawa's own: boat only), induced travel, traffic
on routed drives.

## 5.2 Where a long-distance trip starts and ends

Origin access is population-weighted; destination access uses population and jobs. In a zone with a
holiday extra and hotels, a part x of the arriving longer trips, Holidays and Long trips alike, goes by its
squares' hotel rooms instead (`Market::arriving`, T-7840): x is the holiday part of what the zone draws from
nearby, `hol_a / draw_a`, and stands for visitors from anywhere. The zone's trips stay the same, and so do
its commutes and outings. Each site offers
nearby stations through the local layer's walk and, where it applies, rides (5.3). Each zone end
keeps up to 8 stations (`ACCESS_MAX`): its 6 best-weighted stations, then up to 2 line slots
(`LINE_SLOTS`) for the best station of each of the longest train lines none of the kept stations is
on (one station covering every line stopping there), then the next best stations for any place left
[T-6875]; a station only bus routes or lines with no trains stop at takes no line slot. Because
slots are per line rather than per track component, joining track far away never drops a ferry or
inter-city station from a zone's list. The longer trips, commutes and outings between zones and the trip explorer use the same
lists. They feed the common strategy graph. Local feeder lines, transfers and the
intercity service receive actual loads and boardings. No express-only route or station-city
affiliation bypasses the player's local network.

**Seeing them** [T-118, T-3503]: the bubbles count them at the end in the zone in view (a
Philadelphia bubble's trips to New York at its homes; one between two parts of one zone at both
its ends, and in its Trips within, T-3509), and a selected bubble set and a selected
station list them by place and draw them by far zone, a selection's own zone's from 50 km out ([ui-demand-views.md](ui-demand-views.md) "Inter-city trips", T-4140). A selection of
local cells is mapped to the market through its 600 m squares: the sites were built from the same
cells, so each selected cell falls in one site's square; a square counts the selected share of its
people (homes) or attraction (destinations), and a site's share of its zone's departures is its
population over the zone's (of arrivals, its attraction over the zone's, with the hotels' part of the
longer trips by rooms). The numbers are the
market's own, summed from its zone pairs; a place whose pack is not open is counted by place only
(a far one exactly, a near one as the places' trips times the selected zones' shares of their
place's departures and attraction). A station's riders come from the same assignment that
loads the lines, so they add up to its entries and exits.

## 5.3 Park-and-ride

The regional layer rides to stations as the local layer does ([demand-rules.md](demand-rules.md) "Mode choice", T-371),
through the same `kernel::access_options` [T-373]: from each 2 km zone of the market's sites
(their homes and jobs, as a local zone's, give the drive's speeds and the parking), the cheapest
station of each of 6 lines (`ride_lines`) within 15 km: the 4 cheapest lines, then up to 2 line
slots (`LINE_SLOTS`) for the cheapest station of each of the longest train lines none of the kept
stations is on (never a bus line or a line with no trains), then the next cheapest lines for any
place left [T-6875]: so a zone in a city of many metro lines still rides to a ferry or inter-city
station, linked to the metro or not, and that station can take its slot in the access list (5.2).
The local layers keep the 6 cheapest alone. Each ride
costs `p_ride` 15 + 2.66 x the drive (T-916) + at the station a cost that depends on the end:

- **Commutes between zones**: at the home end, the cheaper of parking at the station and a
  drop-off (`d_drop` 10), when the two zones' centres are 5 km or more apart (`ride_min_km`); the
  work end walks. Everyday outings across a zone line the same, the activity end walking.
- **Inter-city trips**: at the home end as a commute's; at the far end a drop-off only
  (`d_drop`), since the traveller has no car there.

A site's access at each end is every way it has to a station, each walk and each of its zone's
rides counted on its own at the station choice's scale from 12 km (0.33 per minute, T-718,
T-3426), as the local layers price them: a second station within a walk helps a little and never
makes rail dearer, so a feeder's stop beside a zone that already walks to the inter-city station
costs it nothing; a ride dearer than the walk adds little, and a site beyond every walk is reached
by its rides alone. A zone's weight for a station is its sites' weights summed by their share of
the zone's homes (or jobs at the far end).
Zones that only a ride reaches are served (5.1), so a lone intercity station draws on everyone
within the ride's reach. Player-built feeder lines take part in regional routing.

## 5.4 Size

A place's market pack holds its sites, its 6 km zones' ground sums and its commutes to other
places (sizes: notes/regional-history.md). The solving workers open it with the zone (viewed,
beside the view, reached, or a station within 30 km of its box) and close it as they close the
zone; a worker composes the market from the packs it holds. It runs in the same worker pool as the
zone packs, periods divided among workers. Each period advances all populations from one frozen
aggregate flow vector per crowding round. Details and checks: [T-117](../notes/T-117.md),
[T-276](../notes/T-276.md), [T-377](../notes/T-377.md).
