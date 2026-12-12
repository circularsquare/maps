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
- **Inter-city trips** (T-376's rule, constants in `pipeline/longhaul.json`, copied into the
  registry's `market.rule`): a resident makes two kinds of departures a weekday, each shared by its
  own normaliser over the **world field** (T-375: Kontur H3 cells with country, GDP per head and
  landmass), never over the zone list, so adding a zone moves only the trips that went where it now
  is:
  - *ground*: `0.107 x s` departures, weight
    `a_j x b x onset(25-50 km) x (1 - onset(300-700 km)) x max(d, 25)^-2.37` (T-1603: the tail's
    window, so the ground is gone past 700 km; its normaliser is the plain curve, so the
    dropped trips are not given back to nearer places);
  - *tail*: `0.00473 x s x u^0.503 / 1.2413` departures, weight
    `a_j x u_j^0.75 x min(y_j / y_i, 1) x b x onset(300-700 km) x max(d, 171)^-0.703`;

  with `s = min(y / y_US, 1)^0.7` (GDP per head at PPP), `u` the people of the site's H3 r5 cell
  over 100,000, `a_j` people times `s_j` (inside a pack its `population + 2 x jobs`, rescaled to
  the pack's people), and `b` 1 within a country, else `max(floor, 0.26 x min(y_i / y_US, 1)^1.5)`
  where `floor` is `border_floors["A|B"]` if listed in `pipeline/longhaul.json`, else `open_area_border`
  (0.5) between two countries of `open_area` (the EU 27, Norway, Iceland, Switzerland, Liechtenstein
  and the UK, by the rows' `country`; all 32 codes in `pipeline/longhaul.json`, copied into
  `registry.market.rule`), else 0. Each 6 km zone's two normalisers are computed offline at its centre.
- **Closed borders** (T-4634): `b` is 0 between two countries `pipeline/borders.json` gives a commute factor of
  0 (the two Koreas, India and Pakistan, Ukraine with Russia and Belarus, Armenia with Azerbaijan and Turkey,
  Azerbaijan with Georgia and Russia, Algeria and Morocco, Finland and Russia), which reach the market as the world's `closed`
  (registry `market.national`, game/cities.ts `CLOSED_BORDERS`). The rows, near totals and normalisers are made
  without it: the composition takes the near totals across a closed border to 0, and those trips are gone, not
  sent elsewhere.
- **A border table** (T-4632, `MarketPacks::set_borders`, game/borderTable.ts): per country pair two ratios. A
  pair's `b` is times the first, held at 1 (on a closed pair the rule's `b`), and the near totals the rows carry
  times what that does to the pair's trips both ways at the places' centres; its commutes and everyday outings
  across a zone line are times the second. Every market part is composed again under a new table, without the
  corridor file. With a table or a closed border, a place's trips with places that have no zone (`leaving_by`,
  a selection's away) stay the rule's. The table is a sandbox's border multipliers (T-4617, game/borderMults.ts):
  the player's long-trip factor v for a pair over the pair's own s (the share of its long trips with no border that
  the rule keeps, both ways, weighed by trips, as if open on a closed pair) is the first ratio, 10^6 for v = 1 (no
  border at all), and the same held at 1 / today's commute factor the second. A hand-listed pair of packs across the
  border (`pipeline/border_pairs.json`, registry `market.national.named`, T-4683: the Jerusalem halves, made at 0.2
  against Israel-Palestine's 0.01) has its commutes and outings held at 1 over its own factor instead, so no border
  takes them 5x, not 100x; the table carries those factors as a third part of the pair's entry. A change composes
  every part again, so every network's trips are calculated again, as after a fare change; one during that starts them
  again at once.
- **The long-trip pull** (T-3240, `pipeline/market_pull.json`, `"on": true` from the 2026-11-12 world
  rebuild, which rebuilt every pack's market file with it, so packs, rows and registry rule never mix
  with and without it): a destination place's
  attraction, ground and tail alike, is times `1 + (exp(gamma x px) - 1) x fade(300-700 km)`, the tail's own
  window: the pull fills the 300-700 km valley between the two curves and leaves trips under 300 km as they
  are (Berlin - Hamburg, Rome - Naples, Madrid - Valencia, Istanbul - Ankara were at or over their
  published figures without it; Warsaw - Kraków and Warsaw - Tricity stay under theirs). A local factor,
  `near_gamma` (T-3254, Anita 2026-11-12, "a very slight poland-only pull"): within Poland a place's
  attraction is also times `1 + (exp(0.2 x px) - 1)` at every distance, unfaded, for its own residents
  (Warsaw 1.7x), added to the pull above: Warsaw - Kraków 3.6k -> 5.1k a weekday both ways, under its
  7.2k by rail alone in H1 2019. `px`, its
  *excess*, is how much more important the place is than its people say: the best Natural Earth 10m
  populated-places `scalerank` inside its zone's outline against the rank a place of its people has
  (`19.76 - 1.00 ln(people)` since T-4065's rewrite of the table on 2026-11-29, over 4,915 zones; it was `20.80 - 1.08`), clipped to 0-3. Trimmed for map balance: the cap of 3 shrinks on a log
  scale from 5M people within 300 km of the centre (own included) to none at 0.5M (Darwin, Anchorage,
  Reykjavík go to 0, Auckland to 2.3); Leh and Magong (Penghu) are set to 0 by hand. Beach and resort towns
  (`pipeline/market_resorts.json`: Wikidata's seaside resorts and resort towns and Wikipedia's
  seaside-resorts categories) give their place at least `1.5 x min(1, their people's share / 0.1)`.
  `gamma` is 0.6 within a country (China's 0.6 of that, 0.36), 0.25 across a border (FR24 airport
  pairs); residents of the US, Japan, the UK and Korea see no pull (their pairs fit without), nor do
  Russia's and Turkey's (their 300 km+ trips are over the published figures without it). Today's values are
  T-3240's fit, every checked pair and national 300 km+ rate at or under its published figure (Anita,
  2026-11-12; notes/T-3240.md section 7), until the refit's world pass. The refit (T-5960,
  `pipeline/longtrip_fit.py`; Anita 2026-12-09 and 12-12) reads every published count as a floor for long trips,
  never a ceiling (the pair rows of `pipeline/survey_targets.json`): `gamma` is the least value at which every
  anchor is met, on the 300-700 km window, whose start moves (never under 250 km) only when that would need a gamma
  over 3. An anchor is an all-mode pair row within a country with the pull that the pull reaches: at least a quarter
  of its fade (400 km on today's window). An all-mode row nearer than that, and a row of fewer modes, is a floor the
  fit reports, never an anchor (Madrid - Valencia at 302 km gets 0.5% of the pull and would take gamma to 2.6,
  Madrid - Barcelona to 13 times its count; Anita 2026-12-12). `open_area_border` is then the least value at which at least 3 in 4 of the open area's cross-border
  pair rows (partial-mode counts included) are met, a soft minimum so one outlier does not set it for all of
  Europe, and never under today's; `gamma` is fitted once more under it, with no third pass. The normalisers carry it over the world field (each r5 cell its place's excess, by
  outline), so each origin's departures are kept and only where they go changes. `pipeline/market_pull.py`
  rebuilds the excess table, `pipeline/market_resorts.py` the resort list.
- **Resort towns** (T-3280, Anita 2026-11-12, a local factor for Japan): 79 Japanese resort municipalities
  (hot spring, mountain, lake and heritage towns: Hakone, Atami, Ito, Kusatsu, Karuizawa, Nikko, Beppu,
  Noboribetsu and the like) carry their published visitors a year (`pipeline/market_tourism.csv`, each row its
  prefecture's tourism report and year, mostly 2023). A town's visits a day times **beta 13** count as that
  many more people in the ground attraction (`a_j`) of the pack's sites inside its N03 outline, shared by their
  jobs (`market_zones.py` `site_tourism`, a zone file's `zone_tw`, added by intercity `build.rs` times the
  income factor); the tail's attraction takes none. Where a merged municipality's resort lies away from its
  jobs (19 rows: Kinosaki and Izushi in Toyooka, Miyajima in Hatsukaichi, Toshogu, Kinugawa and Chuzenji in
  Nikko, Ikaho in Shibukawa, Hongu in Tanabe, Shuzenji in Izu, Kirishima Onsen and the like), the row's
  `spots` name the resort's own places and only the sites within **3 km** (`spot_km`) of one share it
  (T-5959). The world field counts the same people in the r5 cell of each town's point (its first spot, else
  a point inside its outline), so every origin's normalisers carry it: departures are kept and only where they
  go moves (Shinjuku's zone -3%). Beta is fitted on all modes (Anita 2026-12-09: never total trips against one
  railway's riders): each town's arrivals into the zones carrying it, a weekday each way, against its visits a
  day times 0.8 (the share assumed to come from 25 km or more, Hakone's survey, notes/T-3280.md) over 1.167
  (an average day's long trips over a weekday's); 13 is the median of the 78 towns' own fits (quartiles 6 -
  19), so Hakone 3,038 -> 32,556 against 36,638, Atami 2,586 -> 9,511 against 11,199. Towns that are cities
  too (Kamakura, Otaru, Aizuwakamatsu) already run over on their own people. Trips from abroad see the towns
  too (one rule); their zone files are not rebuilt for it, so their departures run a little over until their
  next rebuild. A zone file also says the beta its `zone_tw` was made with (`tw_beta`, T-6048), so the sim
  turns it back into the town's visits a year, which count towards the zone's touristiness beside its
  attractions (docs/demand-market.md "Touristy zones"); a file written before then has none, and its towns
  count as touristy only through attractions.json. Counts are mostly summed visits (延べ). `pipeline/market_tourism.py` rebuilds the outlines and
  points from the table. Measured: notes/T-3280.md "Stage 2", notes/T-5959.md.
- **Pairs**: places whose centres are under **250 km** apart pair 6 km zone to 6 km zone at their
  own distance; farther places pair at the distance between the places' centres, so their 6 km
  pairs add up to the places' trips exactly, each end's share by its zones' departures over the
  normalisers and its attraction (T-377). Opposite totals are averaged.
  Pairs under 0.01 trips a day each way are never solved (no rail) and are left out of near places'
  totals; far places' trips keep them, and so do the trip explorer, which adds a zone's such pairs
  with a far place as one lump priced centre to centre [T-4720], and a selection's far-end place
  bubbles [T-4759] (`Market::lumped`); its far 6 km zone bubbles [T-4759] too, those with 0.5 trips
  or more. Distances are great circles [T-128]. Local
  outings taper over 40-80 km, so the two layers meet without a gap or double count.
- **Market rows**: each place's row (`app/src/game/market-rows.json` by zone id, T-776: its zones' sums, centre, country, income,
  landmass, parking, its airports' drive times and direct flights, and its trips with every place
  under 250 km, every zone pair added up) gives any pair of places its trips and modes with no pack
  open; `bin/market_pack.rs` writes them from the places' packs (a row reads its own and those under
  250 km, so only the rows near a changed pack are written again, T-929).
- **Commutes between zones**: the cross-pack part of the joint commute gravity
  ([demand-kernel.md](demand-kernel.md) 4.4, [zones.md](zones.md) 4), solved over each group of packs whose
  outlines come within 50 km of each other (T-539), spread from 2 km gravity zones to the
  market's zones and kept where at least one a day travels between two 6 km zones (each home zone's
  dropped commuters given to its kept pairs). They travel at the local commute's timing (70/12/6/4/8%
  to work, the return 2/18/58/16/6% on the same station pair reversed) and 0.30 of a weekday's at
  the weekend.
- **Everyday outings across a zone line** (T-1175, T-1176; [zones.md](zones.md) 4a): errands,
  social, school, university and medical outings drawn offline over the neighbouring packs' zones,
  by 6 km pair and purpose with each pair's walking share with no rail, kept at one a day or more.
  Built between served zones as the commutes are; each purpose's outward and return timing; the home
  end walks or rides from 5 km, the activity end walks. Walking takes its part of the everyday
  layer's three-way logit (its weight from the pair's walking share), rail and the car split the
  rest on the ratio curve with the commutes' car, and rail takes its share of the walkers. Their
  loads are their purposes'; a weekend scales their counts by errands' factor and their loads by
  each purpose's.
- **What is solved**: pairs are built only between 6 km zones some station serves, whose stations
  share a track component. Rail competes with the car on one landmass (T-375's, fixed links joined)
  and with the plane between far places that both have airports. A pair with neither (two
  landmasses, near or with an end that has no airport) has rail as its only way [T-2216]: each
  income group's rail share is `Params::bound_share` against the car the pair would have over a
  bridge that is not there (all up to 3 times its cost, none from 4, linear between), the rest no
  way. Commutes and outings between two landmasses the same against their own car, with no walkers.
  Zones on two lands count as two landmasses (T-2216 stage 2, `Market::zone_rule`): a zone's land is
  its main part's (`zone_parts`; the pack's most populous part is its place's landmass, another part
  its world landmass where it reaches the grid's edge or lies on another landmass than the main
  part, else an island of its own), so the pair loses the car, keeps its places' plane, and with
  none takes the bound. A zone's sites walk and ride only to stations on its land, a station's land
  being its nearest site's own part's (the local layer's rule, demand-mode.md 4.3).
  The trip explorer gives code 8 where that cut-off leaves rail at 0 (`marketTrip.cutOff`). The city
  inspector's inter-city bar shows these trips as "No route", not car [T-2216 stage 3]: per corridor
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
  ride to, by their trips; a station's far-zone rows stay the sampled pairs'. `?perfOff=chunks`
  solves every pair.
- **Elsewhere**: a place's or a 6 km zone's departures less its trips with every place are its
  trips with places that have no zone; shown, never solved, their modes not modelled.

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
trip's fare is weighed again by its group's factor and by its origin's fare scale over its default
(its country's, or with fares by city its own city's, T-3766: `set_fare_factors_by`) (on the expected fare km of each station pair's strategy as searched, so routes stay as the search
gives them) [T-1286]. Commutes and outings between zones keep one group, the car's money at 3
minutes a dollar and the fare at their home's weight in mode choice, but share the longer trips'
route search, so they too pick routes at 0.4 (the lie; notes/T-3239.md). Rail's cost covers the
whole rail trip, access included, and is chosen as in the local layers (T-718, demand-mode.md
4.3, T-710): the pair's riders spread over its station pairs (up to 10 access stations at each end, 5.2)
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
  the market row's `cu`, 15 cents where a row has none) and the destination's parking (the local rule, docs/demand-mode.md 4.3, baked into the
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
  different number of ferries, keep the centres'). Every longer trip's drive between two zones of the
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
  each station as a trip's start both ways (`Skims::entry_r`), and the longer trips' riders board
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
weight against the car, the walk tier and the 10 km walk reach as locally, at the zones' centre distance; `costs::walk_odds`,
T-4721), rail and the car split the rest on the ratio curve of their costs (demand-mode.md 4.3, T-918), the drive weighted
1.33 plus the work end's parking; their loads are the work purpose's [T-158]. The walking rule (a station pair slower than
walking is no option) is not applied to them, nor to the outings.
Their drive, and the everyday outings', is the local car's (demand-mode.md 4.3 "Driving", `local_drive`) [T-4721]:
no 15 minutes to start, each end's first 2 km on local streets and up to 8 km more on main roads at that end's
speeds, the road 1.25 times the straight line times the zone pair's routed road km ratio (its minutes ratio stays the
longer trips': its fitted 24 minutes at the ends are what the street speeds stand for). Each end's speeds are the mean
over its 6 km zone's sites, each at its 2 km zone's homes and jobs per km² of land (a 600 m site counting 0.36 km²),
weighed as the access lists weigh the sites: people at the home end, jobs at the work end, people plus twice the jobs
at an outing's activity end (`Streets`). Inter-city trips' period
shares are 20/35/25/15/5%; their weekend factor 1.58.

Not modelled yet: coach, a car carried by ferry between landmasses (car ferries count as no road,
T-2216), flights within a place (Naha - Ishigaki is Okinawa's own: boat only), induced travel, traffic
on routed drives.

## 5.2 Where a long-distance trip starts and ends

Origin access is population-weighted; destination access uses population and jobs. Each site offers
nearby stations through the local layer's walk and, where it applies, rides (5.3). Each zone end
keeps its 8 best-weighted stations, then up to 10 in all: first the best station of the line longest
along its stops, if longer than any line the list has (an inter-city line the metro does reach, whose
own station a zone of many metro stops would otherwise drop, sending every long trip by metro to it)
[T-4567, T-3483], then the best station of each track component none of those is on (an inter-city
line not linked to a city's metro) [T-1506]; a station only bus routes or lines with no trains stop at
takes neither slot. The long line goes first so a city's small separate lines (a monorail, a tram)
cannot take every spare slot. The longer trips, commutes and outings between zones and the trip explorer use the same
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
population over the zone's (of arrivals, its attraction over the zone's). The numbers are the
market's own, summed from its zone pairs; a place whose pack is not open is counted by place only
(a far one exactly, a near one as the places' trips times the selected zones' shares of their
place's departures and attraction). A station's riders come from the same assignment that
loads the lines, so they add up to its entries and exits.

## 5.3 Park-and-ride

The regional layer rides to stations as the local layer does ([demand-mode.md](demand-mode.md) 4.3, T-371),
through the same `kernel::access_options` [T-373]: from each 2 km zone of the market's sites
(their homes and jobs, as a local zone's, give the drive's speeds and the parking), the cheapest
station of each of the 6 cheapest lines within 15 km, then up to 2 more, the cheapest line of each
track component none of those 6 is on, its station needing a line with trains [T-1511], the first of
the 2 going to the cheapest station of the line longest along its stops, if longer than any of the 6's
[T-3483]: so a zone in a city of many metro lines still rides to an inter-city station, linked to the
metro or not, and that station can take its slot in the access list (5.2). The local layers keep the 6 alone. Each ride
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

A place's market pack holds its sites, its 6 km zones' normalisers and its commutes to other
places (sizes: notes/regional-history.md). The solving workers open it with the zone (viewed,
beside the view, reached, or a station within 30 km of its box) and close it as they close the
zone; a worker composes the market from the packs it holds. It runs in the same worker pool as the
zone packs, periods divided among workers. Each period advances all populations from one frozen
aggregate flow vector per crowding round. Details and checks: [T-117](../notes/T-117.md),
[T-276](../notes/T-276.md), [T-377](../notes/T-377.md).
