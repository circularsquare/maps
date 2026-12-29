# Demand assumptions to recheck for cities around the world

Anita's list (2026-10-12): every demand rule must hold up worldwide, so for a city with a very
different density pattern, commute culture, car ownership or income. Each entry names the rule (the
doc linked beside it or in its section's heading holds it; a rule with no other home is here in full), why it might
not carry over, and what would check it; a task that adds or changes a
demand rule updates its entry. Demand is simple on purpose (Anita, 2026-10-17, T-636): no fitted
calibration, Anita's two ceiling tests the targets, real cities loose checks. The measurements
behind the entries are in the notes each cites and in notes/demand-measurements.md.

Which sources each country has, which are used, and which procedure its packs follow:
[data-register.md](data-register.md). [Country data](country-data.md) explains how the pipeline builds the packs.

## The first country outside the US: Canada (Toronto, T-277, 2026-10-13)

See [Canada](country-data.md#canada).

## Tier 0: global sources only (`pipeline/tier0.py`, T-287, 2026-10-14)

See [Tier 0](country-data.md#tier-0), including [Work from home](country-data.md#work-from-home).

### Universities

See [Universities](country-data.md#universities).

## Homes ([demand-rules.md](demand-rules.md) M2 to M5)

- **People in institutions are not homes** (T-234). Why it may not carry over: censuses differ in
  where they count these people. Some count prisoners at their home address, not the prison
  (several US states now reallocate them for redistricting, though the 2020 PL file does not);
  register-based censuses (the Nordic countries, the Netherlands) count people at their
  registered address, which for long-stay inmates may be the institution or the old home; some
  publish institutional population only for large areas or not by type. Where no small-area
  figure exists, a global fallback is OSM `amenity=prison` and `amenity=nursing_home` polygons
  with a capacity estimate, and a population grid (GHSL, WorldPop) that spreads census totals by
  built-up area will put prisoners and residents of big care homes wherever the census put them,
  usually the institution's district. Elsewhere, where nursing homes are rare (most of Asia and
  Africa, where the old live with family), the rule matters less; where incarceration is far
  lower (Europe, Japan), prisons matter less too. Check, per country: does its census or register
  count prisoners at the prison, and is there an institutional population by small area; for one
  big prison per country, compare the population grid's cells over it with its capacity.

## Commute flows ([demand-runtime.md](demand-runtime.md))

- **Distance curve shape.** Builds use d^-1 exp(-d/R km), with R from the country's
  `commute_reach_km` or `commute_reach_default_km` in `borders.json` (each country's reach and
  source is in [data-register.md](data-register.md) "Commuting"). Check the reach against observed flows
  between packs where available.
- **Older packs.** Readers use the curve in the pack header. Packs that had a flat end keep it
  until their next solve. In those packs a job in the home square weighs as much as one in
  the next square, f(d) = f(max(d, 2 km)). National reach curves have no flat end.
- **No trips under 500 m** (T-5980). Why it may not carry over: travel surveys differ on
  counting short walks (some drop trips under a few hundred metres or a few minutes, some count
  every one), so a survey's mode shares may already hold or leave out what this cuts. Check: a
  survey's share of trips under 0.5 km, and whether its mode shares include them.
- **Border factor.** Commutes are cut at national borders only ("Commutes between zones" below), never
  at a region's or a state's.
  Check: for each new country, whether its regional
  borders show any measurable effect in its flow data, and whether a city-state (Berlin, Vienna,
  Mexico City) shows one too.
- **Doubly constrained balancing, with a pull cap** (T-1000). Holds where job counts are reliable
  and most workers commute within the pack. Where jobs data is a proxy (GHSL, tier 0's
  building volume) a cluster of towns can have far more jobs than workers next to one with far
  fewer, and without the cap the balance sent workers hundreds of km between them (Golmud, Lhasa).
  Check, for a new country: the share of jobs held at the
  cap (`gravity.pull.held`), high only in thin, proxy-job country and on islands.
- **Long commutes, a set rate** (T-1000). 1% of every zone's workers commute to jobs 50-150 km
  away, a judgement for "low" (Japan's census has 1.6% of commuters crossing a prefecture line).
  Why it may not carry over: belts of commuter towns 50-100 km out (the Northeast Corridor,
  London's home counties) commute more than that, and the balanced layer carries some of theirs;
  remote country less. Check: the share of a country's commuters over 50 km against its census.
- **Job locations from registers.** LODES places jobs at the reporting establishment; head-office
  lumps (T-043) exist in other countries' registers too, and many countries have no workplace
  data at all (the GHSL proxy would replace it).

## Mode choice ([demand-rules.md](demand-rules.md#mode-choice))

### The curve, islands, damping and propensity

- **The ratio curve** (T-918). Why it may not carry over:
  where trips are long and slow everywhere (India, Lagos), a ratio judges a 30 minute saving on a 3
  hour trip as worth little, which may undersell a fast intercity line there; the power 3 is
  Anita's choice for play, set against her two ceiling tests, not fitted to any survey. Check: a
  country's rail share by trip length against its travel survey, short and long trips apart.
- **The long-trip power** (T-5573, [regional.md](regional.md) 5.1 "Mode choice"). Longer trips split among
  rail, the car and the plane by the ratio curve written for any number of modes, steeper: each weighs
  1 / (perceived cost)^8 (`LONG_POWER`). Power 8 was Anita's pick (2026-12-07) from powers 3 to 10
  measured on ten published corridors (notes/T-5573-stage1.md): lower powers gave the plane too much of
  New York - Washington. No fade: a mode 4 times dearer keeps a sliver, unlike the city curve.
  Why it may not carry over: one power for all
  lengths and countries, set on a lone line per corridor; no power lifts a 120 km/h line between
  New York and Philadelphia past about 40% between the stations' areas (access, wait and fare hold
  it there). Check: the same corridors on the real network, and a country's long-trip survey by
  distance (MLIT's Inter-Regional Travel Survey, Eurostat, NEC FUTURE), at two lengths, so the slope as well
  as the level is seen.
- **Islands no road reaches** (T-2214, T-2216; demand-rules.md M71–M73, regional.md 5.1
  for places and zones on two landmasses).
  Why it may not carry over: where road ferries are part of
  the road network (Sweden's vägfärjor, Norway's riksvei ferries, the Philippines' RoRo routes,
  Indonesia's ASDP crossings) an island keeps a real car the model takes away, and a player's
  boat there fills with drivers who in fact cross by car; OSM ways a car can use but the public
  cannot reach still join (a private bridge, a service track over a dam); the gravity sends trips
  across water as if it were land, so a busy strait's island draws too many (Vashon about 3 times
  its ferry's riders, notes/T-2207.md 3). Check: per country, the people on parts other than the
  first against its known car-free islands, and an island's trips
  across against its ferry's riders.
- **Cost damping** (T-495). It shapes walking's share only: rail against the car is the ratio curve's, longer
  trips the long-trip power's. The form and power follow UK WebTAG's cost damping and long-distance mode choice studies. Why it may not carry over: the car's minutes
  are the US car's (speed, fuel, occupancy), so where long drives are slower (India, Lagos) a
  trip's scale falls further than its distance warrants. Check: a country's walk shares by distance, as
  "Walking the whole way" below.
- **Rail propensity** (T-636). None: `asc_rail` is 0 everywhere; Anita chose a sensible and
  clear model over fitting the real cities.
  Why it may not carry over: with no constant, habit, income, bus competition and what the car is
  good for show up only where time and money show them; countries where rail is the norm beyond
  its minutes (Japan, Switzerland) will look low, and where bus riders crowd the train (Seoul,
  London) high. Check: a new country's station entries against the model's level, and its census
  rail share by area where it has one; a country constant only where a real network's counts show
  a gap the worldwide value cannot close.

### Driving and parking

- **Driving alternative and parking at home** (T-854).
  Everyone can drive; drive times and costs are the US car's, and the car stands for every way of
  getting about but rail and walking. Parking at the home end needs only the pack's `pop`, so it is one rule
  in every country, with no car-ownership data anywhere. Why it may not carry over: density
  cannot see income, so a dense poor district where few own cars (Lagos, Mumbai) drives as much as a
  dense rich one, and a city of minibuses, motorbike taxis or bicycles is priced as if those riders
  drove; car ownership's real spread between countries (Paris's 65% of households without a car
  against Houston's few) shows only through density. Check: a city's rail share by area against its
  census mode share where it has one (T-509), dense cores against suburbs.
- **Routed drives** (T-275; between places T-279, T-2424, [regional.md](regional.md) 5.1). Why it
  may not carry over: the scale ties every city to New York's speed fit; shortest-distance routes
  undercount more where drivers keep to a sparse motorway grid (Los Angeles, Houston) and less in
  old street grids (European centres); OSM's classification differs by country (rural roads
  tagged `track` are not in the drive graph), and residential
  coverage is thin in parts of Africa and Asia, where the nearest road joined can be kilometres
  off. Ferries that carry cars (Hong Kong, Istanbul, Seattle, the Baltic) are not roads locally, so
  a city across a strait has only its bridges and tunnels; between places a car ferry counts only
  where OSM tags it for cars, and a ferry so tagged where few cars really sail (or one left untagged)
  shifts the pair. Check: per new country, the
  commute-weighted factor the pipeline reports and the median snapping distance (US packs:
  94-213 m); a city's ACS-like car commute times against the model's, as T-090 did; the market
  drives' log of car ferry lines and pairs with a ferry.
- **Long drives** (T-370, T-938).
  Why it may not carry over: 110 km/h assumes a motorway between the ends (US, Canada, western Europe); where long
  roads are two-lane or congested end to end (much of India, Indonesia, Lagos) the middle is far
  slower, and a sprawling metro whose dense core is wider than 10 km (Mexico City, Jakarta) is
  slow for longer. Check: a few typical door-to-door drives of 50-130 km per new country against the
  model's (notes/T-295.md has the US, Toronto and London ones), and the city's published average
  driving speed against the ceiling harness's `drive` output (notes/T-1147.md).
- **Parking** (T-380, T-372, T-440; by income T-2278, T-2677).
  Why it may not carry over: prices relative to wages differ (Tokyo, Hong Kong and Singapore
  dearer; much of the US Sun Belt, Africa and South Asia cheaper, with informal kerb parking),
  and free parking at work is commoner in North America than in Europe or East Asia; the 15 and
  the 8,000 are the first country knobs. Other cordons (Stockholm, Gothenburg, Singapore's ERP,
  Milan's Area C, Durham) join the list (`kernel::CORDONS`) when a pack covers them. Check: a day's parking price in
  a city's main and secondary centres against the rule, and a free-parking-at-work survey where
  one exists.
- **Driving to school** (T-3624, Anita 2026-11-18: "about twice", one factor and nothing else). A
  school trip's car counts twice in mode choice, everything a driver pays (the drive, ownership,
  parking at both ends) times `purpose::SCHOOL_ROW.car_mul` 2: pupils don't drive, a parent drives them
  and makes the trip too. It is read wherever the car is weighed for a school trip: the everyday
  layer's choice against rail and walking, its share walking with no rail, the trip explorer, and
  the outings across zone lines (`intercity/pass.rs`; their walking share with no rail is made by
  `bin/cross_everyday.rs` with the factor). University is its
  own purpose and keeps 1; commutes, the longer trips and the drive to a station keep 1 too.
  Why it may not carry
  over: where pupils travel alone young (Japan, much of Europe) or by school bus (the US, where
  "walking" also stands for that bus), the driving parent is rarer than this; where few households
  have a car the factor matters little. Check: a country's travel survey mode shares for school trips
  (NHTS, England's NTS) against the model's school shares.

### Walking and riding to a station

- **Routed walks** (T-275, T-1164). Why it may not
  carry over: the water mask is OSM's everywhere but Toronto (StatCan's); OSM's `foot=` tagging
  on bridges is good in Europe and patchy elsewhere, and trunk bridges are assumed to have no
  footway unless `foot=yes`, which drops real footways in countries that tag them on the road
  itself; walking ferries (Istanbul, Hong Kong's Star Ferry, Venice) are no walk; a bridge
  passing over an island joins the island (Roosevelt Island over the Queensboro Bridge).
  Barriers other than water (motorways, rail yards, gated estates, rivers in deep cuttings) are
  not barriers. Check: the probes in notes/T-275.md for a few crossings per city
  (`pack_walk --probe`).
- **Walking and riding to a station** (T-371, T-389; between zones regional.md 5.3). Nothing in it is per
  country: drive speeds come from density, parking from job
  density, and nobody lacks the ride for want of a car. Why it may not carry over: `p_ride` stands
  for getting the car out and walking from the car park, a North American picture; where the ride
  is mostly a bus, a share-auto or a motorbike taxi (Mumbai, Jakarta, Lagos) its fixed cost
  includes a wait and should be larger, and where cycling is the usual way to the station (the
  Netherlands, Japan) the ride is cheaper and shorter than here. The work or activity end walks
  only; errands of 5 km or more ride like commutes, though a lift or taxi to the shops may be
  rarer than one to work. The regional layer uses the same rides:
  commutes between zones at the home end, inter-city trips at both ends with only a drop-off
  (`d_drop`) at the far end, which stands for a taxi or a pick-up; where taxis are cheap and common
  (much of Asia and Latin America) the far end is easier than this, and where long trips end at a
  rental car or a long walk it is harder. The
  weights are fitted on New York only (T-372). Check: the share of rail riders
  reaching the station by car or bus per sampler city (UK NTS for London, Metrolinx surveys for
  Toronto) against the model's home-end ride share (rail trips at the ride access entries, `Subzones::ride`).
- **Where a selection's train riders are drawn** (T-1920, demand-views.md "Selections", `flows`).
  Why it may not carry over: where stations are dense (Tokyo,
  Paris) nearly every cell is in reach and nothing moves; where stations are far apart a far
  subzone's riders gather on its cells nearer the station, more than in New York.
- **Walking the whole way** (T-558, T-636, T-3888, demand-rules.md M61–M65). Why it may not carry over: walking tolerance
  differs by climate, culture, street design and safety, and the share who can't walk far with age
  (people 65+ are 29% of Japan, 3% of Nigeria). Check: a country's travel survey walk shares by
  distance (NHTS, England's NTS, France's EMP, Japan's person-trip surveys) and its census
  walk-to-work share.
- **The boarding cost** (T-3888, T-3910, T-4041). One number for every place. Why it may not carry over: the
  depth of stations (Moscow's or Kyiv's
  deep stations take minutes of escalator, a street-level light rail none), lifts and escalators. Check: station
  access times from a travel survey or an
  operator's published entrance-to-platform times.
- **Trams** (T-2926). A tram line is a rail line: it boards as any line does (the boarding cost's 2 and 2
  not at a stop on the street), each tram section counts as three quarters of a rail car in seats, rated and crush loads,
  and a cell keeps at most 3 tram-only stops and bus stations combined among its 6 nearest stations, so a street of
  close stops does not crowd out the metro a short walk away. A tram stop a metro or rail line also serves is
  an ordinary station. All three are one number for every place, for commutes, everyday trips and the market
  (longer trips, and commutes and outings across a zone line) alike (T-3909, T-3919). Why they may not carry over: where
  trams run in mixed traffic with long waits at signals or are unreliable, the missing boarding penalty
  makes them too attractive; where trams are the main mode (Melbourne, Zurich) a cap of 3 undercounts
  how many tram stops people choose among. Check: a city's tram boardings per route-km against its
  published ridership (Melbourne, Zurich, Toronto streetcars).

### Value of time, income and crowding

- **Value of time and fare sensitivity** (T-1277, T-1521, T-2670). A fare dollar costs 4.4 x
  (GDP per head / $90,000)^-0.5 perceived minutes, by the country the trip starts in. The 0.5 at market
  rates is the low end of the evidence (notes/T-2668.md); Anita prefers
  the gentler scaling ("seems like a good compromise"). Why it may not carry over: incomes differ within a
  country as much as between (a Mumbai suburb against Bandra), which the local layers ignore, and
  their car's money should scale too. Check: a country's transit fares against its
  income, and its fare elasticity where a survey publishes one.
- **Starting fares** (T-1906, T-2670, [track-and-service.md](track-and-service.md) "Fares and the ledgers"). Simple on
  purpose (Anita): one straight line times each country's income scale; real short
  metro fares sit at 0.5-2x these. Check: a country's published fare at 50-150 km against it (notes/T-1521.md).
- **High-speed fares** (T-1626, T-3338, track-and-service.md "Fares and the ledgers"). The default multiplier sits under the real premium (about 1.5)
  because beside a parallel local line 1.5 left a high-speed line a third of the riders 1.0 did
  (notes/T-3310.md). Why it may not carry
  over: where high-speed rail is priced near conventional rail (Spain's Avlo and other low-cost
  services) the default overcharges. Check: a country's high-speed fare a km against its ordinary one.
- **A line's own fare multiple** (T-3567, T-3578, track-and-service.md "Fares and the ledgers"). Mode choice, station choice, the market's income groups and
  the trip explorer read it in each station pair's cost (`trip_base_mul`): where riders split between lines the pair takes the
  mean of the branches' largest multiples weighted by departure shares, exact on a single route and a little under the riders'
  mean where a split follows a line with a multiple. Choosing between routes inside a strategy does not see
  it. Income takes what the multiples add past one base (`base_extra`, below 0 under 1) into the network's
  pool of base fares, shared between lines with each line's weights and its cap of bases a boarding times
  its own multiple, and never below 0: a line at 0 takes no base. Which line's multiple set a trip's
  base is not traced; the pool's network-wide shares stand in.
- **Income groups on longer trips** (T-1431, regional.md 5.1). Not in the local layers: there it would cost
  about 2.4 times the solve time (notes/T-1431.md). Why it may not carry over: a quintile table is a national average (cities
  are richer than the countryside), survey years differ by decades, and the trip rate by income
  within a country is taken from the one between countries. Check: a country's long-distance
  travel survey by income band.
- **Which line riders take** (T-4041, T-4050, T-4250, demand-rules.md "Mode choice"). Why it may not carry over:
  elsewhere real timetables also space lines that share only a
  platform or meet at a junction, and where riders check a live departure board or an app they
  know the next train, which this rule assumes they act on. Check: the split between an express and a local on
  a corridor with published line counts.
- **Waiting and crowding penalties** (the wait and the change in demand-rules.md "Mode choice", the crowding curve in demand-rules.md "Capacity and crowding").
  A wait counts as plain minutes, half the headway, with no
  weight (Anita, T-585), where the literature (mostly US and European) weighs a platform wait
  1.5-2.5 times a minute aboard and a long wait at home before a known departure less. The
  crowding penalty's shape is from that literature too, but it starts only at 70% of a car's rated
  load of 160 (Anita, T-710, kept by T-2186; the literature starts it where the seats run out, 44
  a car); riders in Tokyo or Mumbai tolerate crowding very differently. A change costs a
  fixed 2 perceived minutes beyond its wait and walk (Anita, T-717), where the literature puts
  5-15 perceived minutes on one, wait and walk often included. Why it may not carry over: where trains are
  sparse and timetabled (rural lines; the market's inter-city trips have a planned wait, T-1430) riders plan for the departure and the half
  headway overstates the wait, while on unreliable or exposed platforms a minute feels longer.
  Check: station entries against the counts, where a wait weight shows up as too much or too
  little pull to frequent lines.
- **Route choice by relative difference** (T-710, demand-rules.md M85–M86). Set by judgement, not fitted. Why it may not carry over: the trip's length comes
  from the straight line at an assumed rail speed, so a country with slow rail (or long access, as
  where riders ride to stations) has longer real trips than the rule assumes and gets a choice
  slightly too sharp. Check: the trip explorer's share on the clearly faster route of a few
  trips with unequal options, and station entries against the counts.
- **Crowding rounds** (T-434, demand-rules.md "Capacity and crowding"). At most three. Measured on New York and Tokyo-sized grids, where the
  peaks still move a few percent at round three; a far more crowded network (Mumbai) may need a fourth peak round.
- **Riders left behind** (T-188, demand-rules.md "Capacity and crowding"; T-575, demand-rules.md "Mode choice"). Nobody rides a full line the other way to
  board upstream, though Tokyo riders do (gyaku-nori). Why it may
  not carry over: crush loads differ (Tokyo's worst lines run at twice the rated load, 320 a car,
  and Mumbai packs more, pushers included, so "full" comes later; London and Chinese metros reach
  only about 1.3 times theirs, notes/T-2147.md; many European systems run emptier); where riders are
  routinely left behind (Mumbai suburban, Lagos, Chinese metros with
  queue control at the station entrance) they plan for it, and the perceived weight of that wait
  may be lower, while elsewhere one missed train feels much worse than its minutes; the peak
  shape within a period is US commute timing. Check: published crush capacities per car for the
  country's stock, and left-behind or platform-queue surveys where they exist (London's and Hong
  Kong's operators publish some).
- **The trains' room, as a queue** (T-1070, T-1255, demand-rules.md "Capacity and crowding"). Why it may not
  carry over: where a line runs past 150% for real (Tokyo's worst lines at 200%, Mumbai's peaks,
  with pushers) the cap holds rail lower than it is; where
  riders shift their trips to the peak's shoulders rather than queue, the shape overstates the
  queue; and patience on a platform differs by place (Indian and Chinese metros queue long at
  security and gates already). Check: peak-hour line loads against the operator's stated
  capacity, platform-queue or left-behind surveys (London's and Hong Kong's operators publish
  some), and whether the busiest lines' daily riders come out near their published counts.

## Other purposes

### Everyday trips

- **Everyday trip rates and distance scales** (T-509, `pipeline/everyday_rates.py`, the
  pack's `everyday` block). Each country's weekday outings a resident
  from its national travel survey: legs by purpose, the leg home under the activity it leaves,
  halved (surveys with a "return home" purpose spread those trips over the purposes first),
  errands = shopping, personal business and escorting, social = leisure, visits, meals out and
  exercise, business left out. A country with no survey in that file takes the median,
  0.497 / 0.291 / 0.044 (errands / social / medical). Every country's total is held to 0.4-1.2 outings a day, all
  purposes scaled alike (T-7217). The distance scales are one worldwide set (T-637;
  [demand-rules.md](demand-rules.md) M20), set for the share of trips
  under 2 km, not the mean, since surveys agree on that share (about half of everyday trips in New
  York and London alike). Why the rates may not carry over: surveys
  differ in what they count (short walks, trip chains, ages 5 or 6 and up, a weekday or the whole
  week), medical is split out only in the US, Brazil and Japan (elsewhere 0.044 is taken out of
  errands), and poorer countries' surveys (Sao Paulo 2.0 trips a resident) run far below rich
  ones', so the median is a rich-country default for Lagos or Mumbai. Why the scales may not: a
  city where errands are a long drive (US exurbs, car-built new towns) has fewer short trips than
  New York or London. Check: a new country's national survey by purpose and its share of
  everyday trips under 2 km, and its rail share by purpose against the game's everyday rail
  share.
- **Central destinations** (T-1092, demand-rules.md M21). Why it may not carry over: the density weight
  squares the attraction, so an error in the attraction proxy (tier 0's blend of jobs and OSM
  places, an estimated jobs lump) is amplified in where long trips end; and a polycentric city
  with weak centres gets its tail spread over many small ones. Check: a country's survey share of
  everyday trips over 5 km, and which zones take the most central trips (notes/T-1092.md) for a lump that is not a real centre.
- **Everyday samples** (T-397, T-1874, T-5953, demand-runtime.md "Which packs a worker holds"). A method with no data of its own, so it carries over as
  it is. Why it may not: a site far bigger than New York's largest campuses still has 100 homes,
  each standing for a wider area.
- **Social destinations** are population, leisure jobs and parks (46 / 46 / 8%, T-196). ATUS 2023
  puts only 23% of US leisure outings at someone else's home against the model's 46% population
  draw (the population draw also stands for neighbourhood leisure LODES misses), worth a look
  with any non-US survey.
- **Everyday destinations** (T-453, T-456). Errands are drawn by jobs in
  retail and personal services, leisure by jobs in food, accommodation, arts and recreation (LODES
  CNS07 + CNS19 and CNS17 + CNS18), as relative weights scaled to 15% and 8% of the pack's jobs.
  - *Where a country publishes jobs by sector by small area* (the config's `everyday` hook): a
    cell's jobs x its unit's sector share. Head-office units are left out (Japan), as are professional
    bodies' offices (England's SIC 94).
  - *A source is used only if plausible*: its total 8-20% of the pack's jobs for
    errands, 4-15% for leisure; and under 5% of it in 2 km zones holding over 3 times their share
    of both residents and the purpose's OSM places (+1 a zone), skipped where OSM is under 30%
    complete. A country's source is judged on its
    best-mapped metro (Japan's on Tokyo) and its sparser packs run only the level test, since
    their OSM misses roadside malls and resort hotels. Toronto's retail and other services fail
    it (suburban business parks with retail jobs), so Toronto's errands use the fallback.
  - *Elsewhere*: per purpose, c =
    min(1, OSM places per 1,000 residents / R), R = 5 errands, 3 leisure; each 2 km zone's base =
    0.75 x its share of jobs + 0.25 x its share of residents for errands (jobs alone for leisure);
    weight = base^(1 - c/2) x (OSM places + 1)^(c/2), normalised; inside a zone by OSM places,
    else jobs. Thin OSM leaves the base; complete OSM gives the geometric mean.
  - Why it may not carry over: small-area counts are rounded or suppressed; a sector table can mix
    wholesale or head offices into retail (the check catches the big cases); the fallback's base
    is the jobs proxy where a country has no workplace counts, and its OSM half follows mapping
    effort. Check: a household travel survey's shopping destinations by zone (Sao Paulo's OD 2017).
- **Parks** (T-196, demand-rules.md M18, M19). Why it may not carry over: the outdoor share depends on
  climate and culture (Nordic and Australian cities likely more, hot or very dense ones less, and
  ATUS is a year's average with no season); the reserve rule reads English names ("Park",
  "Recreation Area"), so other languages need their own words or the quarter for every reserve;
  OSM tagging differs by country (UK commons and recreation grounds are counted, but whether a
  country maps its urban parks as `leisure=park` at all needs a look); the half-point of 2,000
  residents per km² is absolute (about a US inner suburb), so in dense cities (Mumbai, Dhaka,
  Seoul) almost every park saturates and only size separates them, which is probably right.
  The size exponent 0.5 and the 2 km reach are
  judgement, not fitted. Check: a national time-use survey with a location code (the UK and most
  of the EU have HETUS-style diaries) for the share; park visit counts (mobile-phone or ticketed
  parks) in one city per country for the size and population terms.

### School, airport, medical and attractions

- **School and university.** NCES and IPEDS are US-only. Abroad: national school registers where
  they exist, OSM school and university points with an enrolment estimate otherwise.
- **Airport** (T-142, T-2896): FAA enplanements are US-only; OurAirports is global but needs a
  passenger figure. Outside the hand-built US and Ontario packs the figure is a published count where
  `pipeline/airport_passengers.csv` has one (national tables for China, India and Turkey; an operator's
  or statistics office's newer year where Wikidata's is old, T-4657), else Wikidata's patronage (P3872): whole
  years only (no month or
  part-of-traffic figures), the newest year outside 2020-22 from 2016 on, else the newest. The newer
  of the two wins; one year in both takes the lower (her rule, 2026-11-12: at or a bit under
  published figures, never over). Passengers / 2 are boardings. An airport in that table is
  taken even where OurAirports has no scheduled service. An airport belongs to the zone whose outline covers
  it, else (T-6245) to the nearest zone of its own country within 1 km, so a few hundred metres of coast drop
  none and a foreign airport just outside stays out. Gibraltar's is Cádiz's, whose outline holds Gibraltar
  ([zones.md](zones.md) 2, "Guests"). Its terminals snap to a cell within 3 km;
  one that places nothing is warned of in the build log. The O&D share (passengers not connecting)
  is the city's config, else `enrich_airports.HUB_OD_SHARE` (1 minus the published transfer share,
  rounded down), else DB1B for a US airport, else 1.
- **Airport staff** (T-4657, Anita 2026-11-28). Where tier 0 spreads jobs across a pack or within a district (`district_jobs`),
  each airport's land (the points within 3 km of its OurAirports point) is topped up to its staff:
  a published count in `enrich_airports.AIRPORT_STAFF` (Incheon 94,000, Hong Kong 60,000), else 800
  a million passengers both ways (published counts run 500-1,300). The jobs come from the rest of the
  pack or, in Hong Kong and Singapore, from other cells in the airport's district. Its share stays fixed.
  An airport that already has more jobs keeps them. Staff are ordinary
  commuters. Other packs with workplace counts (LODES, BRES, INSEE, the Pendleratlas, DENUE, Japan's census
  mesh, Shanghai's census) have them already and are left alone, as are airports on a guest's land
  (Gibraltar's), whose published jobs count them. It is in tier 0's jobs step, so a pack gets
  it when it is built again (a world run's row, a hand pack's `build_city.py`); the light pass does
  not reach it.
- **Airport trips across zone lines** (T-2896). The pack keeps its share
  of each airport's outings (GHSL people x exp(-d / 20 km) inside its boundary); the rest, the
  people outside it, go to the neighbouring packs through `cross_everyday` ([zones.md](zones.md) 4a). Unbuilt
  land and sea keep
  their share out (never handed to the built packs). People in another country (Natural Earth's
  outlines) count at the border factor the draw gives them (`borders.json`; T-3501), so the pack
  keeps what its neighbours cannot take: Hong Kong's people in Shenzhen weigh 0.05. A pack whose header has no
  country takes the registry's in the draw.
- **Big airports reach farther** (T-3502; everyday.rs `air_far`). An airport's O&D
  passengers a year over 10M, kept between 1 and 3, multiply its 20 km decay and its 80 km reach,
  the reach at most 150 km and faded over its last 40 km (40-80 km at 10M and under): 20M
  is 40 km and 150 km, 30M and over 60 km and 150 km. Its size is its terminal cells' outings (cells
  within 4 km together) plus its sites' `outside_outings`, x 732; tier0's pack share and
  `cross_everyday`'s draw take the same decay and reach (each site's `decay_m`, `reach_m`; a site
  without them keeps 20 and 80 km), so trips from cities in other zones (Suzhou to Pudong) come
  with the next airports step and cross_everyday; until then a pack holds only its own 80-150 km.
  Set on the CAA's 2023 survey of terminating
  passengers by county and region against the rule on GHSL people (notes/T-3502.md). Why it may not
  carry over: all of it is the UK, where few airports serve many people; the 10-30M ramp is
  judgement, and Birmingham (12M, about 10% from 80-150 km) stays under it. Check: an airport
  survey of where passengers start, outside the UK (Massport's Logan survey, Incheon's).
- **Medical** (T-142, T-387; `enrich_medical.py`, numbers in `pipeline/hospital_beds.json`). OSM
  hospitals, clinics, doctors and dentists everywhere; a hospital draws 1,000 visits a year a bed.
  Beds are OSM's `beds` where tagged; else 0.5755 x the square root of the site's floor area in m²
  (its buildings' footprint x levels, 5.75 levels where a building has neither levels nor height,
  or 1.625 m² of floor per m² of site where the site's area gives more), between 20 and 1,500; else,
  for a hospital mapped as a point, 47. Those numbers pool the packs where OSM tags beds well
  (`pooled_from` in that file), New York held out to check them.
  Every pack's hospitals are then scaled together to the World Bank's hospital beds per 1,000
  people (SH.MED.BEDS.ZS, the country's latest year; the world figure where the country has none,
  as for Taiwan) times the pack's population, and no site keeps more than 5% of the pack's beds or
  1,500, whichever is more, and never over 4,000 (the excess goes to the others in proportion).
  The scale sets hospitals against clinics and doctors; the shape only shares beds among
  hospitals. Of the beds left unallocated, allow up to one maximum-sized hospital (4,000 beds)
  for care outside the pack. Share visits for the rest among cells in proportion to their residents.
  This can bring more outings below the 500 m cutoff, reducing the number counted.
  Only a pack with no OSM facility and no such spread uses jobs to keep the purpose (T-897).
  Why it may not carry over: floor area is a weak guide, little better than giving
  every hospital the same size (notes/T-387.md); point hospitals are small private ones in Mumbai and Lagos but large ones in New York;
  some countries' latest World Bank year is old (Nigeria 2004, 0.5); and a national rate
  undercounts a city that holds its region's referral hospitals. Check: a national register of
  beds by hospital where one is open (Brazil's CNES, T-506).
- **Attractions** (T-263, `pipeline/attractions_json.py`, demand-rules.md M31 to M38). Global
  constants, except where a country's people hardly read Wikipedia: residents' outings and tourists'
  views in mainland China times 5 (blocked there) and South Korea times 2.5 (Namuwiki), observation
  towers excepted (T-1935; Anita: per-country attraction factors are fine). Why it may not
  carry over: the country factors rest on few figures (China 18, Korea 7), and another country
  where Wikipedia is little read would need its own; views follow fame abroad as well as visits, so a
  famous place with no figure runs high (the Oriental Pearl Tower 5.5M against about 3.4M, Delhi's
  Red Fort 7.4M); the staff rule's 2,000 and 1,000 are judgement, set on Disneyland and the Met; domestic
  tourism is one trip a person everywhere, rich or poor; a country's tourists see only its own places
  (a Belgian day trip to Paris counts at Belgium's places); the area limit cuts a resort far from town
  under its counts (Walt Disney World's parks to about half); a figure can be a whole institution's or a
  slip (the build estimates any above 25M); a country whose places have few editions (Nigeria,
  Brazil) gets few attractions. Hotels are not in the packs, so leisure jobs stand for where
  visitors stay. Check: a national tourism board's visitor table for a country's top places,
  against the file's figures.

### Timing, weekends and superholidays ([demand-rules.md](demand-rules.md) "Calendar")

- **Trip timing.** Period shares and departure profiles come from US data (ACS B08302, NHTS).
  Work hours, siesta patterns, school hours and late evenings differ by country.
- **Weekends** (T-260, T-262). England's NTS 0504b gives nearly the
  same as NHTS for the weekend as a whole, so the shape holds at least for rich car-owning countries. Why
  it may not carry over: the weekend is not Saturday and Sunday everywhere, so each country's legal
  weekend days decide which days run on these rates, its day of rest on Sunday's
  ([world.md](world.md) "Calendar"), but six-day working
  weeks in parts of Asia and Africa are not in a legal calendar; where Saturday work and
  school are common (Japan's and Korea's Saturday schools until recently, retail and informal work
  everywhere) weekend work and school run higher; where shops close on Sundays (Germany, Austria,
  parts of Switzerland) Sunday shopping collapses further than the US Sunday's 1.05 while
  Saturday's rises; and where public holidays cluster (Golden Week, Chuseok, Chinese New
  Year) the long-distance factor is a holiday matter, not a weekend one (below).
  The weekend also keeps the weekday's
  crowded route choices, which matters more where weekday crowding is extreme (Tokyo, Mumbai), but
  runs its own trains (T-3521). Check: each new country's national travel survey by day of week and purpose (most publish it:
  MiD Germany, ENTD France, the Japanese person trip surveys, the Korean household travel survey),
  and its legal weekend days.
- **Superholidays' days away** (T-264, world.md "Calendar"). One strength everywhere, a game choice (Anita,
  2026-10-26), not a measurement. Why it may not carry over: how many leave town differs (China's and
  Vietnam's migrant cities empty far more than New York at Thanksgiving), and where a holiday's
  name is not in the list (a national day off that people travel on) nothing happens. Check: a
  country's rail ridership over its long holiday, and whether its big holiday is in the list.
- **Superholidays' going-out and coming-back days** (T-1373, [demand-market.md](demand-market.md) "A superholiday's
  lean"). Population and density alone, from any country's
  zones; no birthplace table (Anita, 2026-10-26: home trips by population with a boost towards
  rural areas, small towns and smaller cities).
  Why it may not carry over: where people go home is a country's migration history, not its
  sizes (Shenzhen's go to Hunan and Guangxi, not its neighbours; a country whose cities grew from
  their own countryside has its home trips short), and one strength everywhere overstates a
  Thanksgiving next to a Spring Festival. Check: a census table of birthplace against residence
  by province or state, where a country's flows look wrong in play.
- **Weekend, holiday and superholiday trips to touristy places** (T-1374, T-5958, demand-market.md "A superholiday's
  lean"). Why it may not
  carry over: attractions.json shares a budget by
  Wikipedia page views, so a place few read about reads as untouristy (mainland China, where
  Wikipedia is blocked, reads low); beaches, ski resorts and most lakes are not attractions there
  at all. Check: a country's top destinations by its tourism statistics against the zones that
  come out touristy.

## Network and stations ([demand-rules.md](demand-rules.md#mode-choice))

- **Station merge and walking transfer distances** (100 m merge, 300 m walks). Fine for US
  stations; very large hubs (Shinjuku, Châtelet) have transfers over much longer underground walks.
  A bus stop's walks reach 150 m (`network::BUS_WALK_M`, T-4079, Anita 2026-11-23: at 300 m a dense
  bus network's connections looked "kinda silly / web-like"), against 300 m between stations.
  Merged bus stops' lie: a ride between two stops of one group is lost, which
  shows on short lines with close stops and on Auto lines (stops 400 m apart), about 1% of their riders.
  Two stations the player kept apart (T-4048) have a lie too: riders could still walk the
  street between them, and two stations on either side of the split that the distance rule did not link
  (100-300 m apart) still are a walk.
- **Complexes as transfer points** (T-161, T-197, T-717, demand-rules.md "Mode choice"). Set by judgement to agree with the existing walks, not
  fitted. Why it may not carry over: in deep, crowded hubs (Shinjuku, Châtelet, Moscow's linked stations,
  London's Bank) a long interchange is slower than 1.2 m/s on the straight line x 1.3 (stairs,
  escalators, crowds, levels the plan view does not see), and riders weigh it more heavily. A
  change across a platform costs its wait and the fixed 2, as in a cross-platform design (Hong
  Kong, Singapore); riders elsewhere may dislike changing more than that (the literature's 5-15
  perceived minutes a change). Check: published
  interchange times for a few big hubs (London's TfL interchange walk times, Tokyo station transfer
  guides) against what the rule gives for the same platforms.
- **Passages** (T-1281). A change between two stations the player joined by a passage walks the
  straight line between the platforms' centres at 2 m/s (moving walkways, no detour), weighted
  1.39 like any transfer walk, with the boarding's wait and the fixed 2 perceived minutes. Set by
  judgement (Anita's yes, 2026-10-25), not fitted. Why it may not carry over: real long passages
  (Paris's Chatelet, Tokyo's Otemachi, Hong Kong's Central-Hong Kong walkway) have stairs, gates
  and crowds that slow them below 2 m/s, and riders dislike them more than their minutes say.
  Check: a few published passage times against the rule.
- **Bus connections without a passage** (T-4079, Anita 2026-11-23: "raw connections lose 1
  minute"). A change on foot touching a bus stop or a bus station, through no passage, takes 1 real
  minute more than its walk (`network::CONNECTION_MIN`, in the walk edge, so the walking rule counts it
  too), so a passage there saves that minute; train-to-train walks are unchanged. A judgement figure,
  the size of a station building's saving. Why it may not carry over: a kerbside change between two
  bus stops can be quicker than a station's, with no stairs or gates. Check: none needed; it is the
  player's to buy away.
- **Bus stop connections** (T-4083, Anita 2026-11-24: free, no upkeep). A bus stop the player connected to a
  station or another bus stop (a kept stop's connections, up to 1 km) is in that station's complex in the
  snapshot (`clockDemand.joinConnected`): riders change on foot between them at any distance, the walk plus
  `CONNECTION_MIN`. Such a place is never folded into a run of merged bus stops (`busmerge::unmerge_connected`),
  whose walks reach only 150 m. A kept stop joining two stations makes them one complex for demand, not for the
  app's complexes, as station links through a third station do.
- **Changes inside a station building** (T-2220, T-2276, demand-rules.md "Mode choice"). The walk between
  platforms and any transfer fare are unchanged (with the walk cut too, a building that left one
  line's platforms outside swung a parallel line 83% on New York). Flat judgement figures the
  player buys; they read nothing local. Why it may not carry over: some real hubs are slow to
  change in however big their roof (Shinjuku, Chatelet, Penn Station's levels), where signage,
  stairs and crowds, not the roof, decide the time. Check: published interchange times inside a few
  big single-roof stations (Berlin Hbf, Tokyo, Grand Central) against the rule's.
- **Island platform changes** (T-3978, T-5166, demand-rules.md "Mode choice"). Flat judgement figure; reads nothing local. Check:
  none needed beyond the kernel test and ceiling tests unchanged.
- **Station upgrades in demand** (T-1281). A park and ride takes 10
  perceived minutes off a ride's fixed 15 to or from that station; a waiting room counts the
  half-headway wait there at 0.8 of its minutes, in route choice as in mode choice. Why they may not carry over: the
  value of a car park depends on car ownership and parking elsewhere (in a city where few drive
  it does little, which the ride's other costs already show); the shelter discount stands for
  seats, heat and cover, worth more in harsh climates. Check: rail shares at a city's park and
  ride stations against nearby ones without.
- **No train slower than walking** (T-1059, T-2265, T-2307; demand-rules.md M64–M65). A rule of sense rather than a fitted
  number, and it holds anywhere: M63–M65 govern which slower trains are refused. What can differ by place: straight lines stand for both walks, so where
  streets are far from straight on one side only (a station across a motorway or rail yard, a gated
  campus, hill towns with long stairs) the rule can keep or refuse a pair a real rider would not;
  and where walking stands for cycling or a short bus (Amsterdam, Tokyo's suburbs) the real
  alternative is quicker than the walk, so the rule is if anything kind to the train. Everyday
  outings across a zone line have no such check (the regional layer has no walks to compare).
  Check: in a city's trip explorer, a few short trips beside a station that the rule refuses.
- **The service span** (T-842, demand-rules.md "Mode choice"). Anita's range, 2026-10-21; the shape
  and the median of 1.7 h are judgement, not fitted. Why it may not carry
  over: the arrival shape it weighs riders by is the US one per period (the busiest-hour factors),
  and where people plan around a timetable (long-distance and rural lines, Swiss or Japanese
  regional clock-face service, a country whose last trains run past midnight) the tolerance is
  longer than a turn-up-and-go rider's; on long trips the cost ratio (M59) already makes the
  extra minutes weigh less. Check: night and late-evening rail shares on a real network with
  service ending early (a commuter line without evening trains) against the model's.
- **Bus corridors** (T-1464, T-3856, T-4224; reach in demand-rules.md M89, boarding, ride weight and least wait in demand-rules.md "Mode choice"; the bus's
  run time in [track-and-service.md](track-and-service.md) 6.7). Judgement
  figures, not fitted. Why they may not carry over: bus speeds
  run from about 10 km/h in dense Asian and African centres to 25-30 in North American suburbs, and
  the model gives every dense centre a bus lane's speed (Seoul's median lanes, Anita 2026-11-09), so
  buses where traffic holds them up in reality are faster here than real ones;
  where buses are informal or fares flat and separate (minibus taxis, many Latin American cities),
  the one fare curve and the free change to rail overstate the feeder; a 500 m corridor is long
  where people with cars will not walk that far to a bus, and short where blocks are huge. Check: a
  city's bus ridership per route-km against the model's on a similar drawn network.
- **Ferries as lines** (T-2195, T-3892, demand-rules.md "Mode choice"; speeds and sizes in track-and-service.md 6.8 and 6.9, the ferry
  multiples in its "Fares and the ledgers"). Why it may not
  carry over: real ferries are priced every which way (Staten Island's is free, NYC Ferry's and
  Sydney's apart from the metro, Istanbul's the metro's), so one curve and one multiple stand for all
  of them; a real boat holds 150 to 4,500 riders; demand's walks over water (three times a metre on
  land, standing for small ferries and bikes) stay, so a water crossing has its walk beside the
  player's ferry. Check: a drawn harbour ferry's weekday riders against the real one's at a similar
  headway (Staten Island about 70,000 a weekday before 2020 at a boat every 15-30 minutes).
- **Ferry fans** (T-2196, T-3892, demand-rules.md M129–M130). Why it holds: harbour ferries carry visitors and
  day-trippers beside their commuters wherever they run, and the ride is the outing as much as the way there.
  Why it may not carry over: where a ferry is a plain commuter crossing with nothing to see (a short
  river shuttle) the fans overstate its weekend riders; a sightseeing cruise that goes nowhere is no
  trip at all here; a long scenic crossing could draw fans past a direct train beside it, bounded by
  the share. Check: a harbour ferry's Sunday riders against its weekday's, where the operator
  publishes both.

## Intercity ([regional.md](regional.md) 5.1)

- **The world market's long trips** (T-377, T-7600). Both the ground and the faraway
  levels fit country totals at 100-300 and over 300 km (notes/T-7600-plan.md).
  Each directed country pair has a number fitted to travel counts
  ([data-register.md](data-register.md) "Trips abroad by border").
  Check country totals against national travel surveys and cross-border counts.
  A single number for a country pair can leave trips between large neighbouring cities low.
- **Trips within one zone** (T-3509, Anita 2026-11-18: "yes, all trips within should count"). The
  market's trips between two 6 km zones of one zone, its longer trips (25 km and more apart) and the
  long commutes that stay in their own zone (T-1000), count in that zone's Trips within, so in its
  train share and goals, with its local trips; its bubbles count them at both ends as its trips with
  other places (ui-demand-views.md "Local trip bubbles"). Before a game's first line there is no market, and
  the figure is the local trips alone.
- **Holiday places** (T-6846). Coverage depends on OpenStreetMap hotels. Japan's 79 listed resort
  towns draw nearby trips from reported visits, which prefectures count differently. Some
  count a person twice for two visits. Check a resort station's riders against the game's
  on a drawn line (Hakone-Yumoto, Atami).
- **Attraction inside a pack** (T-377). Before holiday extras, `population + 2 x jobs` is rescaled to the pack's people, so
  a pack counts as many people as the world field around it, its jobs only moving where in it trips
  end. Where Kontur and a pack's census differ the pack's near pairs move by the gap.
- **A zone's stations** (T-6875, 5.2 and 5.3). Why it may not carry over: a zone with more than two
  uncovered long train lines each from its own separate terminus (London or Paris style) keeps the
  two longest and can still crowd out a shorter ferry or regional line. Check: the trip explorer's
  served share on a country's main inter-city pairs, against the share of trips with a station in
  reach.
- **An inter-city trip's planned wait** (T-1430). Set by reasoning on Anita's call ("a 2 hour wait
  is fine"), not fitted (notes/T-1411.md). Why it may not carry over: where long-distance trains
  need booking days ahead, or run once a day, a 30 minute cap undersells the cost of a sparse
  timetable; where trains are late often, arriving early costs more. Check: rail's share on
  corridors served every 2 hours or less often against published shares.
- **No car between landmasses** (T-377, T-2216). A ferry is no link; "Islands no road reaches" above has why it may
  not carry over.
- **Air door to door** (T-378, T-1564, T-1521). The fare is one simple rule on purpose (Anita: predictable for the
  player). The starting rail curve sits under real long-distance rail fares,
  so a player who raises long fares to real levels meets the plane.
  Why it may not carry over: fares (the US pays about twice Japan and
  Europe; low-cost India, subsidised routes), airport times (US security is slower than a Japanese
  domestic flight), and a single 1M-passenger floor. Check: each country's air and rail share on
  its big corridors (MLIT for Japan, Eurostat's air O-D counts, DB1B).
- **Cars carried over water** (T-712). Toll bridges (Øresund, the Great Belt, Honshu-Shikoku) stay free like every toll
  road (T-270). Why it may not carry over: each crossing (the Channel, the Tsugaru Strait) is named by hand; a new
  fixed link that carries no cars (a rail tunnel) needs its own entry.
- **The longer trip's car** (T-276, T-279, T-1521). A car's running cost a km is per country (`countryIncome.json` `car`):
  pump price, plus the motorway toll where tolls go by
  distance on most of the network (Japan, China, Korea, Taiwan, France, Italy, Portugal, Greece,
  Croatia, Serbia, North Macedonia, Turkey, India, Mexico, Brazil); vignettes and the few tolled
  corridors elsewhere (the US, Spain, Poland) count nothing. Upkeep is left out: riders weigh what
  they pay on the trip. Why it may not carry over: a pump price is one day's, tolls are national
  rates on sample routes, and motorway speeds, occupancy and car ownership vary by country too; GRIP4's roads are
  its 2018 release's, so newer motorways are missing, and free flow runs 10-13% fast against traffic in dense
  corridors. Check: a fuel price and toll regime per country; a few routed
  drives between its biggest places against OSRM's.
- **Commutes between zones** (T-276, T-4721, [zones.md](zones.md) 4; their car and walk in regional.md 5.1). Their car, and the outings', is the local car
  from each end's density, so it carries over as the local car does; they walk under the local walk reach. Why that may
  not carry over: a straight line over water or a barrier between the zones walks more than it should,
  as the outings' does. Check: the walking share of the commutes into a zone from across its line, against its census.
  Overseas packs follow their pack country's commute reach.
  National borders default to 0.05, Europe's open-area land borders 0.10 except Italy–Slovenia (0.05),
  India–Nepal 0.07, closed borders 0;
  pairs with their own number (Mexico-US 0.08) and the reasons are in `pipeline/borders.json` `national`.
  Check cross-border flows against
  published worker counts, especially around Basel, Geneva and Luxembourg.
  - **Cross-border job-magnet hubs** (`pipeline/net_commuting.json`, `sim/src/demand/border_slice.rs`,
    `bin/joint_gravity.rs`): where the border factor can't reach a published cross-border worker count
    (into Luxembourg, Switzerland, Hong Kong and Macau; from Hungary and Slovakia into Austria, Sweden
    into Denmark, Czechia and Poland into Germany; Austria's row into St. Gallen also counts its commuters
    to Liechtenstein, a guest there; Monaco, a guest in Nice, has no row), a fixed border-commuter
    slice, one row per receiving zone, places each row's one-way count from feeder zones in `from_country` within `cut_km` (150 km),
    weighted by `o_g x f_home(d) x jobs_j` with no border damping. Cumulative outflow per feeder zone
    across all hub rows is capped at `max_feeder_share` (0.5) of its workers by water-filling; any 6 km
    home square with no slice pair at or above `--min` returns its workers to `ob` before `kappa` and
    Furness balancing so worker conservation holds and every pack's balanced layer stays square. The rows
    into Austria, Denmark and Germany come on top of what the border factor gives by itself, so their
    `workers` is the total aimed at minus that share. Solve-only
    for now (hub city panels and parking stay at their proxy counts until a pack rebuild). Each sliced
    cross-country pack pair records its blended creation factor in `slice_named`, which `market_zones.py`
    merges into `registry.market.national.named` so sandbox open borders hold sliced pairs near 1x instead
    of 20x while closed borders still scale them to 0.
  - **Which packs share a gravity** (T-539, zones.md 4 "Groups form themselves"). Why it may not carry over: two cities 50-150 km apart
    with nothing between them exchange no one. Check the country's census commuting flows between the packs
    when one is fitted.
- **Everyday outings across zone lines** (T-1163, T-1175, zones.md 4a). It uses
  only what every pack already has (its everyday attractions and rates), so it carries over as the
  everyday layer does. Why it may not carry over: a pair
  mixing short and long walks is only close to its one walk; walks across a line are straight lines (no pack's water
  routes span two packs), so a line along a river (much of the Pearl River delta) walks more than it
  should; where a zone line is also a hard barrier (a closed border, a sea strait between packs) the
  draw still crosses it at the national factor or 1. Check: on a line through one built-up area,
  about 25-30% of the arrivals at places within 3 km of the line come from the other side
  (Guangzhou - Foshan, notes/T-1163.md).
- **Zones** (T-276, T-719, T-788, zones.md 2). The unit they are built from differs in size by country, and where
  admin-2 units are tiny
  (French communes, Japanese municipalities) a coarser statistical unit is needed.
- **Zone pairs in chunks** (T-780, T-2641). Why it may
  not carry over: a station fed by few small pairs (a rural stop on a long-distance line) shows the
  sampling most, by a quarter or so of its market riders on Japan; a far city's stations get their
  long-distance riders in lumps, a few small lines (1,000-3,000 riders a day) move 2-5%.
