# Demand checks between cities

For local trips see [checks by rule](../notes/demand-checks.md). For pack inputs see
[country data](country-data.md) and the [data register](data-register.md).

## Intercity ([regional.md](regional.md) 5.1)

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
- **No car between landmasses** (T-377, T-2216). A ferry is no link. See
  [Islands no road reaches](../notes/demand-checks.md#islands-no-road-reaches).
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
