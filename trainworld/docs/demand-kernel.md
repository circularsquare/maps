[Back to the spec](../SPEC.md) | [Demand index](demand.md)

# Demand: the kernel (4.4)

How the commute and everyday trips are computed: gravity between zones, access, strategies, mode choice, loading and crowding.

### 4.4 Cost of computing it

Code in `sim/src/demand/`. Measurements: notes/T-005.md, T-019.md, T-020.md and
notes/demand-measurements.md; how this design was reached: notes/demand-kernel-history.md.

#### Gravity between zones

**Commuting does not enumerate cell pairs** (T-005: there are billions). Demand works on two
levels:

1. **Gravity between 2 km square zones, once per city.** Doubly constrained, commuting residents to
   commuting jobs (4.1), decay by distance: **f(d) = d^-0.8 x exp(-d / 30 km), x k between zones in
   different first-level regions** (the US packs' curve, carried in each pack's gravity block). The regions are US states (a cell's state is the one holding
   most of its census blocks' people and jobs); a square a state line cuts is one zone per state,
   both at the square's position. k is the pack's `border_factor`: **0.23 for the US packs**,
   fitted with the decay length on New York and Philadelphia LODES OD (T-162, T-198), and **0.45
   for Washington**, its own fit, since DC is a city counted as a state (T-181; `build_city.py`
   `CITIES[...]["border_factor"]` overrides `BORDER_FACTOR_US`). It stands for everything that
   keeps people working in their own state (separate labour markets, residency rules, tolls;
   T-159). A pack with no factor has 1. The fits and the alternatives tested (T-171): notes/T-159.md,
   T-162.md, T-171.md, T-181.md, T-198.md.

   **Borders outside the US** (Anita, 2026-10-12, T-181; reasons in notes/T-181.md). National
   borders get a factor; inside the Schengen area it is to be weaker (closer to 1) than across
   other national borders (not built: every national border takes `national_default` 0.05,
   [demand-worldwide.md](demand-worldwide.md) "Commutes between zones"). First-level regions
   (states, provinces, prefectures, Länder) inside a pack get none, factor 1, by default; a country
   whose own OD data shows an admin-1 effect can fit one, on its own commuting data when its first
   pack is built. Between packs the joint gravity takes its factors from `pipeline/border_pairs.json`,
   a hand list of named pairs of packs (T-2984: Gaza with each West Bank pack 0, West Jerusalem and
   the Ramallah pack 0.2; it also sets those packs' everyday outings and airport trips in
   `demand/cross.rs`), else from `pipeline/borders.json`:
   the pack's own where one pack holds both regions, else the country's `admin1_default` (US 0.23,
   Japan 1.0: no cut, T-5548), else `pack_line_default` 0.5 (T-584, T-1163), and across a national border
   `national` for the pair or `national_default`. The cut between a country's own zones is coming off country by
   country (notes/no-cut-plan.md).

   **4 km blocks in thin country** (T-852, `zone_size`). A pack may join an aligned 2x2 block of
   squares (even `gx`, `gy` at its lower-left) into one zone when at least two of its zones of one
   region lie there and each makes under 1,000 trip ends a weekday (`kernel::coarsen`); towns stay
   at 2 km. A pair with a block takes the mean of the decay between their squares, so a block draws
   as its four squares would with its homes and jobs spread evenly over them; distances (the drive,
   the walk, trip length, distance bands, the ride's minimum) are between centres, a block's own
   pair 0.52 of its 4 km side apart, and its land cap is its 16 km². The everyday destinations'
   decay takes the same mean. The decay table holds three runs per row (two squares, a square and a
   block at their centres' half-square offset, two blocks; `kernel::table_layout`), three times a
   2 km pack's; the distance and walk's cost of a pair come from its table index
   (`Gravity::dist_km`), in every pack. A station's zone is the square's or the block covering it; near pairs (the walk
   between cells, walking with no rail) are those with squares within reach of each other; the
   routes' windows go by each zone's lower-left square. A pack without `zone_size` is all squares.

   **The curve** (T-198, from T-185's diagnosis): d^-0.8 exp(-d / 30 km), one value for every US
   pack, flatter at the near end so residents of job-rich places commute out to suburban jobs as
   LODES has them, undershooting as Anita asked (how it was fitted and its effect per pack:
   notes/T-185.md, notes/T-198.md). It does not depend on the network, so edits never rerun it.
   **The flat near end** (T-1091, Anita 2026-10-23): every other curve (fitted on borough,
   municipality or commune pairs, or on distance bands, or borrowed from those) is held flat inside
   2 km, f(d) = f(max(d, 2 km)) (`kernel::Curve`, `FLAT_NEAR_KM`), so a job in the home square (its
   own pair 1.04 km) weighs as one in the next square; pairs 2 km apart and more are as before. The
   US curve, fitted on LODES block pairs, keeps its near end, and so does every Japanese pack
   (T-5548 B, Anita 2026-12-09: Japan's curve is set against MLIT's survey by straight-line
   distance, near end included) (`kernel::flat_near_km`: none on the US curve or a pack of
   country JP, 2 km on any other). A pack carries its value in its gravity block (`decay_flat_km`;
   absent, none), and every reader of the curve takes it from there: the runtime's table
   (`DemandApi::new` copies it into `Params::decay_flat_km`; `kernel::gravity` with no shipped
   factors uses the same), the joint solve and `read_pack.check_gravity`. A pack is solved with
   today's rule when it is built (`pack_gravity`, `coarse_zones.py`) or joined (`joint_gravity`, for
   the packs it balances) or re-solved on its own zones (`pack_gravity --keep-zones`, for a pack
   that joins nothing), so packs solved before keep theirs until then. A 4 km block's pairs take
   the mean over their squares of the flat curve, so a block's own pair is 3/4 at 2 km and 1/4 on
   the diagonal. The pull cap is measured against the pack's own pulls under the same curve.
   **Trips under 500 m** (T-5980, Anita 2026-12-09; `lengths::MIN_TRIP_KM`) are left out after the
   balancing, at every open (`Gravity::drop_short`): a pair's commutes are spread evenly over its
   two squares' points, and the share of those point pairs under 500 m goes (`1 - LenKernel::kept`:
   about 0.16 of a 2 km square's own pair, about 0.01 of the next square's, none further). The
   decay table's entries are multiplied by what is kept, the city's total and each zone's
   `home_k`, `work_k` drop by what goes, and no other pair gains it. Cut before the balancing, the
   short trips would move to farther pairs; packs ship the uncut factors. The walk between cells
   (`set_walk_fine`) leaves out its cell pairs under 500 m; a pair with only such cells walks
   between zone centres.
   The pipeline solves it (Furness, the sim crate's own code run natively) and ships a zone id per
   cell and two factors per zone in the pack (notes/T-004.md); opening a city rebuilds zone trips
   from them rather than solving. **The pull cap** (T-1000, `kernel::PULL_CAP`): every worker
   commutes (rows exact), and each zone's jobs are filled from homes, but a zone's pull (its column
   factor over its jobs: how much harder its jobs draw workers than their count and distance alone)
   is held within 20 times the pack's job-weighted geometric mean pull, either way. A zone whose jobs
   would need more pull keeps some unfilled; one with more workers than jobs nearby takes the
   surplus anyway. The zones inside the band share what the held ones leave or take over, all at
   one fill of their jobs (the header's `gravity.pull`: band, fill, share of jobs held). On China's
   countryside curve a pull of 20 is worth bringing the jobs about 50 km closer, so jobs past that
   draw no one in from the far side of a desert; ordinary places never reach the cap. Zone trips spread to cells by commuters at each end. **Joint
   gravity** (T-276, docs/zones.md 4): the shipped factors are those of one solve over every zone
   pack (`bin/joint_gravity.rs`, run by pipeline/intercity.py), so a pack's zone trips are the part
   of each commute that stays in it; `zone_home` and `zone_work` (per zone, the trips kept) let
   cells count their commuters per zone (`DemandApi::home_k`, `work_k`) instead of the pack's total
   over its people. Each pack's homes send as many commuters as it has jobs, scaled per pack as
   alone (scaled to the union, packs with net commuting from outside every zone would balance
   through their neighbours). The balance (T-297) runs per group of packs joined by any pair within
   the cut, to a tolerance on every column (rows exact) with Anderson mixing, the pull capped against
   each pack's own mean and each pack's fill its own, so a pack's net exchange stays nil. The joint
   solve also adds the long commutes (docs/zones.md 4): 1% of every zone's workers to jobs 50-150 km
   away, which the zone trips here leave out.

#### Access and station-to-station times

2. **Access per cell**: the 6 nearest stations by walk within the walk's 3 km bound (`walk_cutoff_m`, 4.3), found by
   scattering each station over the cells near it. With routes (T-275) each station's walk is
   searched once per position, every station once per worker on opening; an edit searches only
   its new or moved stations (timings: notes/T-275.md). **Bus corridors** (T-1464): a bus stop
   that is no station is never walked to straight. On automatic lines its stretch ends halfway to
   each neighboring stop, including a station stop. A cell within 500 m (`BUS_REACH_M`; 300 until T-3856, 600 until T-4224) of a
   stretch reaches that stop with a walk of its distance to the route plus 100 m (the mean walk
   along it to a street stop). A cell keeps its 6 stations and adds at most 2 such bus stops, the
   nearest, so a bus never hides a station.
3. **Access subzones**: the cells of one zone that share their nearest station, their nearest bus
   stop if any, and whose walk to it
   falls in the same 15-minute band (`band_min`, Anita, T-720; why: notes/T-720.md). Each carries
   its perceived walk to each of its stations, averaged over its cells as the mode choice weighs
   them (a logsum at its 0.10 scale: the walk's cost grows faster than its length, and the near
   cells carry most of the rail), used at both ends of a trip; each cell keeps its own cheapest
   walk too, for where the views draw rail (`walk_c`, T-1920, step 5). Cells with no station within 3 km
   are in no subzone: their commuters drive or walk. Access and subzones together are rebuilt on
   every edit (counts and timings: notes/T-720.md, notes/T-090.md).
4. **Station-to-station times**: one reverse strategy search per destination station over station
   nodes plus one node per stop per direction per line (T-069). On a circle line (T-798,
   `Network::line_wrap`) each direction's last node rides on to its first, costing the stand at
   the first stop, and nobody boards at the last: a rider rides through the first stop the short
   way around without changing; on a one-way loop (T-2981) run 1 has no train due anywhere (its span is
   0), so the long way around is the only ride. **At each station riders take whichever of its
   useful lines gets them to their stop first, or the first train that comes** (Anita 2026-11-22,
   T-4041: "evenly distribute the passengers by when they arrive", then "some people would probably
   just take the first train that comes ... take us like 75% of the way"): a rider turns up at a
   random time, each line's wait is uniform over its headway (in plain minutes, T-585, times the
   station's wait weight) and independent of the other lines'. The useful lines are those that can
   be first: cost from boarding under cut, the least of every line's cost plus its headway (the
   latest anyone gets there). `FIRST_ARRIVAL_SHARE` (0.75) of the riders board the line whose wait
   plus cost from boarding is least; the rest board the first departure that can still get them
   there by cut, so their share of a slow line fades to nothing as it nears cut. The station's
   cost is the two groups' expected arrival, weighed, plus the change's fixed cost
   (`search::pool_cost`, integrated on two Gauss points a stretch: exactly up to three lines that
   can be first, nearly for more, T-4054; it can rise when a slow line joins), and each line's
   share of the riders is the two groups' chances weighed. One line costs half its headway, as
   before; two lines every 10 minutes with the same ride, from platforms of their own or with
   different stops, wait a third of the headway, not a quarter (they are not spread evenly; on one
   track and stops, below, a quarter); the same ride every 10 and every 5 splits a quarter and three
   quarters; Newark to Trenton (41.2 minutes every 22.6 against 31.2 every 35.9) goes 52% express;
   an express every 40 against a local every 10 that is 25 minutes slower: the local 41%.
   **Lines on one track and stops are one service** (Anita 2026-11-22, T-4050: "lines like the 4
   and 5 trains that are on the same track and same stops, no passing rails ... assumed as evenly
   spaced. but the 4 and 6 should be independent"). Departures of two or more lines whose trains
   leave one platform (station and platform position) for one platform at the next stop, rides
   within 0.5 minutes (`EVEN_RIDE_MIN`, the track side's one pattern), neither a bus nor a ferry
   (`Graph::rn_even`), share that track with no stop between to pass at, and the timetable spaces
   such lines evenly ([track-and-service.md](track-and-service.md) "Spaced from other lines"). Where
   their riders get off at the same stop after the same number of stops (`Search::alight`), they
   are one line in the pool (`Search::merge_even`). From the cheapest, each next line's trains come
   between the service's so far, and a rider takes one unless the service's next train comes soon
   enough to make up what it costs more (Anita 2026-11-27, T-4250): that gap is taken as spread
   evenly from half the combined headway to the service's headway minus that, times the wait
   weight (for a planned wait between cities, centred where taking the line's trains as they come
   costs what the service so far does). So a line dearer (a fare, crowding) by up to half the
   combined headway keeps its trains-an-hour share, from the service's headway minus that it gets
   none, and its share fades in a straight line between; riders pay the extra or the gap,
   whichever is less, so the pool's cost rises smoothly and never above taking every train or none
   of the dearer line's. **Its wait is from the real gaps** (Anita 2026-11-27, T-4514): two or more
   lines that join wait as riders turning up at random against their combined departures there do,
   the sum of the squared gaps over twice their sum, not as if evenly spaced. In the pool the
   service runs as if its trains an hour were divided by the factor n x (sum of squared gaps) /
   (sum of gaps)², 1 where evenly spaced (`Graph::rn_gap` from `Network::gap_f`, the largest of
   its joined lines'); riders still split by the trains it runs. The clock worker works the factor
   out per period (`track::span::gaps`): runs leaving one station node for one at the next stop,
   rides within 30 s of the shortest (`SAME_RIDE_S`), of two or more lines, each laid out from its
   weekday departure nearest the period's middle and that departure's headway, or from its real
   departures where one of its trains is moved there (the player's, the 90 s gap's and auto-space's,
   [track-and-service.md](track-and-service.md) 6.3 "Moved trains"); over one headway, round, where
   they all run at one, else over the period; sent to hundredths. So two lines every 10 minutes
   evenly spaced wait 2.5 minutes, 2 and 8 minutes apart 3.4; every 20, 2 and 18 apart, 8.2 (not
   5); every 10 and every 5 at their best 1.9 (not 1.67), split a third and two thirds; of two
   every 10 evenly spaced, one dearer by 5 minutes keeps a quarter of the riders, by 7.5 none. A
   shared stretch's wait that moved by more than 5 s (`MOVE_S`) since the network demand last got
   calculates trips (`TrackApi::dirty_demand_lines`: a row's Offset, a moved train, a re-spacing,
   which move no run time or rate); less does not. A line skipping a stop has another next stop and stays
   independent (the 4 beside the 6), as do lines at platforms of their own, and coupled lines whose
   riders get off elsewhere (bound past the split, each branch's riders board their own as above).
   **The lies** (DECISIONS 2026-11-27): riders turn up at random through the period (on long
   headways real riders time their arrival; the planned first wait keeps its cap), on a weekday,
   against each line's pattern at the period's middle (a bunched half hour in an even rest counts as
   its period's share), the timetable's gaps (not trains held on the map), and the service's largest
   factor whichever of its lines join; on a timetable the gap behind a
   dearer line's train comes in steps of the combined headway, not spread evenly (two lines every
   10 minutes: always 5, so all of the dearer one's riders really leave it at once, 5 minutes
   dearer); riders past the split wait for their own line at their own station (no change onto the
   line right behind their train, below).
   **The service span** (T-842, Anita 2026-10-21: "demand should know the schedule, roughly").
   Riders differ in how long they would wait for the next train rather than go another way: the
   tolerance is spread log-uniformly from 30 minutes to 6 hours (half of riders take up to 1.7 h;
   `track::span::TOL_MIN_S`, `TOL_MAX_S`). For each line, direction, stop and period the clock
   worker works out `phi`, the share of the period's riders (arriving by the boarding account's
   shape, at the line's local time) whose wait for the next departure in a steady day is within
   their tolerance, rounded to hundredths (`TrackApi.line_span`, worked out again only when a
   line's departure pattern or stop times change). It is 1 wherever a train is never more than
   30 minutes away, and the snapshot carries it only for lines where it is not
   (`SnapshotLine.span`; `DemandApi.set_span`, every population alike, riders between cities
   too). Boarding a route node with `phi` below 1 costs -ln(`phi`) / 0.10 perceived minutes more
   (`Graph::rn_span`, added with the wait for full trains: 0.9 adds 1.1, 0.5 adds 6.9, 0.1 adds 23,
   0.01 adds 46), the logit's own form for an option open to that share of riders; a stop whose
   `phi` rounds to 0 has no departures in the search. The same numbers carry marks beside the share
   (`track::span::stop_span`, kept through demand's clamp to 0..1): -1 marks a stop the run passes on
   the other track from a one-track station's platform (T-3332): no boarding, alighting or walking
   change there, the ride carrying on through it. A stop the player keeps to disembarking only
   (T-4013, `LineData::only`) is -2: no boarding edge and no departures (`rn_tph` 0), alighting and
   walking on as usual. One kept to boarding only is 2 plus its share: boarding as usual, no
   alighting edge and no walk on from its route node, so nobody gets off there by train or on foot.
   Both hold on both runs, at the listed stop's place in each run (run 1's stops in its travel
   order), whichever platform the run stops at; trains stop and dwell there as anywhere. A period whose `phi` changed is solved again
   like one whose trains an hour did (T-124), and the cache key (T-328) includes it. The wait
   inside service stays half the period's headway.
   **Boarding a bus** costs what boarding a train does (T-3856; from T-1576 to then a bus boarding cost 6, later 4,
   perceived minutes). A bus line (`Network::bus_line`: a vehicle under a tram section, as every bus size is, T-5565, or a bus-only stop, a BRT line too)
   differs in its crowding (`BUS_CROWD_START`), in counting each minute aboard `BUS_RIDE_WEIGHT` (1.1) times, and in
   a headway of at least twice `BUS_MIN_WAIT_MIN` (2 minutes) in `build_graph`, so its wait is at least 2 minutes and
   its share of a stop's boardings is worked from that headway (T-4224); its real minutes and room are unchanged.
   **Ferries** (T-2195, design notes/T-2177.md 3.6): a ferry line is a line like any other in the
   snapshot (`SnapshotLine.ferry`), its stops its ports, which are stations: walked to as any station
   (a landing the pack's walk grid calls water starts its walks from the nearest land pixels, as any
   station does, step 2), joined to stations near them in complexes, its hop times the boats' run
   with their acceleration. A boat is 2 cars (`BOAT_DEMAND_CARS`; 88 seats, 320 rated, 480 at crush,
   the track sim's `BOAT_CRUSH`), so it is no bus line and is crowded as a train. Its route nodes
   charge the Ferry multiplier (`Fares.ferry`) as a high-speed line's charge theirs. The ferry fans
   (T-2196, [demand-mode.md](demand-mode.md) "Ferry fans") compose their costs from these tables
   through the ports, with no search of their own; the everyday layer and the commute are told
   which lines are ferries (`EverydayApi.set_ferry`, `DemandApi.set_ferry`, `DemandNetwork.ferry`).
   A change of trains costs a fixed 2 perceived minutes (`transfer_min`, Anita, T-717), its wait
   and the walk between the two platforms' centres (below); the first boarding pays neither the
   fixed cost nor a platform walk. A line joins only if it can be first (its cost from boarding
   is under every joined line's plus that line's whole headway); wrong branches add nothing. A line
   offered after its station has left the search's queue joins too (`Search::late_fix`, T-4041; a
   change node takes no late line, T-4054): riders who came straight in off that line get a change node that
   bars it, the settle order is made again so every node comes after the nodes it sends riders to,
   and a late line whose riders would come back round to the station is left out. Lines are offered to a station cheapest
   first by their cost from boarding, which includes the extra wait where full trains leave riders
   behind (step 7): a full train is weighed after the lines that beat it, never kept ahead of them
   (T-552). **The lie** (T-4041): a late line lowers its station's cost, but not the costs of the
   nodes settled before it (those keep a slightly higher cost); riders who came off a line into a
   station where it joined late are barred it, as at any change, though some would rather have
   stayed on; riders changing trains never take a line offered after their change node left the
   queue (a slower line that could still come first; T-4054, Anita 11-23); and lines being independent, a frequent line to a junction is sometimes taken to
   change there, its train not timed with the other line's. **A rider
   never changes onto the line they left towards the stop they came from** (Anita, T-575), **nor
   towards the one their train goes on to**, **nor onto any line towards the stop they came from,
   nor onto a line that ran one evenly spaced service with theirs on the stop they just rode**
   (`Graph::rn_even`, above: its train is right behind theirs; T-4064, Anita 2026-11-23: "makes
   more sense to just wait for a train that they can take all the way"), so riders bound past a
   split wait for their own branch where they start: where full trains leave riders behind they wait at
   their station, and the trip explorer shows that wait in the boarding, rather than ride the
   other way to board upstream. Where the line passes the station again (a lollipop's junction, a
   line turning back at a stop it passed before) its departures towards other stops are open, at
   the cost of any change (T-1268, Anita 2026-10-25): off a lollipop's loop a rider changes at the
   junction onto the line on round the other side, or back down the trunk where the line ends at
   the junction. **After a walk to another stop of the line they left** (within 300 m, or in the
   same complex) a rider boards it only away from where they rode: not towards the stop they
   walked from or any stop behind it along their ride (a circle's the nearer way around), either
   way otherwise (T-3295, 2026-11-12). Across the bend of a line that loops back near itself they
   walk over and ride on, or back around the bend from the far side, where that beats riding
   round; a walk to the next stop or the last one never rides the line back. A station whose
   strategy boards a departure barred to some arrival has a change node for those arrivals (one
   per line and the barred departures' next stops, at most two, else the whole line, and the T-4064 bars, `Bar`), with its own strategy over the
   departures left; one with no other departure has none, and the alighting there leads nowhere
   for this destination. A rider may still ride out on one line and back on another (another line
   from the stop upstream, or one parallel to the full line), as any change is allowed. A rider leaving
   a train may walk to another station within 300 m straight line and board there (walk at its
   weight). **A trip may start with the same walk** (T-3718, Anita 2026-11-18), so the way home
   mirrors the way out: from its station to another within 300 m or of its complex, station
   position to position at a walking transfer's cost, then to the platform of the train taken, no
   change minutes or transfer fare. It is an origin-only step after each destination's search
   (`Search::start_walks`, `DestStrategy::start`): where the walk plus the other station's boarding
   pool beats the trip's own station, the route cost, real minutes, fare km and trip explorer read
   the other station's plus the walk, and the assignment puts the riders there before loading
   (`Strategy::fold_start`; the entry stays at the trip's station). No walk follows another, nobody
   changing trains takes it, and a walk to the destination itself is no rail trip.
   **A boarding rides at least one stop** (T-1055, T-200): a route node is offered to its
   station at the cost of riding on to the next stop, even where riders already on board do
   better to leave there, and the loading, the fare's km and the trip explorer send its boarders
   along that ride. So boarding only to walk to another station or platform, or to alight again,
   is never a strategy, and every rail trip rides a train.
   Snapshot stations within 100 m of each other are one demand station (side-by-side platforms of
   two lines; never two neighbours on one line). **Bus stops along a line** (T-4094, `busmerge.rs`): a line's
   consecutive bus-only places (no BRT, tram or train station there) served by the same lines are one more
   demand station while all of them are within 500 m of each other (`MERGE_M`, T-4158, Anita), the lines visiting it once; lines are taken
   in order and a run starts only at a place no earlier run took, so a crossing line's place stays apart, and no
   line is left with one stop. A run's ride time goes half to the hop before and half to the hop after; a
   group's platforms are at its centre (its lines share its stops), and walks to change at a group are measured
   between the real stops. Only demand sees it: every figure
   read out (boardings, alightings, transfers, purposes, a stop's riders, the trip explorer's stops) is split
   back over the real stops, by each stop's catchment (the population and jobs of the cells nearest it, at
   least a quarter of the run's mean), and the loads inside a run move with the split boardings and alightings.
   A change between two stations (`Fold::out_pairs`: the transfer bubbles, platform crowds and complex
   transfers) is read out where the two runs come nearest, as the walk was measured: a change between two lines
   of one group at the stops they share, by the stops' catchment; a walk from a group at its stop nearest the
   other station (T-4718).
   **Station complexes are transfer points** (T-161):
   the clock worker sends each constructed station's complex with the snapshot (the track model's rule,
   `Network::complexes`, over constructed stations only, with the player's links, T-197, the pairs the player separated, T-4048, and station buildings;
   `TrackApi::demand_stations`, T-3962; `DemandApi.set_complexes`), and
   a rider leaving a train at one may walk to any other demand station of the same complex however
   far, at the same cost as any walking transfer: from the platform left to the other station's
   position, x 1.3 detour at 1.2 m/s, weighted 1.39, then the boarding's usual wait and the
   change's fixed 2 minutes. **Walks between platforms** (T-717): a demand station keeps each
   stop's platform (its snapshot station's position, `Network::stop_x`), and a change there walks
   from the platform arrived at (or the station's position, after a walk from another station) to
   the platform of the train taken, at the same speed and weight. The search adds the expected
   walk over the departures taken there, by their shares, to the arrival's cost (`platform_walk`), and which lines join the pool does not depend on the
   platform arrived at; the trip explorer shows each route's own walk. A change across one
   platform walks nothing, platforms 80 m apart cost 2.0 perceived minutes, 120 m 3.0 and a linked
   pair 1 km apart 25, each with the fixed 2. **In a station building** (T-2220, T-2276) the fixed
   minutes count `upgrades::BUILDING_CHANGE` (0.5): the clock worker sets `upgrades::IN_BUILDING` in
   the snapshot upgrades of each building's members (game/buildings.ts, never saved), and a boarding
   at such a station pays 1 fixed minute (`Graph::change_f`; the first boarding's take-back alike;
   any transfer fare whole), and its waits count as in a waiting room (`wait_factor`, 0.8). Walks
   are whole: cut too, they made a building's effect hang on which platforms its outline took in.
   **Across an island platform** (T-3978, T-5166) a change between two route nodes carrying the
   same non-zero island id (`TrackApi::demand_islands`, `Network::rn_island`, `Graph::rn_island`)
   counts 0 fixed minutes instead of 2 (both inside and outside a station building), while keeping
   the real physical walking distance across or along the platform (`platform_walk_to`): the search
   subtracts the expected fixed-minute saving over the pooled departures by share (`platform_adj`,
   pushing island stations by their `island_margin` so Dijkstra stays monotonic) and the trip
   explorer shows each route's own. Snapshot stations whose route nodes share an island id merge
   into one demand station even past 100 m (`api::merge_stations`, T-5166: long overhanging
   platforms still change at one station with the real walk between their centres). The members stay separate demand stations joined by walk edges rather
   than one merged station: each keeps its own catchment and position, a long link is not a free
   teleport, and transfers stay counted platform to platform for the complex map (T-176). The
   trip explorer shows such a change as a walk between the two stations. The 100 m merge is single
   linkage, so a chain of platforms is one demand station (two stations the player kept apart, T-4048,
   `DemandApi::set_apart`, are never merged, not even through a third station near both, nor given the 300 m
   walk); complexes add the walks between members the 300 m walk does not give: members more than 300 m apart
   (long platforms end to end, a long chained complex the player builds, linked stations; the real New York
   save has none, notes/T-161.md), and a pair kept apart that a passage, a building or a third station joins
   into one complex again.
   Destination strategies and boarding frequencies
   are kept for loading. Each destination's search is independent, so only stations someone can
   end a rail trip at are searched towards (`egress_stations`: the walks of subzones with jobs, and
   the walks and rides of subzones with homes, where trips home end, T-3916): a population living
   near a few stations of an 875-station network searches towards those few. The tables are shared by the populations of a worker (`kernel::with_skims`, T-119):
   populations whose graphs are the same to the bit (a city's commutes and everyday layer; on the
   real save also New York and the regional market) search once per period and round. Each city
   converts station positions to its own frame, so cities can differ in the last bits and bring a
   graph each. A worker keeps two tables; when a third graph comes, the table with the fewest
   searched destinations gives way, and only to one with at least as many to search (a cheaper one
   is searched for that call alone), so the order populations are solved in does not change what
   is searched (T-405). That call-alone table is kept as a spare until the next caller: if it brings
   the same graph (a smaller zone's everyday layer right after its commutes) it carries on from it,
   any other caller drops it before searching, so it never sits beside a new table (T-4123). The
   worker solves each zone's everyday layer right after its commutes for this (`solveOrder`, T-4057). It drops every
   table after each period's round, on every solve path: a crowding round prices a new graph, so no table of the round
   before serves the next (T-4433; New York's is about 40 MB). A table is stations² costs and stations² real minutes (u16, as metres walked at walking's pace, T-1059, T-2265) plus, per searched destination, each node's next
   node and the settle order (u16 ids below 65,535 nodes, change nodes included), one bit per
   boarding route node for the departures accepted there, each change node's station and a bit per
   boarding edge of that station for the departures it accepts: about 4 bytes a node and 10 a
   change node (T-398, T-581; sizes in notes/T-581.md); and for the stations and change nodes
   accepting more than one departure, each departure's share (`Shares`, T-4041), and for the
   stations whose inter-city start boards otherwise, its departures and shares at the planned waits
   (`EntryDeps`) and its start cost (`Skims::entry`). Only a market reads those two, so a cached table
   leaves them out while no market (`IntercityApi`) is live on the thread, as on a phone: a third of
   Tokyo's night table (T-3160). Station, node and offset lists are u16 where every value fits, and a table keeps
   no expected waits (only a search's own walk and the trip explorer read them; the explorer
   searches its destination again): the real New York save's table is 48 MB, not 62 (T-4179). The search's queue pops by cost, then id; a lower cost for a node already
   queued adds a copy, and the stale copy is skipped when it pops (T-1647).
   **Leaf stations stay out of the queue** (T-2652, design notes/T-2642.md). A station is a leaf
   when its departures are all one line's, no walk comes in or goes out, and every arrival there
   is barred that line's every departure there (a stop in the middle or at the end of one line
   alone; 81% of Japan's stations, 77% of North America's). In a search only its own route nodes'
   offers reach it and nothing is reached from it, and its route nodes are reached only by riding
   on. So the route nodes at leaves are settled along the line as the stop after them is, a run of
   them going through the queue only at its two ends (its first, reached from a station that is no
   leaf, and its last, so the node riding into the run is reached when the queue would reach it);
   and once the queue is empty each leaf's strategy is joined from its departures' offers in the
   order the queue would have brought them (by cost, then the id that would have popped), stopping
   where the queue would have settled the station. The destination is no leaf in its own search.
   Every strategy is the same to the bit as through the queue, so every figure is; the settle
   order holds the same nodes, every node after its next. `kernel::set_plain_search` (native
   only) turns it off for a thread's searches.

#### Mode choice per subzone pair

5. **Mode choice per subzone pair.** The access logit factorises: each origin subzone gets one row
   over all stations, the logsum of its access options followed by every station-to-station cost
   (at most 6 options x stations multiply-adds); each pair then multiplies that row into its
   destination's egress weights, up to 6 multiply-adds, one ln and one logit per pair. Pairs whose
   two walks together pass `pair_walk_max` (80 perceived minutes, 4.3) are skipped without being
   visited: each zone's destinations are kept cheapest walk first, and the destination zones by
   their cheapest walk, so an origin stops at the first that is too far. Zone pairs carrying under
   1 person a day (`COMMUTE_CHUNK_DAY`, the number to tune, T-921: that day's share in the period's trips; at least
   0.1 trips, `COMMUTE_CHUNK`, and 1 trip in a zone opened coarse, T-1222) are dealt their trips in chunks (T-874, as the market's, T-780): per origin zone and block of
   8 x 8 destination zones, the block's small pairs in zone order are sampled by trips from a
   start fixed by the zone and block, each pair drawn carrying its draws' trips and the rest
   skipped. Each block's trips stay exact and the deal depends on trips alone, never on rail's
   costs, so crowding rounds and timetable changes deal the same pairs and an edit re-deals only
   the blocks whose zones' trips it changed. `?perfOff=chunks` solves every pair. The pair bound
   keeps the pair count near what a 2.5 km walk edge gave (counts: notes/T-090.md). What a pair
   reads about its destination is packed in visiting order, its egress list padded to 6 with
   weight-0 entries. An origin first lists its pairs within the bound, zone by zone, then takes
   them eight at a time in SIMD lanes (`lanes.rs`, T-036: wasm SIMD in the browser, SSE2
   natively), logsum, drive, logit and the spread of each pair's rail trips onto its egress
   stations in one pass. Each lane does the scalar expressions in their order, a pad adds exactly
   0, and every sum keeps the pairs' order, so the results are those of one pair at a time to the
   bit (the trip explorer's `pair_choice` computes one pair alone). Rail trips go back onto access
   stations once per origin subzone and are kept by station pair (over the stations in the city's
   access lists only, since no other station starts or ends a commute: a city a few stations reach
   keeps a few rows, not the whole network's, T-398), and by subzone and access
   station at each end for the demand views (T-084, notes/T-078.md). The views ask for them on
   demand, never pushed: commuters by mode per cell (`cellModes`), a station's catchment and far
   end (`stationRiders`, with the home riders split into those who walked and those who rode to
   it, commutes only: everyday trips and the regional layer are not split, T-374), and where the commuters living or working in any set of cells go, every
   mode (`flows`, T-098 for the bubbles: the gravity's zone trips from the selection, rail along
   the kept station pairs, walk and drive the rest; totals exact and equal to `cellModes`, far
   rail by place blurred like `stationRiders`; the far cells holding the last 1% left out as a cut
   total; notes/T-098.md). A far subzone's rail goes to its cells the selection's own trips reach
   (T-1920, `far_reach`): the far cell's cheapest walk to a station (`Subzones::walk_c`; a home
   end's cheapest ride where the two zones are far enough apart for one) and the selection's
   cheapest end together within `pair_walk_max`, as the trip explorer's two cells have it; a
   subzone with none of its cells in reach keeps its rail on all of them by weight, so each far
   subzone's rail stays within it; the walking rule is not applied here. `cellModes` and
   `stationRiders` deal a subzone's rail over all its cells by weight. A selection's everyday
   purposes (`EverydayApi::selection_sparse_day`) visit only the selection's destination samples
   (a purpose's samples laid out by the selected end are read by range, the others scanned for
   selected cells before any is weighed) and answer only the far cells they reach; the main
   thread adds the workers' answers up over those cells (`workers/selectionMerge.ts`; T-285,
   timings in notes/demand-kernel-history.md).
   **Anita's walking rule** (T-1059, in real minutes since T-2265, `Params::walk_rule`): within
   `WALK_REACH_KM` a station pair is no rail option for a trip when the way to its first station,
   the strategy's real minutes between stations and the walk from its last together take longer
   than walking between the trip's ends. All in metres walked at walking's pace
   (`Params::walk_eq_m`, 76.9 m a minute): an access entry's mean distance (a drive's real
   minutes), the strategy's expected real minutes (`Skims::walk`, u16 station to station, worked
   out from each destination's strategy as it is searched, `walk_column`: the expected wait for the
   first useful train at each boarding, the rides, a walk to another station from the platform
   left, and at a change the walk to the first train's platform at the change's pace, by the
   departures' shares; no crowding, fare, left-behind wait or fixed change minutes), and for the trip the
   distance its walk uses (commutes: between the subzones' centres; everyday: the pair's mean),
   times the pack's walk factor over water. The refused pairs leave the logsum, so rail costs
   more there, and a trip with none left has no rail (`WALK_FURTHER`: the trip explorer says
   walking is quicker, with the quickest pair's real minutes from head slot 44). A trip with no
   refused pair keeps its whole share, and so does one whose refused pairs carry at most 1% of its
   station-pair weight (`WALK_SLIVER`, T-2307: under about 0.1 perceived minutes of rail; New
   York's rail figures move by 1 in 70,000). The commutes keep their lanes: each origin knows the
   most its trips can take before their last station (its way to a station and the most its
   station takes on to any destination, `Skims::walk_max`), and a lane whose distance is past that
   and its destination's longest egress walk, or past walking's reach, is taken as before. The rest
   test each egress entry against the origin's real minutes to its station from every access entry
   (`till`, a row per station filled when a lane first reaches it), eight entries at a time, a
   longer row passed whole where its most passes (T-2324). Only the refused pairs' weights are
   read (from `till_er`, filled the same way per band), and none where the egress entries with a
   refused pair carry at most `WALK_SLIVER` of the lane's weight; the lane's logsum is scaled by
   the share kept, loaded as usual and the refused pairs taken off again, or, where most are
   refused, the kept pairs loaded alone (f32 would lose too much in the taking off). The everyday
   pass looks each pair's station pairs up once into a bit each for its three passes, the bits
   first with no branch per pair and the sums only where one is refused; the pair choice
   (`walk_kept`) and the trip explorer skip the refused pairs in their own loops. Long trips
   between cities and the everyday outings across a zone line do not apply it.

#### Loading and crowding

6. **Loading**: each destination's strategy is walked from farthest settled nodes towards it.
   Station flow (and a change node's) splits by the accepted departures' shares (T-4041), retaining each line's individual segment
   loads and boarding/alighting counts (T-069). Transfers are counted beside the loads (T-176,
   "Transfers" below).
7. **Crowding**: a penalty per segment from the loads, then the pass again, averaging the loads
   (method of successive averages), for the rounds below. Each round costs as much as the first pass. The riders projects worked
   this out; read memory `reference_transit_crowding_assignment.md` (in
   `~/.claude/projects/c--Users-anita-projects-maps/memory/`) first: the penalty never saturates,
   and averaging is what stops it ringing. It is 1 + 2x(1+x)/2, x from the larger of the seats and
   **70% of the rated load** (112 a car) to the rated load (160, 100%), running on past it to
   crush (240, 150%; T-2186): 3 at 100%, 5.4 at 120%, 10.8 at 150% (Anita, T-710: riders mind
   crowding only near full; `crowd_start`, `Network::line_rated`). A bus is minded from 85% of its rated
   load (about 40 aboard a Standard bus, `BUS_CROWD_START`, T-2922) over the same 30% of it a train's penalty rises across. **At most three rounds**
   (T-022; one round leaves the segment that takes the overflow at its worst, notes/T-022.md).
   After them the riders are held to the trains' room (below). **Each period stops early once settled**
   (T-434, `kernel::settled`): a round is skipped when the round before moved the period's summed
   segment loads (every population's, rider weighted: the sum of the changes over the sum of the
   loads) by under 1%. The first crowding round always runs (notes/T-434.md). A round in which no segment is over its seats has the
   free-flow estimate's factors (all one), so it would solve the same pass again: it is skipped,
   with exactly the same result (T-119). A skipped round still counts as a round, so every period
   reports the same round numbers.

   **Riders left behind** (T-188, `kernel::left_behind`, `round_costs`). Each round also prices
   the wait for full trains. From the same frozen loads (every population's segment loads,
   boardings and alightings per route node; the worker sends all three), each direction of each
   line runs the boarding account's rule (docs/track-and-service.md 6.6) on the period's own
   trains: an even headway at the period's frequency, riders arriving at each stop by the
   account's shape for the period (fastest mid-period, the busiest hour at the busiest-hour
   factor), each train letting off the stop's alighting share and taking riders up to crush (240
   a car, 150% of rated; a Standard bus 7/24 of a car, 70; a boat two cars, 480), the
   rest waiting a headway more for the next train of the same line and direction. A queue left
   at the period's end clears at the trains' average spare room. The rider-minutes waited
   beyond the first train, over the stop's boardings, are that boarding's average extra wait
   (capped at 60 minutes, `LEFT_WAIT_CAP_MIN`, for a line whose queue never clears), added to
   the line's cost at that boarding in plain minutes, as any wait (T-585), in the strategy search,
   so riders spread to other lines, other stations or the car. The free-flow estimate has none.
   It runs inside the solve, never read back from the clock worker's account: the same rule on
   the same trains, except that demand uses even headways, each period stands alone (no queue
   carried in from the period before) and nobody goes another way (the account's T-1067). Per period, not per hour; weekdays only, the weekend keeping
   the weekday's waits with its route and mode choices (4.2). Why, and the effect on the real New
   York save: notes/T-188.md.

   **The trains' room, as a queue** (Anita, T-1070, T-1255; `kernel::capacity_fit`,
   `cap_with_external`). The averaging keeps a share of the free-flow pass (a quarter after three
   rounds), so the rounds alone leave an overloaded line far over what its trains carry, whatever
   the wait or the crowding curve (notes/T-1070.md). So once a period's last round is in, its
   final loads (every population's, as the rounds read them) are held to the riders who would wait
   for a train with room no longer than 30 minutes (`WAIT_FOR_ROOM_S`, track/boarding.rs).
   Riders come to each platform by the boarding account's shape over the period: the free-flow
   pass's boardings there (those who would ride if the trains had room), at least the rounds'
   (the worker keeps each population's free-flow boardings and sends both, `come`, as a fourth
   block of `total`). Each direction of each line runs its period's trains at an even headway (as
   `left_behind`); a train lets off the stop's share and takes whoever waits up to its crush
   load, the riders aboard keeping their places. A rider joins the platform only while the queue
   is within this train's room and that of every train due in the next 30 minutes, each with the
   same room; the rest go another way. A stop keeps its rounds' boardings up to those the queue
   took; the rest go by car or on foot, each as the trip's other riders do (the walk takes its
   share back, `walk_lost`). Every train can so leave full all period, the busiest hour up to the
   busiest-hour factor times crush in the mean (`load_of_crush` above 100%). Each
   population scales its own figures (`cap_loads`): the segment loads, boardings, alightings and
   transfers by route node; a station's entries by those turned away at their first train there;
   riders turned away at a change off every entry alike; the rail trips by place by the entries
   kept at the end they set out from (commutes: to work from the home end, home from the work
   end, by the period's shares; everyday trips per pair; the market's figures by its share kept
   overall). Their rides on the trains before a refused change stay counted. The weekend reads
   the capped weekday. A line within its room is left exactly as the rounds left it. Fares and
   the money read these loads, so income is the riders who fit. The trip explorer's shares do not
   apply it. The hold and `left_behind` count a line's room from its timetable's vehicles an hour
   (`Network::line_tph`), never a bus's wait floor (T-5901). The boarding account's arrivals are each
   stop's boardings before the hold (the riders this line's own full trains turned away, past those
   who ride).
