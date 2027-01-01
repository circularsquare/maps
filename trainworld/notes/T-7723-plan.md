# T-7723 plan: hills slow local drives (2027-01-01, nothing built)

**Worth doing, but only inside a pack run that happens anyway.** It barely touches the big cities and changes a lot in the Himalaya, Colombia
and southwest China. Rule: (a), the slope at the two ends, as tried. The gap between flat ends isn't worth closing. No commute solve.
It also slows buses in the hills (Anita's yes, 01-01).
Scripts and tables: `artifacts/trainworld/scratch/t7723b/` (`fit.txt`, `short.txt`, `gap.txt`, `ctry.txt`, `rich.txt`, `names.txt`; `extract.py`
then `sample.py` make the two big sample files again in 4 minutes).

## Settled by world data, 01-01 (this section wins)
- **Anita's yes, 01-01, and the strength: half of what was tried.** Her words: "we can make a slight change to this yeah. not super aggressive". The divisor is **30**, not 15:
  1 + max(slope - 3, 0) / 30, mean of the two ends. Same rule, same flat highway cells, same first and last 2 km. Parts 1 and 2 below were measured at /15; the figures at /30 are
  in "The milder factor". It goes with the bus update, buses included, and its data is the last of the data passes.
- **The two sim landings are apart, not in one release.** Anita asked on 12-31 for all bus changes at once, in one bus update, so people's buses are touched only once. The bus half goes into it, with T-8595, T-8317 and T-8318 to T-8320.
- **The demand half stands alone**: it changes the car's minutes (and rides to stations), reads the packs' new array, and touches no file under track/ or clockGround.ts. Its test that the bus and car figures agree (streets/tests.rs) is for flat ground until the bus half lands.
- **Meanwhile, a known effect**: on steep main roads a bus is quicker than a car (Shimla to Solan about 10%, stops aside), so bus lines there draw too many riders until the bus update. Few lines, all in steep country. If the bus update is close behind, landing both together is better.
- T-8246 doesn't share the light pass.

## For Anita
Driving in steep country is too fast in the game, so trains there get too few riders. Shimla to Solan takes 44 minutes by car in the game and about
105 in real life. The rule: the steeper the ground around the two ends of a drive, the slower its main roads and highways. Ground with a big highway
counts as flat, and the first and last 2 km stay as they are.

| Drive | Now | After | Real |
|---|---|---|---|
| Shimla - Solan | 44 min | 60 | 105 |
| Darjeeling - Kurseong | 45 | 66 | 74 |
| Thimphu - Paro | 46 | 61 | 78 |
| Cusco - Pisac | 41 | 56 | 55 |
| Urubamba - Ollantaytambo | 27 | 39 | 33 |
| Dali - Weishan | 62 | 63 | 85 (bus) |
| Innsbruck - Hall, Nagano - Suzaka | 17, 16 | the same | not looked up |

Trains gain most in Nepal, Bhutan, the Indian Himalaya, Colombia, Peru, Guatemala and southwest China. Hong Kong, Chongqing, San Francisco and Pittsburgh barely
change. Still off: Himalayan drives stay too fast (a typical one takes about 55% of its real time, 36% today).

## The milder factor (/30, 01-01; this section wins over the figures in Parts 1 and 2)
Scripts: `artifacts/trainworld/scratch/t7723c/` (pairs_mild.py, mild.py, mild.txt). Game / real, median, then the typical miss (natural log):

| Pairs | n | Today | /15 | /20 | **/30** |
|---|---|---|---|---|---|
| Published, hills | 36 | 0.52, 0.65 | 0.76, 0.31 | 0.70, 0.36 | **0.62, 0.48** |
| of them Peru | 10 | 0.71, 0.34 | 1.11, 0.27 | 1.01, 0.20 | **0.90, 0.18** |
| Published, flat | 21 | 0.77, 0.32 | same | same | same |
| OSRM, all (flat = 1) | 82 | 0.91, 0.24 | 1.04, 0.17 | 1.00, 0.17 | **0.98, 0.18** |
| OSRM, slope 16+ | 17 | 0.65, 0.43 | 1.18, 0.48 | 1.05, 0.47 | **0.92, 0.62** |
| Swiss hill buses (lowland = 1) | 11 | 0.91, 0.16 | 1.39, 0.33 | 1.33, 0.28 | **1.17, 0.17** |

/30 fits Peru, Switzerland and the gentler hills as well as or better than /15, and no published valley drive comes out much too slow. It gives up half the gain in the Himalaya.

**What /30 does** (the same 1.58M sampled commutes; /15 run again gives Part 2's figures exactly). Riders over 5% for 501M people (680M at /15), over 20% for 159M (319M);
drives over 20% for 107M (249M); world mean +1.6% riders on commutes of 5-60 km. 573 zones over 5%, 116 over 20%. Mean riders: Nepal +18%, Guatemala and Peru +10, Colombia +7,
Austria +3, China, Italy, Switzerland, Pakistan and Indonesia +2, Japan and Korea +1, US 0. The most: Purchaudi, Nepal +61%, Karub, China +56%, Darjeeling +54%. Shimla's zone +47%
(drive +36%), Thimphu +48%, Cusco +27%, La Paz +12%, Medellin +9%, Kathmandu, Innsbruck +7%, Bogota, Nagasaki +3%, Nagano +1%; Hong Kong, Chongqing, San Francisco, Pittsburgh 0.
Trento's drives +13% (+26% at /15), Bolzano +12%, Sondrio +37%.
## Part 1: three rules on the same pairs
158 pairs from notes/T-7723.md, no new ones. All three slow main roads and highways, never the 2 km of local streets, with highway cells (GRIP4 tp1 >= 25) flat.
(a) mean slope of the 3 x 3 cells round each end, 1 + max(s - 3, 0) / 15. (b) the same on the mean slope along the straight line. (c) market_drives.py's
own factor, cell by cell along that line, 1 + max(s - 3, 0) / 6. Game / real, median, then the typical miss (natural log).

| Pairs | n | Today | (a) ends | (b) line | (c) long trips' factor |
|---|---|---|---|---|---|
| Published, hills | 36 | 0.52, 0.65 | 0.76, 0.31 | 0.77, 0.32 | 1.29, 0.26 |
| of them Himalaya | 15 | 0.36, 1.01 | 0.70, 0.36 | 0.72, 0.33 | 1.24, 0.22 |
| Andes | 12 | 0.68, 0.38 | 1.08, 0.19 | 1.01, 0.19 | 1.58, 0.46 |
| China | 9 | 0.63, 0.46 | 0.76, 0.27 | 0.72, 0.32 | 1.12, 0.22 |
| Published, flat | 21 | 0.77, 0.32 | same | same | same |
| OSRM, all (flat = 1) | 82 | 0.91, 0.24 | 1.04, 0.17 | 1.05, 0.18 | 1.19, 0.27 |
| OSRM, slope 16+ | 17 | 0.65, 0.43 | 1.18, 0.48 | 1.21, 0.44 | 2.10, 0.74 |
| Swiss hill buses (lowland = 1) | 11 | 0.91, 0.16 | 1.39, 0.33 | 1.50, 0.40 | 2.37, 0.86 |

- **(a) and (b) tie.** Riders differ by 1.3 points a trip on average. (a) needs one byte a zone, (b) one a pair.
- **(c) doesn't fit nearly as well.** It is best in the Himalaya and China, but makes steep drives about twice OSRM's and hill Switzerland 2.4 times its
  lowland level. Long trips can carry /6 because their path goes round steep cells and their level was fitted with it. The two rules keep the same shape, threshold
  (3 degrees) and highway exemption; only the divisor differs. In Peru (c) does match the flat level best (1.10 of it, against 0.75).
- The straight line is a fair stand-in for the road: slope along it and along OSRM's route agree (correlation 0.98).

**Could it go into `drive_near` and `drive_far`, with no sim change?** Technically, no cleanly. They hold road length. Matching the car's cost makes Shimla - Solan
an 87 km road driven in 65 minutes (now 50 km; the real drive is 105 min), and the trip explorer would show that. Buses don't read them, so a hill bus would
run at flat speed beside a slow car. Drives across a zone line read market-drives.bin, whose km the long trips pay for. Refused.

**The gap between flat ends** (ends under 5% slower, way at least 15% slower; commutes of 5-60 km, 40 homes x 8 trips in each of 4,950 zone packs, neighbours
included, weighted by jobs and each pack's own distance curve):
- 43M people's worth of such commutes, 15M once their share of all commutes is counted, against 700M and 237M where (a) acts. China 13.6M, India 4.5M, Indonesia 2.1M,
  US 1.7M, Philippines 1.2M, Mexico, Japan and Korea about 1M each. 13M of the 43M cross a zone line.
- The drive there isn't clearly wrong. Four measured pairs qualify: Dali-Eryuan (game 76, real 80; the line rule gives 97), Sylva-Bryson City (27, 25),
  Thusis-Splugen (26, bus 29), Shimosuwa-Sakaki (45, 76, mostly a road 20 km longer than the game's).
- The line rule doesn't mend the pairs that raised the question: Dali-Midu 57 -> 61 (real 90), Dali-Binchuan 58 -> 62 (real 150). Their way is mostly basin floor
  (mean slope 4.2-4.4); Binchuan's fault is road length (59 km, published 110). **Close the question.**
## Part 2: what it does
Same sample. Riders: a line taking a quarter of these commutes today. Drives to stations slow too and aren't counted, so gains are a little high.

People whose 5-60 km commutes change: riders over 5% for 680M, over 20% for 319M; drives over 5% for 611M, over 20% for 249M. World mean +3.2% riders on these commutes.
By whole zones: 971 packs (938M) over 5%, 288 (274M) over 20%; 2,085 change by over half a percent.

| Country | Riders +20%, M people | +5% | Drives +20% | Mean drive | Mean riders |
|---|---|---|---|---|---|
| China | 101 | 184 | 79 | +3% | +4% |
| India | 30 | 53 | 26 | +1% | +2% |
| Colombia | 13 | 21 | 9 | +10% | +13% |
| Pakistan | 13 | 21 | 11 | +3% | +4% |
| Indonesia | 12 | 39 | 8 | +2% | +3% |
| Nepal | 11 | 12 | 10 | +28% | +35% |
| Peru | 9 | 12 | 8 | +15% | +19% |
| Guatemala | 6 | 11 | 5 | +16% | +21% |
| Italy, Japan, US | 4.3, 1.8, 1.8 | 11, 6, 6 | 3.2, 1.6, 1.1 | +4, +1, 0% | +5, +1, 0% |
| Austria, Switzerland, Norway | 0.8, 0.5, 0.2 | 1.9, 1.2, 0.7 | 0.6, 0.4, 0.1 | +5, +4, +2% | +6, +5, +3% |

**Ten zones that move most** (over 0.3M people; riders): Purchaudi, Nepal +116%; Karub, China +106%; Darjeeling +104%; Yaftal Sufla, Afghanistan +103%;
Yahukimo, Papua +101%; Duggada, India +101%; Chautara Sangachokgadhi, Nepal +99%; Birendranagar, Nepal +99%; Thimphu +93%; Triyuga, Nepal +93%.

**Zone averages a player would know** (drive, riders): Shimla's zone (Mashobra) +72, +89%; Cusco +40, +52%; La Paz +17, +24%; Medellin +13, +19%; Kathmandu +11, +15%;
Innsbruck +10, +13%; Quito +9, +12%; Dali +8, +11%; Nagasaki +4, +5%; Bogota +3, +5%; Nagano +2, +3%; Pittsburgh, Chongqing, Guiyang, San Francisco and Hong Kong under +1%.

**Worse than published after the rule**: Urubamba-Ollantaytambo 27 -> 51 (33), Cusco-Anta 34 -> 45 (30), Huaraz-Carhuaz 38 -> 54 (40), Cusco-Pisac 41 -> 70 (55: as far off as before,
the other way), Darjeeling-Kurseong 45 -> 87 (74). Valley towns are the pattern: the 3 x 3 cells catch the valley walls. By OSRM, Grimisuat-Raron in the Rhone valley 31 -> 51 (39).
Trento (+26% drive), Bolzano (+23%), Valais (+20%) and Sondrio (+74%) probably go too slow; no published times to hand.

**Short drives are the weak spot.** 30% of the slowed trips have under 15 km of road and 39% have 15-30. There the evidence disagrees: seven published hill legs under 30 km go
0.46 -> 0.79, seven OSRM pairs of 15-30 km outside rich countries go 1.14 -> 1.87. OSRM ignores slope, so I trust the published legs more.

**Commute solves: none needed.** The balance reads kilometres only: `kernel/gravity.rs:777` `decay_table` (weight from straight distance), the same table across packs in
`bin/joint_gravity.rs` (header, lines 27-33), reach in km at `joint_solve.rs:85`. None of `joint_gravity.rs`, `joint_solve.rs`, `joint_balance.rs` mentions a drive or a route.
Outings across a zone line (`cross.rs` `no_rail`) read the drive only to split off walkers; the first 4 km of road are local streets, which don't change, so that file stays too.
Long trips use `routed_car` and don't change.
**Old saves**: riders aren't saved as truth. The cached result's key holds the packs and the demand code, so a save shows its last figures until its first solve, then the new ones. Nothing to convert.

## Part 3: the model
**Invariant: each zone has one hill factor (1 on flat ground), and every car and bus minute on a main road or highway is the flat minute times the mean of the two ends' factors.**
Nothing simpler works: the sim has no terrain in demand, and the road length bytes can't carry it (above).
Track rule rows: 0 added, 0 removed. Demand rows (docs/demand-rules.md): one added after M76, "Main roads and highways slow by (slope - 3) / 30 on ground steeper than 3
degrees, averaged over both ends; ground with a big highway counts as flat." (24 words.)
### Pipeline (world data's)
1. `zone_hill`, one byte a zone (1 + b / 160; the steepest zone is 2.32), from `slope60.npy` and `grip4.npz`, both on disk. Written by every route build, and for finished packs by a `hill` stage that reads no
   map files. Packs with every factor 1 get no array; 3,780 of 4,950 (3.7 GB) have at least one steep zone
   (the note's 2,630 left out small effects).
2. The market packs get the same figure per market zone (people-weighted over its sites), by the same stage. It enters no trip total, so no rows pass is needed.
3. It can ship before the sim reads it: `pack.rs` ignores arrays it doesn't know.
### Sim (the main orchestrator's), two landings (see the top: the buses' goes with the bus update)
- **Demand.** `Zones` holds the factor. One function gives a zone's minutes a km (local, main, highway) and replaces the separate density-to-speed copies below.
- **Buses.** The street grid carries the factor beside its speed; main-road and open-highway running is divided by it. Drawn trunk roads and busways stay flat, as highway cells do.
  Without this a bus from Shimla to Solan would be about 10% quicker than the car, stops aside.
### Readers of the speeds (owner: `Params::place_min_per_km`, `drive_min_f`, kernel.rs:610, 626)
kernel.rs:909, 938 `NoRail`; kernel/mode.rs:354, 1006 (hot path, written out by hand); kernel/subzones.rs:246, 289 (rides to stations); trip.rs:208, 708; travel_time.rs:135, 142;
everyday.rs:719, 987, 1419; cross.rs:219, 301; intercity/build.rs:697, 708 `zone_streets`; intercity/costs.rs:112 `local_drive`; kernel/effective_table.rs:59 (flat by design).
Buses repeat them: track/streets.rs:47, 58; track/bus.rs:1578, 1730; net/store.rs:684; wasm/world_data.rs:178; app/src/workers/clockGround.ts:426-462.
### The check's gaps, settled (T-7723-check.md, 01-01)
- **Bus and floor**: the factor divides the bus's own speed, after the floor `bus_kmh_at` gives it (25 or 35 km/h), as the invariant says. Dividing the car's speed before the floor would leave buses faster
  than cars on steep main roads.
- **Market zones**: `intercity.rs` (`ZoneRaw`, `ZoneIn`, `Streets`) reads the figure and hands it to `local_drive`. The 2 km zones `ride_zones` makes for rides to stations each take the figure of the market
  zone their sites are in; nothing finer is stored.
- **More callers**: `checks/ceiling/t1056_ceiling.rs` (143-187; both functions). `Zones { .. }` literals: gravity.rs, kernel/tests.rs, demand/routes.rs. Bus half only, where `add_pack_streets` or
  `StreetGrid::from_zones` changes: bin/frontier.rs, track/wasm/bus_tests.rs, track/wasm/streets_rework_tests.rs, track/wasm/tests/util.rs, track/bus/tests.rs, track/streets/tests.rs.
- **Tests cite** demand-rules.md "Roads, water and parking" (M75, M76 and the new row); the bus test cites docs/track-and-service.md.
- **`edit-work.mjs` counts the track program only**: it judges the bus half. For the demand half the Rust tests and the one added add and multiply a block are the evidence; the landing's figure diff shows
  that lines on flat ground don't move.
### Data run
- **With**: the light pass after 0.6 (T-6712, T-6742, T-7075). Alone: about an hour on one core (the figures for all 8.2M zones took under 2 minutes; the rest is rewriting
  files), then freeze, pack gate and upload. About 4 GB more on disk until older freezes rotate (74 GB free).
- **T-8246 can't share it.** Its stored 1.30 looks the same as a real 1.30: in 400 sampled packs about 1 in 20 such near pairs and 1 in 5 far pairs are roadless (0.1% and 1.1% of all
  pairs). It needs the map files again. Leave it to ordinary route rebuilds; it is tiny.
### Edit time and derived state
No new scan, cache or per-edit work. On the hot path the two main-road figures already hold the factor (no work added); the highway middle needs one more value per far end, from a spare
slot in a row already in memory, plus one addition and one multiplication per block of 8 trips. About 4 bytes more a zone. Derived state: none beyond the per-zone speeds built at load.
## What the player will see
In steep country the trip explorer shows longer drives and trains, trams, cable cars and ferries get more riders, up to about half again as many in the Himalaya. Flat places and nearly every big
city look the same. Bus lines on steep main roads take longer, so they need more buses for the same frequency.
## Not asked for
Nothing: Anita was asked about the buses, old saves included, and said yes with the softer figure.
## Deletes
- The `density().map(place_min_per_km)` copies in kernel.rs, mode.rs, subzones.rs, cross.rs, everyday.rs, trip.rs and travel_time.rs, replaced by the one function.
- No old model stays: a pack without the array means factor 1.
## Production files
- `trainworld/pipeline/routes.py#zone_hill#hill_stage#main` (first two new), `trainworld/pipeline/market_zones.py#build`, `trainworld/checks/pack_gate.py` (one factor per zone, 1 to 2.6)
- `trainworld/sim/src/demand/pack.rs#parse`, `trainworld/sim/src/demand/kernel/gravity.rs#Zones`, `trainworld/sim/src/demand/kernel.rs#place_min_per_km#drive_min_f#NoRail`, `trainworld/sim/src/demand/kernel/mode.rs#*`,
  `trainworld/sim/src/demand/kernel/subzones.rs#access_options`, `trainworld/sim/src/demand/trip.rs#*`, `trainworld/sim/src/demand/travel_time.rs#*`, `trainworld/sim/src/demand/everyday.rs#*`, `trainworld/sim/src/demand/cross.rs#*`,
  `trainworld/sim/src/demand/intercity/build.rs#zone_streets`, `trainworld/sim/src/demand/intercity/api.rs#ride_zones`, `trainworld/sim/src/demand/intercity/costs.rs#local_drive`,
  `trainworld/sim/src/demand/intercity.rs#ZoneRaw#ZoneIn#Streets`, `trainworld/checks/ceiling/t1056_ceiling.rs#*`
- `trainworld/sim/src/track/streets.rs#StreetGrid#Streets`, `trainworld/sim/src/track/bus.rs#Pace`, `trainworld/sim/src/track/net/store.rs#car_kmh_at`, `trainworld/sim/src/track/wasm/world_data.rs#add_pack_streets`, `trainworld/app/src/workers/clockGround.ts#*`
- `trainworld/docs/demand-rules.md`, `trainworld/docs/country-data.md`, `trainworld/wiki/driving.md`. One changelog item. (The `#*` files are for the builder to narrow.)
## Done when
- Tests: a factor of 1 gives today's minutes to the bit; a steep end slows main roads and highway but not the first 2 km; the vector path and `drive_min_f` agree with a factor;
  the market's drive across a zone line uses it; the bus and car figures still agree (streets/tests.rs).
- In the game: Shimla-Solan about 60 min, Darjeeling-Kurseong about 66, Cusco-Pisac about 56; Innsbruck-Hall, Nagano-Suzaka and Hong Kong unchanged. `edit-work.mjs` on both saves no worse than master (bus half).
- Stop if a drive on flat ground changes, or the two players' saves move on lines outside steep zones.
## Estimate
Pipeline 60 minutes of work plus the run. Demand half about 100 (T-7840, a similar sim change, took 102 from start to landing). Buses about 90 (T-5565 took 3 hours for three times as much).

VERDICT: simplest
