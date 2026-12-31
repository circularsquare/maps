# T-8559: effective time help panel, two drawings

Drawn 12-31. Nothing built. Pictures in `../artifacts/trainworld/review/`: `effective-time-a.png`, `effective-time-b.png`,
`effective-time-a-dark.png`, `effective-time-a-phone.png`. Pages: `../artifacts/trainworld/scratch/helppanels/work/` (`a.html`, `b.html`,
`?dark`, `?phone`; `calc.js` works out every figure, `check.mjs` compares it with the wiki's worked examples, `print.mjs` lists the trips).

- **A**: four trips from one Toronto home, each way of making it a bar of minutes in five kinds (walking, waiting, on the way, hassle, money).
  Below: what a minute and a dollar count as, the share curve, tiles.
- **B**: the ways of traveling compared. Two charts of effective time by distance with the shares under them, then a row per mode with one square a minute.

**Preferred: A.** It has the same parts as a trip explorer answer, so it teaches a player to read one, and train, car and plane can be compared
part by part. B is better at the differences between bus, tram, train, cable car and ferry, but leaves out income, crowding and tiles.
**Tiles: in A, one small picture.** The trip explorer answers for the tile under the click, not the exact point, which explains a walk that
looks a bit too long or two clicks giving one answer. Not in B, which is about modes.

## Version 3 (12-31): what is built

Pictures `effective-time-3.png`, `-3-dark.png`, `-3-phone.png`; page `c3.html` (`build_c3.py`, `plot3.js`, `modes3.js`). Plan: `T-8559-plan.md`. Changed from version 2:
- The plot is two plots, each on its own scale: 9 to 170 min and 62 to 2,250 min. The walk leaves the first at about 9 km. The lowest line has double width.
- Train (140 km/h) joins the first, from 4.2 km, its stop spacing: walks 6 + 6 min, a train every 15 min. The second's 160 km/h train is called Intercity.
- Maglev's distance fare is 1.25 x (T-8567). It is now the cheapest rail line at every distance drawn, and lowest of all from 108 to 1,050 km.

| km | High speed | Maglev at 1.5 x | Maglev at 1.25 x | Gap now |
|---|---|---|---|---|
| 200 | 203 | 204 | 186 | 17 min, 9% |
| 500 | 407 | 410 | 363 | 43 min, 11% |
| 1,000 | 747 | 754 | 661 | 86 min, 11% |
| 2,000 | 1,427 | 1,442 | 1,256 | 171 min, 12% |

The plane passes High speed at 865 km, before and now, and Maglev at 853 km before, 1,050 km now.
- **Rail's dollars are at 40% too** (checked in the code 12-31): the route search weighs them by `popFares` with `marketFareWeight`, 2.232 min a US dollar in Canada; the split
  between modes reprices the fare for each income group (`intercity/pass.rs`, `fare_d` and `mix.at`, against `rule.alt` for car and plane), 2.249 on average. The Weekend's
  243 min are $108. `scratch/t8567/compare.ts` came out lower because it uses `START_NODES` ($1.00 + 8 cents a km in the US), where a new game starts with
  `startFares` and `startNodes`: 2.5 times that ($2.50 + 20 cents).
- Street trams run at 60 km/h at most (`streetTram` `vCapKmh`); version 2 had 75. The line moves by 1 min at 25 km.
- Ride times equal `trackSpecs.ts` `averageKmh` at 1, 5 and 20 km for Train, Metro, Intercity, High speed and Maglev.

## Version 2: A plus B's plot (12-31, what Anita settled)

"lets maybe do A plus just the plot part of B, plus like a link to the modes panel at the bottom". This section wins over
the A and B sections below it. Pictures: `artifacts/trainworld/review/effective-time-2.png`, `-2-dark.png`, `-2-phone.png`; page
`artifacts/trainworld/scratch/helppanels/work/c.html` (built by `build_c.py` from `c.tpl.js`; `calc.js` and `modes.js` hold the rules).

- No places. Tiles and B's table are out. The button at the bottom is the help panel's own Modes button (`EXPLAINERS`, `openModes`, `buildTab.modesHead`).
- Plane `#f07a14` (`SHARE_MODE_COLOURS.other`): holds beside the car's red and the Money yellow, light and dark, also simulated for red-green color blindness.
- Bar labels carry "min" where it fits, else the number alone; every bar part needs its hover.

**Whose money.** The four trips and the plot use Canadian incomes and the fares of a new game there: a US dollar is 5.593 min in town and
2.249 min between cities; fares $1.95, $5.10 at 20 km, $17.50 at 100 km, on at the same slope past that. The trips are worked out from a
dense inner neighborhood to a downtown; in the game the panel should keep them as fixed numbers.

**The plot.** Distance and effective time both on a log scale; the lowest line is thick. All lines assume the player built that mode.
- To the city center, 0.5 to 25 km: walks to and from the stop 3 + 3 min (bus), 4 + 4 (tram, on the street), 5 + 5 (metro); waits 3, 3, 2.5 min; stops every
  400, 500, 720 m; route 1.09 x the straight line. Walking ends at 10 km, as in the game.
- Between cities, 50 to 2,000 km: 31 min to the station, 15 waiting, 17 from it; route 1.067 x; a stop every 60 km (Train here is the Intercity, 160 km/h) or
  250 km (High speed, Maglev). Planes from 250 km.
- The gap: the game starts the longer trips' rules at 25 km and has them in full at 50 km, while commutes keep the town rules at any distance. So
  both hold between 25 and 50 km, and nothing is drawn there. Across the gap the car falls from 106 to 72 min: no paid parking, home parking or
  ownership, a driving minute counts 1, the money is shared by two and counts 40%.
- High speed and Maglev are one line, striped: they stay within 1.5% of each other at every distance. Maglev's fare (1.5 x with distance, against
  1.25 x) costs what its speed saves.
- Share strip: rail and bus lines split among themselves by `Params::band`, then walk, rail and car, or rail, car and plane, by the game's rules.
  Between cities it uses Canada's average traveler, where the Weekend trip splits by income group.

**Strings.** Text check by Neon: `T-8559-text-check.md`. Taken: min in the bars, "car" for ownership everywhere, periods on the gray sentences, "US dollar", a row for driving
between cities, capitals on Share and the axis title. Not taken: "See modes" (the help panel's button says Modes).
- Effective time | Effective time is how long a trip feels in minutes. Fares and other expenses are converted into minutes.
- Effective minutes of four trips | Walking, Waiting, On the way, Hassle, Money | Time, Effective time, Share of trips
- Local errand: Finding a space takes longer than the drive.
- Commute to the city center: Parking is expensive here.
- Friends in a nearby town: Parking is free, but the station is a long walk away.
- Weekend in a distant city: The airports take longer than the flight.
- Bars: walk, wait, ride, fare, drive, finding a space / space, parking, parking at home / home, car, fuel, airports
- Effective time by distance | Lowest | To the city center | Between cities | Share
- A dollar counts for 40% as much here, and two people share the car. (phone: Between cities, a dollar counts for 40% as much and two people share the car.)
- A minute counts as: Riding, waiting; Riding a bus; Driving; Driving between cities; Walking; On a full train
- A US dollar of fare counts as: US, Canada, Japan, China, India
- Share by transit | In town | Between cities | Commute, Friends, Weekend | same | Transit effective time compared with car or plane
- Modes

## The example trips: worked out, the game was not run

`calc.js` copies the rules. It gives the wiki's own examples back (walk against drive: 67, 52, 23 and 8% at 0.5, 1, 2 and 3 km; 19.5 and 20.1 minutes at 1 km).
The home is at Yonge and Eglinton. What is assumed, since it depends on the player's network:

| Trip | Assumed |
|---|---|
| Groceries, 1 km | bus every 6 min, walks 3 and 2 min, 1.1 km ride |
| Work downtown, 6.6 km to King and Bay | metro every 5 min, 10 stretches over 7.2 km, walks 5 and 4 min; bus every 6 min at about 17 km/h with stops, walks 3 and 2 min |
| Mississauga, 23.4 km | the metro, a change (3 min walk, train every 15 min), 25 km by Train in 6 stretches, 12 min walk |
| Montreal, 506 km | to the station by metro (31 effective), a 15 min wait, 540 km by High speed with one stop, 17 effective from the station |

- No crowding, new-game Canadian fares, everyday trips. Metro and train times come from the types' top speed, pull, braking and stop time on straight track.
- Local roads are taken as 1.3 times the straight line; the game uses its routed roads in Toronto, so its drives differ somewhat.
- Densities come from `data/packs/tor`: jobs per km² of land 11,932 downtown, 4,865 at the home, 2,906 in Mississauga (so no paid parking); residents 14,221 at the home.
- Montreal's car and plane are the app's own answers (`marketRule.ts` `carBetween`, `corridorOf`), not a copy: car 414 min and $38.71; plane 40 + 34 min of drives, 70.5 min flight, $125.32.
- Shares between cities are worked out for each of Canada's three income groups and added.
- To build: compare one trip with the trip explorer first, and make the figures from the rules (a script or the app), or they go stale when a rule changes.

## Facts and sources

M numbers are rows of `docs/demand-rules.md`; code paths are under `sim/src/demand/` unless they start with `app/` or `sim/`.

| Fact | Value | Source |
|---|---|---|
| Walking, to a station or the whole way | 1.5 a minute, 6 km/h, 1.3 x the straight line | M61, `kernel.rs` `w_walk`, `walk_trip_w` |
| Walking the whole way | up to 10 km | M62, `WALK_REACH_KM` |
| Walk between platforms | 1.39 a minute | M108, `w_xfer` |
| Waiting | half the gap, 1 a minute; 0.8 in a waiting room or station building | M118, M119 |
| First wait, between cities | least of half the gap, 5 min + a sixth of it, 30 min | M202 |
| Riding | 1 a minute; bus 1.1 | M118, M120, `network.rs` `BUS_RIDE_WEIGHT` |
| Bus wait | at least 2 min | M120, `BUS_MIN_WAIT_MIN` |
| Boarding, disembarking | train and tram 2 + 2, cable car 1 + 1, bus, ferry and street tram stop 0 | M117, `ends_min` |
| Change | 2 min + walk + wait; half in a station building, 0 across an island platform | M105-M107 |
| Full train | 3 a minute at rated load, rising from 70% | M136, `kernel/assign.rs` `crowd_factors` |
| Ferry fans | 15% of most everyday trips, 7.5% of commutes, airport and medical trips; 0.1 a minute aboard | M129, M130 |
| Driving, in town | 1.33 a minute | M77, `w_drive` |
| Driving, between cities | 1 a minute, starting with 15 min | M192, `intercity/costs.rs` `drive_min` |
| Finding a space | 7 min | M78, `park_min` |
| Price of parking | 0-50 min by jobs per km², some park free, less below $35,000 a head | M79, M80, M82, `park_parts` |
| Parking at home | 40% of that price by residents per km², so up to 20 min | M81, `home_park_at` |
| Congestion charge | Manhattan 13.5 min, central London 35.1 min | M83 |
| Car ownership, in town | $2.10 a trip + $0.1365 per road km, 3 min a dollar in every country | M67, M77, `api.rs` `FARE_MIN_PER_USD` |
| Car money, between cities | fuel and tolls per km, two people sharing | M194, `routed_car` |
| School, airport trips | car cost x 2, x 1.5 | M84 |
| A dollar of fare | US 4.4, Canada 5.6, Japan 7.0, China 11, India 25 min | M66, `app/src/game/income.ts` `fareWeight` (run) |
| A dollar between cities | 40% of that before income groups; Canada's travelers average 2.25 of 5.59 | M190, `LONG_TRIP_MONEY`, `travelWeight` (run) |
| Fare, new game in Canada | $1.95, $5.10 at 20 km, $17.50 at 100 km | `app/src/game/fareDefault.ts` `startNodesAt` (run) |
| Distance fare multiples | High speed 1.25, bus 0.8, small boat 1.5 | `app/src/game/fareCurve.ts`; `wiki/read/fares.md` |
| Who can fly | 250 km or more apart, an airport at both ends | M198 |
| Plane | drives to and from airports, 135 at the airports, 25 wait, 30 + distance at 750 km/h, 60 more if not direct | M199, M200, `air_cost` |
| Plane fare | $100 + $0.05 per km | M201 |
| Transit against car, in town | 1 / (1 + q³), fading to nothing from 3 to 4 times | M59, M60, `ratio_share` |
| Walking against the rest | exp(-0.10 x minutes); past 800 m 10% never walk it | M57, M63 |
| Between two stations or routes | a cost gap of a minute counts 0.68 to 0.29 by trip length | M86, `band` |
| Between cities | each way weighs 1 / cost to the 8th | M186, `intercity.rs` `LONG_POWER` |
| Tiles | hexagons of 0.105 km², so about 350 m across; quiet ones merge into bigger ones | `docs/demand-runtime.md` "Cells", `CELL_KM2` |
| Trip explorer ends | the cell nearest the click, its centre | `trip.rs` `nearest_cell`, `NEAR_CELL_M` |
| Cable car | 21.6 km/h | `wiki/read/cable-cars.md` |

## The old panel

Wrong now:
- "Parking prices ... population density, up to max of 80 minutes": up to 50, by jobs where you park. Parking at home is separate, up to 20, by residents.
- "Car ownership cost ... average income in the country": the same dollars and 3 minutes a dollar in every country.
- "Boarding/disembarking train: 2 minutes each": right for trains and trams; it doesn't say cable cars are 1 and buses and ferries 0.
- "Driving: 1.33 min / min": only in town. Between cities it is 1.

Left out: planes, parking at home, crowding, buses at 1.1, money counting less between cities, and the steeper curve between cities.
The curve it draws is still right for trips in town.

## Behavior to keep or add (not drawn)

- Opened from a trip in the trip explorer, today's panel puts that trip as a dot on the curve. Keep it. Its bars could also go on top of A's four trips.
- Bar parts too narrow for their name show the number or nothing: each needs a hover tag with its name and minutes.
- Bars are scaled to the longest one of each trip, so lengths don't compare between trips.

## Strings, A

Reused: "Effective time", "Effective time is how long a trip feels in minutes. Fares and other expenses are converted into minutes.", "Time", "Walk", "Bus", "Metro",
"Train", "High speed", "Car", "Plane". The rest is new:

- Trips from a home in Toronto, if you build the lines
- Walking / Waiting / On the way / Hassle / Money
- Share of trips (phone: Share)
- Groceries, 1 km: Finding a space takes longer than the drive
- Work downtown, 6.6 km: Parking is expensive here
- Friends in Mississauga, 23 km: Parking is free here, and the station is a long walk away
- A weekend in Montréal, 506 km: More time at the airports than in the air
- In the bars: walk, wait, ride, fare, drive, finding a space (space), parking, parking at home (home), ownership (car), fuel, airports
- A minute counts as: Riding, waiting 1 / Riding a bus 1.1 / Driving 1.33 / Walking 1.5 / On a full train 3
- Between cities, a minute of driving counts as 1.
- A dollar of fare counts as: US 4.4 / Canada 5.6 / Japan 7.0 / China 11 / India 25
- About 40% of that between cities.
- Share by transit: In town / Between cities / same / transit effective time compared with car or plane / Downtown / Mississauga / Montréal
- Tiles: Trips go from the middle of one tile to the middle of another. A tile is about 350 m wide, bigger where few people live.

## Strings, B

- Minutes to downtown Toronto / Minutes between cities / share
- Added to every trip / 10 minutes on the way / Money / Nothing / Free / Your fare
- Walk: Up to 10 km
- Bus: Follows the roads, with stops close together / At least 2 minutes of waiting / Your fare, with distance at 0.8x
- Tram: No boarding time at stops on the street / Boarding 2, disembarking 2
- Train: Metro, Intercity and High speed too / Boarding 2, disembarking 2 / Your fare, with distance at 1.25x on High speed
- Cable car: A cabin every few seconds, at 22 km/h / Boarding 1, disembarking 1
- Ferry: Some people love boats. To them 10 minutes aboard feel like 1 / Your fare, with distance at 1.5x on small boats
- Car: Parking adds up to 50 more where jobs are dense / Finding a space 7, ownership 6 / 13.3 in town / $0.14 per km in town, fuel and tolls between cities
- Plane: Trips of 250 km and more, between places with airports / Airports 135, waiting 25, takeoff and landing 30 / $100, and $0.05 per km
