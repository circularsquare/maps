# Train length and cars

Each line has a train length in cars. A new line starts at the length you set last, or 5 cars before you have set one. A new tram line always starts short. A crowded line is the cue to lengthen it.

**What a car holds.** A car is 20 m long. What it holds depends on the train type, at its rated load and squeezed to the limit ([full trains](full-trains.md)):

| Type | Seats a car | Rated load | Packed | Longest train |
|---|---|---|---|---|
| Train | 41 | 150 | 225 | 20 cars |
| Metro | 44 | 160 | 240 | 12 cars |
| Intercity | 38 | 140 | 210 | 20 cars |
| High speed | 38 | 140 | 210 | 20 cars |
| Tram | 33 | 120 | 180 | 4 cars |
| Monorail | 36 | 130 | 195 | 6 cars |
| Rubber-tired metro | 44 | 160 | 240 | 10 cars |
| Maglev | 28 | 100 | 150 | 16 cars |
| Cable car | 10 | 10 | 10 | 1 cabin |

**The platform sets the most.** The longest setting runs as many cars as the shortest platform on the line fits, up to the type's longest train. If a platform is shortened below the length you set, the trains shorten with it, and lengthening the platform brings your length back.

**Cars cost money once, and every kilometre.** A train costs an amount a km to run, plus an amount for each car:

| Type | A car | A train a km | Each car a km |
|---|---|---|---|
| Train | US$2.5M | US$4 | US$2.5 |
| Metro | US$2.5M | US$4 | US$3 |
| Intercity | US$2.5M | US$4 | US$2.5 |
| High speed | US$3.75M | US$5 | US$3.5 |
| Tram | US$2M | US$4 | US$2.5 |
| Monorail | US$3M | US$2 | US$2.5 |
| Rubber-tired metro | US$2.5M | US$4 | US$4 |
| Maglev | US$10M | US$10 | US$5 |
| Cable car | US$0.1M | US$0.3 | |

So a four-car train of the Train type runs at US$14 a km. The network owns what its busiest timetable needs: trains times cars. A change that needs more cars, such as longer trains or a shorter headway, buys the difference and is refused if the cash won't cover it. Placing a station, deleting track, or editing a rail line's stops or route is never refused: the cars it needs are bought right after, even if that takes the cash below zero. Cars are never sold. Those a line stops needing wait in the depot for the next line that grows. Train, Metro and Intercity share their cars. High speed, tram, monorail, rubber-tired metro and maglev cars are each kept apart, and so are cable car cabins.

Trains that don't reach their top speed cost less to run, so a [speed limit](train-speed.md) saves money.

Running costs are mostly wages, so a poorer country pays less: the US figure times the square root of the country's income per head over the US's. Maglev is the exception: only half its cost goes down this way, and the other half is the same everywhere. Each km a train runs also adds to [upkeep](upkeep.md).

Exact rule: `docs/track-and-service.md` "Train length" and "Trains" under money.
In the code: **main** `sim/src/track/wasm/lines.rs` `set_line_cars`, `sim/src/shared/mod.rs` `RATED_PER_CAR`, `CRUSH_PER_CAR`, `SEATS_PER_CAR`, also `sim/src/track/params.rs` `CAR_LEN`, `CAR_PRICE`, `HS_CAR_PRICE`, `TRAM_CAR_PRICE`, `MONORAIL_CAR_PRICE`, `RUBBER_CAR_PRICE`, `MAGLEV_CAR_PRICE`, `CABIN_PRICE`, `TRAIN`, `METRO`, `INTERCITY`, `HIGH_SPEED`, `TRAM`, `MONORAIL`, `RUBBER_TYRED`, `MAGLEV`, `CABIN` `app/src/workers/saveFile.ts` `NEW_LINE_CARS` `app/src/game/income.ts` `runScale`
