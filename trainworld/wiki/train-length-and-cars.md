# Train length and cars

Each line has a train length in cars. A new line starts at the length you set last, or {{sim/src/track/params.rs:NEW_LINE_CARS}} cars before you have set one. A new tram line always starts short. A crowded line is the cue to lengthen it.

**What a car holds.** A car is {{sim/src/track/params.rs:CAR_LEN|0}} m long. What it holds depends on the train type, at its rated load and squeezed to the limit ([[full-trains]]):

| Type | Seats a car | Rated load | Packed | Longest train |
|---|---|---|---|---|
| Train | {{sim/src/track/params.rs:crate::shared::SEATS_PER_CAR*TRAIN.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::RATED_PER_CAR*TRAIN.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*TRAIN.riders_scale|0}} | {{sim/src/track/params.rs:TRAIN.max_cars|0}} cars |
| Metro | {{sim/src/track/params.rs:crate::shared::SEATS_PER_CAR*METRO.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::RATED_PER_CAR*METRO.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*METRO.riders_scale|0}} | {{sim/src/track/params.rs:METRO.max_cars|0}} cars |
| Intercity | {{sim/src/track/params.rs:crate::shared::SEATS_PER_CAR*INTERCITY.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::RATED_PER_CAR*INTERCITY.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*INTERCITY.riders_scale|0}} | {{sim/src/track/params.rs:INTERCITY.max_cars|0}} cars |
| High speed | {{sim/src/track/params.rs:crate::shared::SEATS_PER_CAR*HIGH_SPEED.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::RATED_PER_CAR*HIGH_SPEED.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*HIGH_SPEED.riders_scale|0}} | {{sim/src/track/params.rs:HIGH_SPEED.max_cars|0}} cars |
| Tram | {{sim/src/track/params.rs:crate::shared::SEATS_PER_CAR*TRAM.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::RATED_PER_CAR*TRAM.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*TRAM.riders_scale|0}} | {{sim/src/track/params.rs:TRAM.max_cars|0}} cars |
| Monorail | {{sim/src/track/params.rs:crate::shared::SEATS_PER_CAR*MONORAIL.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::RATED_PER_CAR*MONORAIL.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*MONORAIL.riders_scale|0}} | {{sim/src/track/params.rs:MONORAIL.max_cars|0}} cars |
| Rubber-tired metro | {{sim/src/track/params.rs:crate::shared::SEATS_PER_CAR*RUBBER_TYRED.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::RATED_PER_CAR*RUBBER_TYRED.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*RUBBER_TYRED.riders_scale|0}} | {{sim/src/track/params.rs:RUBBER_TYRED.max_cars|0}} cars |
| Maglev | {{sim/src/track/params.rs:crate::shared::SEATS_PER_CAR*MAGLEV.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::RATED_PER_CAR*MAGLEV.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*MAGLEV.riders_scale|0}} | {{sim/src/track/params.rs:MAGLEV.max_cars|0}} cars |
| Cable car | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*CABIN.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*CABIN.riders_scale|0}} | {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*CABIN.riders_scale|0}} | {{sim/src/track/params.rs:CABIN.max_cars|0}} cabin |

**The platform sets the most.** The longest setting runs as many cars as the shortest platform on the line fits, up to the type's longest train. If a platform is shortened below the length you set, the trains shorten with it, and lengthening the platform brings your length back.

**Cars cost money once, and every kilometre.** A train costs an amount a km to run, plus an amount for each car:

| Type | A car | A train a km | Each car a km |
|---|---|---|---|
| Train | US${{sim/src/track/params.rs:CAR_PRICE}}M | US${{sim/src/track/params.rs:TRAIN.run_train_km}} | US${{sim/src/track/params.rs:TRAIN.run_car_km}} |
| Metro | US${{sim/src/track/params.rs:CAR_PRICE}}M | US${{sim/src/track/params.rs:METRO.run_train_km}} | US${{sim/src/track/params.rs:METRO.run_car_km}} |
| Intercity | US${{sim/src/track/params.rs:CAR_PRICE}}M | US${{sim/src/track/params.rs:INTERCITY.run_train_km}} | US${{sim/src/track/params.rs:INTERCITY.run_car_km}} |
| High speed | US${{sim/src/track/params.rs:HS_CAR_PRICE}}M | US${{sim/src/track/params.rs:HIGH_SPEED.run_train_km}} | US${{sim/src/track/params.rs:HIGH_SPEED.run_car_km}} |
| Tram | US${{sim/src/track/params.rs:TRAM_CAR_PRICE}}M | US${{sim/src/track/params.rs:TRAM.run_train_km}} | US${{sim/src/track/params.rs:TRAM.run_car_km}} |
| Monorail | US${{sim/src/track/params.rs:MONORAIL_CAR_PRICE}}M | US${{sim/src/track/params.rs:MONORAIL.run_train_km}} | US${{sim/src/track/params.rs:MONORAIL.run_car_km}} |
| Rubber-tired metro | US${{sim/src/track/params.rs:RUBBER_CAR_PRICE}}M | US${{sim/src/track/params.rs:RUBBER_TYRED.run_train_km}} | US${{sim/src/track/params.rs:RUBBER_TYRED.run_car_km}} |
| Maglev | US${{sim/src/track/params.rs:MAGLEV_CAR_PRICE}}M | US${{sim/src/track/params.rs:MAGLEV.run_train_km}} | US${{sim/src/track/params.rs:MAGLEV.run_car_km}} |
| Cable car | US${{sim/src/track/params.rs:CABIN_PRICE}}M | US${{sim/src/track/params.rs:CABIN.run_train_km}} | |

So a four-car train of the Train type runs at US${{sim/src/track/params.rs:TRAIN.run_train_km+4*TRAIN.run_car_km|0}} a km. The network owns what its busiest timetable needs: trains times cars. A change that needs more cars, such as longer trains or a shorter headway, buys the difference and is refused if the cash won't cover it. Placing a station, deleting track, or editing a rail line's stops or route is never refused: the cars it needs are bought right after, even if that takes the cash below zero. Cars are never sold. Those a line stops needing wait in the depot for the next line that grows. Train, Metro and Intercity share their cars. High speed, tram, monorail, rubber-tired metro and maglev cars are each kept apart, and so are cable car cabins.

Trains that don't reach their top speed cost less to run, so a [[train-speed|speed limit]] saves money.

Running costs are mostly wages, so a poorer country pays less: the US figure times the square root of the country's income per head over the US's. Maglev is the exception: only half its cost goes down this way, and the other half is the same everywhere. Each km a train runs also adds to [[upkeep]].

Exact rule: `docs/track-and-service.md` "Train length" and "Trains" under money.
In the code: **main** `sim/src/track/wasm/lines.rs` `set_line_cars`, `sim/src/shared/mod.rs` `RATED_PER_CAR`, `CRUSH_PER_CAR`, `SEATS_PER_CAR`, also `sim/src/track/params.rs` `CAR_LEN`, `CAR_PRICE`, `HS_CAR_PRICE`, `TRAM_CAR_PRICE`, `MONORAIL_CAR_PRICE`, `RUBBER_CAR_PRICE`, `MAGLEV_CAR_PRICE`, `CABIN_PRICE`, `TRAIN`, `METRO`, `INTERCITY`, `HIGH_SPEED`, `TRAM`, `MONORAIL`, `RUBBER_TYRED`, `MAGLEV`, `CABIN` `app/src/workers/saveFile.ts` `NEW_LINE_CARS` `app/src/game/income.ts` `runScale`
