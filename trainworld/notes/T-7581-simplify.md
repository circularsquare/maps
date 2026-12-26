# The simplification pass over the new modes plans, 12-26

Anita, 12-26: "we should maybe run simplification passes for new modes plans to make sure we're not introducing big new schemes where we would be better off reusing existing ones."
One fresh reader read all eight plans against the code (read only, nothing run). What it found, and what became of it:

| # | Found | Taken? |
|---|---|---|
| 1 | The cable tool (T-4334 stage C3) would be a third route tool of about 1,300 lines; the ferry tool (map/ferryDraw.ts) reaches water at about seven calls and could take straight legs | Overtaken: Anita leans to cable cars built like trains, which would use the track tool |
| 2 | Boats and cabins get a second table of vehicle numbers (`Craft`, ferry.rs); the train type table has nearly every column. Her new boat accelerations (small 0.25, medium 0.2, large 0.15, for 0.6) are in no landing, and the rules switch can't reach them where they are | Yes: boats become rows of the type table, a task of its own |
| 3 | A new save block for cable lines (`LFR4`) isn't needed | Overtaken with 1; holds if cables stay ferry routes |
| 4 | Ferries have their own copy of the run calculator (ferry.rs `segment`, `profile`, about 90 lines); T-7692 gives the trains' one the acceleration it lacked | Yes, with 2. Small boats, which pass 60 km/h, get about 0.4 s slower each time they reach top speed |
| 5 | `account_scale`, a temporary column in T-7595 | Yes: `riders_scale` does it, 1.0 today and 0.75 next |
| 6 | A cabin's own mark in the trip model: the piers' list (`line_pier`) already means "no boarding cost"; `bus_line` must not take a 10-rider cabin for a bus | Kept for the cable car's demand stage |
| 7 | Landing 4 part B added a `type` to the trip message beside `fast` and `tram`, to spare saves a new trip run; a release that touches the demand code has that run anyway (T-3926) | Yes: no new field |
| 8 | Upkeep by trains (landing 14) can be a second rate beside running cost, charged where running cost is (wasm/money.rs `line_run_rates`, workers/clockMoney.ts `settle`), booked as upkeep; riders' upkeep where fares are | Yes, for landing 14's plan |
| 9 | T-4486's own monorail switch (`MONORAIL_ON`, `?monorail=1`) | Yes: `nextRules()`; T-4486's plan is rewritten for landing 10's second part |

Nothing to change in T-7694 (the switch), T-7924 (monorail drawn) and landing 4 parts A and C.

## T-7930, boats in the type table: the design (12-26)

Built after landing 4 (T-7928), whose three parts rewrite the same code; the full plan is written then, against that code.

- Three more rows in `TRAIN_TYPES`: small, medium and large boat. A boat is one car (`max_cars` 1) with `riders_scale` 1, 2 and 8, so T-7595's `car_crush` and part C's `line_stands` answer for it with no boat case. Top speed 65, 45, 45; stops 60, 60, 300 s; turning 300, 300, 1,200 s;
  running cost a boat-km in `run_train_km`; fleets 5, 3, 6. `ferry::Boat` keeps its save code, its drawn length and which row it is.
- Acceleration and braking 0.15 m/s² in today's rows. In the next set's (hers, 12-24): small 0.25, medium 0.2, large 0.15.
- A ferry's run comes from the trains' run calculator with the row's `Motion`; ferry.rs's `accel`, `brake`, `segment` and `profile` go (about 90 lines). Today's ferry times move by at most a rounding, and for small boats by about 0.4 s each time they pass 60 km/h: to be measured on the typical save, and named in the report.
- The app's own copies go: `BOATS` in game/boats.ts reads the generated rows.
