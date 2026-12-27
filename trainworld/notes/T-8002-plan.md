# T-8002: the Modes window shows every mode's figures

New modes, landing 15 part 2, second half (notes/T-7581-plan.md). Written 12-27 by reading master 156d74de4; nothing was run. Not checked yet. After T-8001 (boxes) and T-7997 (which follows T-7996): the upkeep columns are theirs. T-7998 and T-7999 may land before or after: their modes come in through the tables.

Hers: 12-24, one player-facing table that "lays out all the values, colors values by how good they are"; 12-26, "we can probably have the choose modes panel and the table / modes sheet be the same thing", then "yep that looks great". The sketch she said yes to: `artifacts/trainworld/scratch/t7581/modes-sheet.png`.

## The rule

**Every figure in the window is read from the table the game itself plays by.** No figure is typed into the window, so a later change to a train's numbers (landing 7) or to levels and ramps (landing 8) changes the window with no edit here.

## What a player gets (next rules only)

The gear opens the wide window of the sketch: three tables one under the other (Speed and capacity, Cost, Track), the rows grouped as now, each figure shaded from worst (red) to best (green) against the other modes. The boxes stand before the names in the first table only. Published play keeps today's small window.

**Rows**: Metro, Train, Intercity, High speed; Tram, Monorail, then Rubber-tired metro and Maglev when they exist; Bus, Articulated bus, BRT, Bus on a busway; Small ferry, Ferry, Large ferry. Modes not ticked show their figures too: that is how a player picks. The sketch's two "today" rows were for her alone and are not built. No cable car until it exists.

**Columns** as the sketch has them, with where each comes from:

| Column | From |
|---|---|
| Top speed, Stop dwell, Turning, Longest | `TRAIN_TYPES` |
| Acceleration; Stop adds; average speed at 1, 5 and 20 km; vehicles an hour | new, step 1 |
| Riders per car, at crush | `capacity()` times `ridersScale`; buses `BUSES` |
| Riders per hour | vehicles an hour x riders x 10 cars, or the longest if shorter (hers) |
| Track per km at 0, +1, -1 | `TRACK_SPECS`, as `trackPrice.ts` works it out; bus routes from the money state |
| Station at 0, +1, -1 | new, step 1; ports and bus stations from the money state |
| Vehicle | `fleets.ts` `price` |
| Running cost per km, 100 riders | the type's two running rates, at the same 10 cars |
| Track upkeep, Station upkeep | T-7997's and T-7996's rows, in game day money: "$15k + $50 /train", "$10k + $10 /rider" (hers, 12-24, twice discussed: it stays so) |
| Fare | the multiplier the player has set for the kind (`lineFareMul` with no line of its own); hers: "that would have to reflect what the player actually set" |
| Max grade, Tightest curve, Levels | new (step 1), `minRadius`, `lowestLevel` |
| Runs on | text |

Prices are the ones before a country's factor, as the Money tab's hovers give them. The globe marks the columns that follow the country: running cost, both upkeeps, fare.

## Steps

1. **What the page doesn't have yet is generated beside the rest**, by `app_tables.rs` into trackSpecs.ts, from the simulation's own functions, never a second copy of the sums in TypeScript:
   - a train type: `accel`, `stopAddsS` and `averageKmh` for stops 1, 5 and 20 km apart and 0.5, 3 and 12 miles apart, from `profile::run` over flat straight track at the type's top speed (capped by its fastest track), dwell at each stop; `perHour`, 3600 over (`section_s` + top speed / `SIGNAL_BRAKE`), the spacing capacity.rs uses. None for boats' `perHour`.
   - a track kind: `rampFloor` as a grade (`LEVEL_H` / `ramp_floor`), and `stationM`, `station_cost_k` for two tracks and a 200 m platform at 0, +1 and -1 (none at a level the kind can't take).
   - buses on a street, in bus lanes and on a busway: slowest and fastest speed and the seconds a stop adds, from streets.rs (`bus_kmh_at`, `busway_range_kmh`, `BUS_STOP_S`, `BUSWAY_STOP_EXTRA_S`, `BRT_STATION_STOP_S`).
   They go in both rule sets through the `row()` that writes `NEXT_CHANGES`, so the window reads one table like every other reader.
2. **game/modeFigures.ts**, new: the list of rows (a train type, or one of the four bus rows; its mode through T-8001's `MODE_OF_TYPE`), the list of columns (name, unit, better high or low or neither, how to read it, how to write it), and the shade: a value's place among the column's different values, by rank (the sketch's `scores`). By rank so that one far-off value doesn't flatten the others. The four bus rows are the only list by hand.
3. **ModesSheet.tsx**: under the next rules a `<table>` for each of the three, from that list. The box, the group's box and "Your game already has some" are today's `Box`, unchanged. Units through format.ts (km/h or mph, km or miles, the shown currency), the averages from the list for the unit in use.
4. **Look**, as the sketch: the game's tokens, 12 and 14 px, square corners, no lines between rows; the shade is `--good` or `--bad` mixed into the ground, 38% at most, so the text stays readable light and dark. Level chips as the level buttons draw them. `width: min(1080px, window - 40px)`; narrower than that, a phone included, each table scrolls sideways and its first column stays put (`position: sticky`, `inset-inline-start: 0`, as the timetable's hours do, so right-to-left languages work).

Derived state: none. The figures are worked out when the window is opened.

## Where the sketch and the game differ

- **Vehicles per hour for buses and boats.** The sketch has 60, my own round number: no rule in the game sets it. Those cells stay empty, and Riders per hour with them, rather than state something the game doesn't hold.
- Bus acceleration (1.2 in the sketch) is no figure of the game's either: a bus runs at the street's speed plus fixed seconds a stop. Empty.
- Until landings 7 and 8 the figures are today's: Train 160 km/h and 160 riders, grades from an 8 m level. That is right, it is what the game does then.

## Strings for Anita's review

New unless marked. Column names are the sketch's, which she worded.

- Titles: `Speed and capacity`, `Cost`, `Track` (reused)
- Columns: `Top speed`, `Acceleration`, `Stop dwell`, `Stop adds`, `Turning`, `Average speed, stops this far apart`, `Riders per car` / `at crush`, `Longest`, `tph` / `each way`, `Riders per hour` / `each way`, `10 cars for trains`, `Track per km`, `Station`, `Vehicle`, `Running cost` / `per km, 100 riders`, `Track upkeep` / `per km per day`, `Station upkeep` / `per day`, `Fare`, `Max grade`, `Tightest curve`, `Levels`, `Runs on`
- Cells: `12 cars`, `4 sections`, `1 bus`, `1 boat`, `Free`
- Rows: `Metro`, `Intercity`, `Train`, `High speed`, `Tram`, `Monorail`, `Small ferry`, `Ferry`, `Large ferry` (reused), `Bus`, `Articulated bus`, `BRT`, `Bus on a busway`
- Runs on: `Regular track`, `High speed or regular track`, `Streets, tram track, regular track`, `Monorail track`, `Streets`, `Streets, with bus lanes`, `Busway`, `Water`
- Key at the top: `Follows the country's prices` (globe), `Against the other modes: worst, best`
- Hovers, only where the name can't say it: Stop adds `Time each stop adds to a trip`; tph `Trains per hour on plain double track`; Track per km `Double track`; Station `With 200 m platforms`; Vehicle `One car, tram section, bus or boat`

The sketch's hovers that told how a number was worked out are dropped (her rule of 10-30). The builder greps for a name before adding it. No changelog item before 0.6.

## Production files

- `trainworld/sim/src/app_tables.rs#*`
- `trainworld/sim/src/track/params.rs#*`
- `trainworld/app/src/game/trackSpecs.ts#*`
- `trainworld/app/src/game/modeFigures.ts#*`
- `trainworld/app/src/ui/ModesSheet.tsx#*`
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/messages/ar.json`
- `trainworld/app/src/i18n/messages/ca.json`
- `trainworld/app/src/i18n/messages/de.json`
- `trainworld/app/src/i18n/messages/es.json`
- `trainworld/app/src/i18n/messages/fr.json`
- `trainworld/app/src/i18n/messages/id.json`
- `trainworld/app/src/i18n/messages/it.json`
- `trainworld/app/src/i18n/messages/ja.json`
- `trainworld/app/src/i18n/messages/ko.json`
- `trainworld/app/src/i18n/messages/pl.json`
- `trainworld/app/src/i18n/messages/pt.json`
- `trainworld/app/src/i18n/messages/ru.json`
- `trainworld/app/src/i18n/messages/tr.json`
- `trainworld/app/src/i18n/messages/zh-Hans.json`
- `trainworld/app/src/i18n/messages/zh-TW.json`
- `trainworld/app/src/i18n/sources/ar.json`
- `trainworld/app/src/i18n/sources/ca.json`
- `trainworld/app/src/i18n/sources/de.json`
- `trainworld/app/src/i18n/sources/es.json`
- `trainworld/app/src/i18n/sources/fr.json`
- `trainworld/app/src/i18n/sources/id.json`
- `trainworld/app/src/i18n/sources/it.json`
- `trainworld/app/src/i18n/sources/ja.json`
- `trainworld/app/src/i18n/sources/ko.json`
- `trainworld/app/src/i18n/sources/pl.json`
- `trainworld/app/src/i18n/sources/pt.json`
- `trainworld/app/src/i18n/sources/ru.json`
- `trainworld/app/src/i18n/sources/tr.json`
- `trainworld/app/src/i18n/sources/zh-Hans.json`
- `trainworld/app/src/i18n/sources/zh-TW.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-building.md`

## Size and order

About 260 lines plus text, 90 min, Sonnet: the sketch and this table settle what it shows. Not beside T-7998 or T-7999 (same generated file). The wiki's mode pages are not in it; they come with 0.6, when the switch goes.

## Test and run

- The generated file's own test (`track_specs_file_is_current`) covers the new columns. No other unit test.
- Once, by script in the scratch folder: the generated averages, stop times and vehicles an hour against `modes-sheet.txt` for types whose numbers are the same in both (monorail, the three boats, high speed's "today" row), within 1. A bigger gap means one of the two is wrong: say which.
- Typecheck, Rust tests. One game run with `?channel=next`: the window light and dark at full width, at 375 px wide scrolled halfway, and with miles; a box ticked there still adds its icon; a fare changed in the Money tab shows in the Fare column. One look at the published window: as on master.
- Budget row: UI, plus Rust tests.

**Done when** the window under the next rules shows the sketch's three tables for every mode the game has, each figure from the game's own tables, and published play is as on master.
