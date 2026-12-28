# T-8002: the Modes window shows every mode's figures

**Call made mid-build, 12-28 07:23 (orchestrator, to t8002):** Maglev (tw/t7999, still being edited in its tree) and you now change the same three files: game/format.ts (wearRate takes a TrainType: the same line in both, fine), game/trackSpecs.ts and ui/trackPrice.ts. Maglev lands first and owns ui/trackPrice.ts: its hover fix there reads each kind's wear through wearRate. Leave trackPrice.ts as master has it unless your window can't work without a change there, and in trackSpecs.ts add only what your window reads. No answer needed; I tell you when maglev is on master and you rebase.

**Call made mid-build, 12-28 07:25 (orchestrator, to t8002):** You stopped at the right place. The simulation and your generator are right, the plan's numbers were not: $48M and $58M are an 80 m monorail station (0.4 + 0.6 x 80 / 200 = 0.64 of $75M and $90M), which the sketch used. The plan's rule stands (200 m or the kind's longest if shorter; monorail's longest is 120 m), so the expected values are $57M and $68.4M, shown rounded as the window rounds the others. The platform length a price is for must be readable in the window: if the plan's column title says 200 m, a shorter kind's cell needs its own length, in the plan's way if it has one, else in the cell's hover. If any other figure differs from modes-sheet.txt for the same kind of reason, the game's table wins: list it with both values in the report and go on. Finish the window, CSS, phone, pictures (light and dark, beside the sketch), typecheck, gates and the tests as briefed. A finished tree says Code written, Fate: done.

**Call made mid-build, 12-28 07:32 (orchestrator, to t8002):** The code review runs beside you (Neon); its findings reach you as an answer. Go on now with what it doesn't hold up: typecheck, gates, the probe in the browser and the pictures. Pictures into artifacts/trainworld/scratch/t8002/: the whole window light and dark on a computer (sheet-light.png, sheet-dark.png), the phone (sheet-phone.png), and one hover with a platform length; put the sketch beside the light one and list what differs. Check by hand in the game: open from the gray plus, tick and untick a mode, the track bar follows, close, open again, and the figures of one metro, one bus and one ferry against what their own panels say. No full Rust suite in your tree: the cloud runs it with the round. Take checks/t8002-probe.mjs out before the report. Then Code written again with the strings as they are shown.

**Call made mid-build, 12-28 07:37 (orchestrator, to t8002):** Neon's code review (artifacts/trainworld/review/t8002-T-8002-code-written-20261228073235476716-neon.md): all four findings are to be built, before the final pictures. (1) app_tables.rs: stopAddsS and perHour use limit, not v. (2) The platform length hover is one message with the length as a value, 'Platforms of {length}', only where a kind's length is shorter than the column's 200 m, BRT included. (3) Screen reader words for the train, rider and country price icons, levels a mode can't have hidden from it, and the scrolling tables reachable by keyboard. (4) The speed hover: 'Buses in town, faster in open country', no period. New hidden words need all 16 languages too. No answer needed.

**Call made mid-build, 12-28 09:31 (orchestrator, to t8002):** Maglev (T-7999) is on master and your tree is rebased on it (I did it; docs/ui-building.md is merged, trackSpecs.ts is master's version and stale). Finish the task: 1. sim/src/app_tables.rs: the train row has one more field, so its line break belongs before field 13, not 12; then write trackSpecs.ts again with agent_cargo.py test write_track_specs --ignored. 2. Take over the rail fare per kind and the world-price field. 3. Maglev's row in all three tables, and what your plan says about it: the running-cost cell of maglev has the hover 'The same in every country' and no globe there. That string goes through i18n in all languages. 4. The figures table and its tests again; New modes' calls at the top of the plan count over the text. 5. Monorail still says 160 riders a car: leave it, T-8137 changes it after you. 6. New pictures light, dark and phone, with maglev, from your own page server; open them. Gates, typecheck, app tests, held saves only if a save field changed. Full Rust tests are GitHub's. Fate: done.

**Call made mid-build, 12-28 10:18 (orchestrator, to t8002):** Anita saw the finished window: 'modes window looks fine.' One text changes: 'Follows the country's prices' becomes 'Scales with country's income', her words, in all 16 languages. The review (artifacts/trainworld/review/t8002-T-8002-code-written-neon.md) says the model is the simplest that works and ends FIX. Do these: (1) BRT and busway platforms are 40 m, from BRT_STATION_PLATFORM, so the hover is right and the number has one source. (2) The 'Bus on a busway' row is a BRT line at BRT stations throughout, as its fare and station prices already are: stop dwell 18 s, stop adds 25 s, and the averages from those. (3) Color ranks go by the value shown, in km and in miles, so two cells that read the same have the same shade. (4) Ground cost of a new BRT route is the route's and the lanes' together, as Construct charges. (5) Running cost per 100 riders divides by the unrounded room, as the simulation does. (6) T-7999 is on master, so use trackPrice.ts's own function for the track price instead of repeating the formula, and drop the unused cls. Leave finding 3 (no extra mark on maglev's cell). Run typecheck, the app tests you ran before, gates, and make sheet-light.png again. List every figure that changed, old and new. No full Rust run. Fate: done.

**Call made mid-build, 12-28 14:17 (orchestrator, to t8002):** The cable car (T-7883 stage 4) is on master, 04d2f0c25. First move your tree onto master: node trainworld/checks/agent-tree.mjs rebase t8002, and continue t8002 after settling a conflict. BRT and the cable car meet in four files; settled versions are in the tree stack27 (git -C .tw-trees/stack27 show HEAD:<path>, or its working copy): the platform from BRT_STATION_PLATFORM with station_price LevelSteps(2.0), holdsTrack before train_figures with the line break at 14, and 'Cable car' in the mode list in docs/ui-building.md. Generate trackSpecs.ts again with write_track_specs, don't merge it by hand. Then one fix. Your comparison tables take every train type, so the cable car gets a row, and train_figures in sim/src/app_tables.rs gives it 45 cabins an hour (3600 / (section time + braking)). The game lets cabins run 12 s apart (params.rs near 963), which is 300 an hour. Take the closest spacing from the train type's own figure where it has one, so the table and the game can't differ, and look for the same slip in the other figures. Check the cable car's whole row by hand (average speeds, seconds added per stop, price per cabin) against what the game does. One new picture of the window with that row, full path. Then report with Fate: done.

New modes, landing 15 part 2, second half (notes/T-7581-plan.md). Written 12-27 by reading master 156d74de4; nothing was run. Checked 12-27 (notes/T-8002-check.md): the simplest model; its fixes are folded in. After T-8001 (boxes) and T-7997 (which follows T-7996): the upkeep columns are theirs. T-7998 and T-7999 may land before or after: their modes come in through the tables.

Hers: 12-24, one player-facing table that "lays out all the values, colors values by how good they are"; 12-26, "we can probably have the choose modes panel and the table / modes sheet be the same thing", then "yep that looks great". The sketch she said yes to: `artifacts/trainworld/scratch/t7581/modes-sheet.png`.

## The rule

**Every figure in the window is read from the table the game itself plays by.** No figure is typed into the window, so a later change to a train's numbers (landing 7) or to levels and ramps (landing 8) changes the window with no edit here.

## What a player gets

**Order, changed 12-27: after T-7795** (the switch goes, notes/T-7795-plan.md). There is one set of rules and one table, on 8800's ordinary page.

The gray plus in the track bar (T-8001) opens the wide window of the sketch: three tables one under the other (Speed and capacity, Cost, Track), the rows grouped as now, each figure shaded from worst (red) to best (green) against the other modes. The boxes stand before the names in the first table only. They take the small window's place: its list goes. Published play has no gear, so it never opens the window.

**Rows**: Metro, Train, Intercity, High speed; Tram, Monorail, then Rubber-tired metro and Maglev when they exist; Bus, Articulated bus, BRT, Bus on a busway; Small ferry, Ferry, Large ferry. Modes not ticked show their figures too: that is how a player picks. The sketch's two "today" rows were for her alone and are not built. No cable car until it exists.

**Columns** as the sketch has them, with where each comes from:

| Column | From |
|---|---|
| Top speed, Stop dwell, Turning, Longest | `TRAIN_TYPES`; buses step 1 |
| Acceleration; Stop adds; average speed at 1, 5 and 20 km; trains per hour | new, step 1. Empty for buses: acceleration. Empty for buses and boats: trains per hour, and riders per hour with it |
| Riders per car, at crush | `capacity()` times `ridersScale`; buses `BUSES` |
| Riders per hour | trains per hour x riders x 10 cars, or the longest if shorter (hers) |
| Track per km at 0, +1, -1 | `TRACK_SPECS`, as `trackPrice.ts` works it out; bus routes from the money state |
| Station at 0, +1, -1 | new, step 1; ports from the money state |
| Vehicle | `fleets.ts` `price` |
| Running cost per km, 100 riders | the type's two running rates, at the same 10 cars |
| Track upkeep, Station upkeep | T-7997's and T-7996's rows, in game day money: "$15k + $50 /train", "$10k + $10 /rider" (hers, 12-24, twice discussed: it stays so) |
| Fare | the multiplier the player has set for the kind (`lineFareMul` with no line of its own); hers: "that would have to reflect what the player actually set" |
| Max grade, Tightest curve, Levels | new (step 1), `minRadius`, `lowestLevel` |
| Runs on | text |

Prices are the ones before a country's factor, as the Money tab's hovers give them. The globe marks the columns that follow the country: running cost, both upkeeps, fare.

## Steps

1. **What the page doesn't have yet is generated beside the rest**, by `app_tables.rs` into trackSpecs.ts, from the simulation's own functions, never a second copy of the sums in TypeScript.

   **A train type**, boats included: `accel`; `averageKmh` for stops 1, 5 and 20 km apart and 0.5, 3 and 12 miles apart; `stopAddsS`; `perHour`.
   - One hop is `profile::run` over flat straight track at the type's top speed, capped by its own track's. `run` ignores the dwell at the last stop, so the hop's time is its time plus one `dwell_s`.
   - `stopAddsS` is that time for a 100 km hop minus 100 km at top speed. It has to be long enough to reach top speed and stop again: 600 km/h takes about 42.5 km.
   - `perHour` is 3600 over (`section_s` + top speed / `SIGNAL_BRAKE`), the spacing capacity.rs uses. `section_s` is the track's, so a match over every type says which track it is: tram track for a tram, none for a boat, and no `perHour` then.

   **A track kind**: `grade` (`LEVEL_H` / `ramp_floor`), and `stationM` at 0, +1 and -1, none below the kind's `lowest_level`.
   - The platform is 200 m or the kind's longest if shorter (`200.min(platform.1)`). `station_cost_k` doesn't cut it itself: at 200 m a monorail station comes out at $75M, and at its longest, 120 m, it is $57M.
   - `station_cost_k` reads the rules of the thread it runs in, and the generator writes both sets. Its body moves to a helper that takes the `&TrackSpec`; `station_cost_k` calls that with `kind.spec()`.

   Both of these go through `row()`, so they land in the one generated table (T-7795). A list in a column works there.

   **Buses** have no row in either table, so theirs is one constant of its own, `BUS_FIGURES`, for a bus on streets, in bus lanes and on a busway:

   | | Speed in town, slowest to fastest | A stop adds | Stop dwell |
   |---|---|---|---|
   | Bus, Articulated bus | `bus_kmh_at(CAR_CITY_KMH, BUS_LANE_KMH)` to `road_speeds()[1]`: 25 to 52 | `BUS_STOP_S`, 28 | `STREET_DWELL_S`, 20 |
   | BRT | the same two with `lane_kmh(true)`: 35 to 52 | `BRT_STATION_STOP_S`, 18 | the same 18: it stands no longer than the stop takes |
   | Bus on a busway | `BUSWAY_KMH`, 60 | `BUS_STOP_S` + `BUSWAY_STOP_EXTRA_S`, 35 | 20 |

   All four turn in `BUS_TURN_S`, 2 minutes. An average over d km is d / (d / speed + what a stop adds), at both ends of the range. In open country buses go faster (a busway up to 93 km/h, `busway_range_kmh`); the column says it is the speed in town, on one footing for all four.
2. **game/modeFigures.ts**, new: the list of rows, the list of columns, and the shade.
   - A row is a train type (its mode through T-8001's `MODE_OF_TYPE`) or one of the four buses, the only rows listed by hand.
   - **Tram is one row over two kinds of track.** Its ground price is a range, street to own track ($7.5-37M), and so is its flat upkeep ($11-25k); above and below ground the two cost the same. The rest is the tram track's.
   - **Bus on a busway** shows its stations' real prices at +1 and -1, which the sketch left empty. A BRT station's price is `TRACK_SPECS.busway.stationM[0]`: it isn't in the money state. The money state has the bus route's and the bus lanes' prices and upkeep, and the port's.
   - **Better high**: top speed, acceleration, the averages, riders per car, riders per hour, max grade. **Better low**: stop dwell, stop adds, all prices, running cost, both upkeeps, tightest curve. **Not shaded**: turning, longest, trains per hour, levels, fare, runs on.
   - The shade is a value's place among the column's different values, by rank (the sketch's `scores`), so one far-off value doesn't flatten the others. A range goes by its first number; an upkeep by its flat part.
3. **ModesSheet.tsx**: its list is replaced by a `<table>` for each of the three. `Box`, the group's box and "Your game already has some" stay as they are. Everything with a unit goes through format.ts: km/h or mph, `distUnit()` in the headings of prices and upkeep, `shortLength` for curves and the 200 m platform, the shown currency; the averages are the list for the unit in use. Acceleration stays in m/s² everywhere.
4. **Look**, as the sketch: the game's tokens, 12 and 14 px, square corners, no lines between rows; the shade is `--good` or `--bad` mixed into the ground, 38% at most, so the figures stay readable light and dark. The figure itself is always there, so nothing depends on telling red from green. Level chips as the level buttons draw them. `width: min(1080px, window - 40px)`.
5. **Narrower than that, a phone included**, each table scrolls sideways and its first column stays: `position: sticky; inset-inline-start: 0` as the timetable's hours have it, so right-to-left languages work; a solid `var(--bg)` behind it, or the figures show through; and at most 40% of the window's width, names wrapping, so a long German or Russian name leaves room for the figures.

Derived state: none. The figures are worked out when the window is opened.

**Maglev and the globe.** Its running cost is the same in every country (T-7999), so the globe over that column isn't true for its cell. Whichever of the two tasks lands second gives that cell the hover `The same in every country`.

## Told to Anita with the picture, once it is built, in one message

What differs from the sketch she said yes to, and why:
1. Buses and ferries have no trains per hour and no riders per hour. The sketch's 60 was my own round number; the game has no such limit.
2. Buses have no acceleration: they run at the street's speed plus fixed seconds a stop.
3. `tph` is written out, `Trains per hour`, as the game's text rules have it.
4. Runs on: `Monorail track` where the sketch said "Monorail beam", as the game calls it.
5. The key by the globe is shorter: all of upkeep follows the country now, not a part.
6. The hovers that told how a number was worked out are gone (her rule of 10-30).
7. No cable car until players can build one (T-7883's row in the type table alone doesn't put it here), and none of the two "today" rows, which were for her. Until landings 7 and 8 the trains, grades and tram stops have today's figures.
8. New figures the sketch lacked or had otherwise: ferries' and buses' turning; BRT's stop adds 18 s, not 28; a busway's stations above and below ground; tram's upkeep as a range.
9. A monorail station is $57M on the ground and $68M raised, where the sketch had $48M and $58M: those were for an 80 m platform, and the window prices each kind's longest up to 200 m, which for monorail is 120 m. The game's prices haven't changed.

## Strings for Anita's review

New unless marked. Column names are the sketch's, which she worded.

- Titles: `Speed and capacity`, `Cost`, `Track` (reused)
- Columns: `Top speed`, `Acceleration`, `Stop dwell`, `Stop adds`, `Turning`, `Average speed, stops this far apart`, `Riders per car` / `at crush`, `Longest`, `Trains per hour` / `each way`, `Riders per hour` / `each way`, `10 cars for trains`, `Track per km`, `Station`, `Vehicle`, `Running cost` / `per km, 100 riders`, `Track upkeep` / `per km per day`, `Station upkeep` / `per day`, `Fare`, `Max grade`, `Tightest curve`, `Levels`, `Runs on`
- Cells: `12 cars`, `4 sections`, `1 bus`, `1 boat`, `Free`
- Rows: `Metro`, `Intercity`, `Train`, `High speed`, `Tram`, `Monorail`, `Small ferry`, `Ferry`, `Large ferry` (reused), `Bus`, `Articulated bus`, `BRT`, `Bus on a busway`
- Runs on: `Regular track`, `High speed or regular track`, `Streets, tram track, regular track`, `Monorail track`, `Streets`, `Streets, with bus lanes`, `Busway`, `Water`
- Key at the top: `Follows the country's prices` (globe), `Against the other modes: worst, best`
- Hovers, only where the name can't say it: Stop adds `Time each stop adds to a trip`; Top speed `Buses: in town. They go faster in open country.`; Trains per hour `On plain double track`; Track per km `Double track`; Station `With platforms of 200 m, or the longest if shorter`; Vehicle `One car, tram section, bus or boat`

`km` and `200 m` in these are the shown unit, never typed text. The sketch's hovers that told how a number was worked out are dropped (her rule of 10-30). The builder greps for a name before adding it. No changelog item before 0.6.

## Production files

- `trainworld/sim/src/app_tables.rs#*`
- `trainworld/sim/src/track/params.rs#*`
- `trainworld/sim/src/track/cost.rs#station_cost_k`
- `trainworld/sim/src/track/bus.rs#road_speeds`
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

About 260 lines plus text, 90 min, Sonnet: the sketch and this table settle what it shows. Not beside T-7998 or T-7999 (same generated file). The wiki's mode pages are not in it; they come with 0.6.

## Test and run

- The generated file's own test (`track_specs_file_is_current`) covers the new columns. No other unit test.
- Once, by script in the scratch folder: the generated averages, stop times and trains per hour against `modes-sheet.txt` for types whose numbers are the same in both (monorail, the three boats, high speed's "today" row, the plain bus), within 1, and monorail's station at $57M and $68.4M (the sketch's $48M and $58M are for 80 m). A bigger gap means one of the two is wrong: say which.
- Typecheck, Rust tests. One game run: the window light and dark at full width, at 375 px wide scrolled halfway, and with miles; a box ticked there still adds its icon; a fare changed in the Money tab shows in the Fare column. The light picture at full width goes to the orchestrator for Anita.
- Budget row: UI, plus Rust tests.

**Done when** the window shows the sketch's three tables for every mode the game has, each figure from the game's own tables.
