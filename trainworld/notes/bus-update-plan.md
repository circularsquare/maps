# The bus update (planned 2027-01-01, landings and places checked again on master e712a47eb)

Anita, 12-31: "lets do all the bus changes at once so people only get their buses messed with once." Tasks: T-8317, T-8318, T-8319, T-8320, T-8727, T-8730, T-8595, T-7723.
Updated 01-01 after her yes to all six changes in T-8320 and two wishes: bus depots, and deleting all stops but the ends. Updated again that night: 0.6 is out, so landings that move existing lines go onto master as soon as they are built, and every landing has its plan. 0.6.1 has no date and holds no work back (Anita).
Planned by reading, plus a copy of the speed formulas run on 632 bus lines from 12 saves (`scratch/busplan/whole.py`, `best.py`). Nothing was built or played.

## 1. What a player sees
- **A bus goes as fast as its road, and each stop costs time.** Streets are 25 km/h in town and up to 50 outside; highways 35 in town and up to 70 outside. How far the next stop is no longer matters. City buses top out at 70 (today an empty road gives up to 94).
- **You can see why a line is slow.** The hover on a line's average speed gives its minutes on streets, on highways and at stops. The speeds on the map while drawing are the real ones.
- **Two new buses.** Double decker: more riders, longer stops. Coach: up to 100 km/h, a seat for everyone, a minute at each stop. Articulated and standard buses keep their size and price.
- **Hills slow the roads.** Main roads and highways take 1.5 times as long in high hills and 2.5 times in mountains, for cars and buses, so trains, trams and cable cars there get more riders.
- **Laying stops.** A click while drawing is a stop. Stops can be dragged, added and deleted one by one, and one button deletes all but the ends. Switching to Manual keeps the stops (`T-8320-plan.md`).
- **Bus depots.** Draw one like a station building. Buses of lines that end within 2 km drive there when they finish and stand inside, and they cost 5% less to run (`bus-depots-plan.md`).

Changelog, draft:
- changed bus speeds: a bus goes as fast as its road, and each stop costs 28 seconds
- lowered the top speed of city buses to 70 km/h
- added double deckers and coaches
- a bus line's average speed has a hover with its time on streets, on highways and at stops
- driving is slower in high hills and mountains, for cars and buses
- clicks while drawing a bus line are stops
- drag bus stops to move them, or delete them one by one
- switching a bus line to Manual keeps its stops
- delete all of a bus line's stops except the ends with one button
- added bus depots: buses of lines that end nearby drive there when they finish, and cost a bit less to run

## 2. The landings

| # | Task | What | Minutes | Model | Waits for | Moves existing lines |
|---|---|---|---|---|---|---|
| 1 | T-8318 | Double decker, and one table of bus types. `T-8318-plan.md` | 80-90 | started | - | no |
| 2A | T-8320, T-8727 | Manual keeps its stops, and the delete button. `T-8320-plan.md`, as are 2B to 2E | 45 | Neon | 1, T-8607, T-8769 | no |
| 2B | T-8320 | A click is a stop | 90 | Astra | 2A | no |
| 2C | T-8320 | A drag moves a stop | 90 | Astra | 2B, 6 | no |
| 2D | T-8320 | Clicking in Edit route | 45 | Neon | 2C | no |
| 2E | T-8320 | Delete takes out a stop | 30 | Neon | 2D | no |
| 3.1 | T-8730 | Depots, the simulation. `bus-depots-plan.md`, as are 3.2 to 3.5 | 90 | Astra | 1, T-8607 | no |
| 3.2 | T-8730 | Depots, placing and panels | 90 | Astra | 2E, 3.1, T-8769 | no, until a player builds one |
| 3.3 | T-8730 | Door, bays, buses standing inside | 75 | Astra | 3.2 | no |
| 3.4 | T-8730 | Buses drive there and back | 75 | Astra | 3.3 | no |
| 3.5 | T-8730 | Depots: wiki, languages | 30 | Neon | 3.4 | no |
| 4 | T-7723 data | Each zone's share of high hills and of mountains, in the packs (world data's, tree `hillspacks`) | being built, run ready Saturday afternoon | world data's | batch 5's freeze | no, the game ignores it |
| 5 | T-8776 | One function for a drive's minutes. `T-8776-plan.md` | 50 | started | - | no |
| 6 | T-8317 | The speed rule (T-8595 is part of it). `T-8317-plan.md` | 80 | Astra, Opus review | 1 | **yes** |
| 7 | T-7723 buses | Hills in the bus speed. `T-8777-plan.md` | 45 | Astra | 6; its effect needs 4 | **yes** |
| 8 | T-7723 cars | Hills in the demand model. `T-8778-plan.md` | 60 | Astra | 5; its effect needs 4 | **riders** |
| 9a | T-8319 | Seats and the 100% load in each vehicle's own row. `T-8319-plan.md` | 75 | Astra | 1, 8, boardstop's landing round | double deckers only |
| 9b | T-8319 | Coach. Same plan | 60 | Neon | 6, 9a, T-8769 | no |
| 10 | T-8317 | The hover on average speed, the Modes window, languages. Same plan as 6 | 60 | Neon | 6, T-8607, T-8769 | no |
| 11 | - | Measure once (section 3) and tune | 60, and the runs | Astra | 1, 4, 6 to 10 | - |
| 12 | T-8320 F | Roads with separate sides. No plan yet; can wait for a later update | 60 to plan, 90 or more to build | settled in its plan | 2E, played | no |

The minutes are guesses from T-5565 (340 lines) and T-7840 (102 minutes).

**Side by side.** Four rows that can each go on while the others do; inside a row, one after another:

| Row | Order | Files |
|---|---|---|
| Riders | 5, 8, 9a | `sim/src/demand/`; 9a also the vehicle tables |
| Speeds | 6, 7, 9b, 10 | `track/streets.rs`, `Pace` in `track/bus.rs`, then the bus panel |
| Stops, then depots | 2A to 2E, 3.2 to 3.5 | `busDraw.ts`, the tools, `BusRoute` and `plan_by` in `track/bus.rs` |
| Depot simulation | 3.1 | `track/building.rs`, `track/net/`, `wasm/buildings.rs` |

- 1 and 5 share no file and are being built now. They were the only two that could start before T-8607 and T-8769.
- Right after 1: **6, 8 and 3.1**. 8 and 3.1 share no file. 6 and 8 share `effective_table.rs`, one line each. 6 and 3.1 share only the test file `wasm/bus_tests.rs` and the docs. 2A can join once T-8607 and T-8769 are in: it changes other functions of `bus.rs` and `wasm/bus.rs` than 6.
- The one function two rows both change is `bus_quote` (6 and 2C), so 6 goes first. `hill_x` in `shared/mod.rs` comes with 7 or 8, whichever lands first.
- 9a waits for 8 because both change demand's rules and tests, and for the round with `boardstop`, which changes most of its demand files.
- **An update cut in the middle has either none or all of 6, 7 and 8**, so that old lines change once. 7 without 8 makes a bus slower than a car on the same mountain road.

**T-8595 doesn't land on its own.** Landing 6 deletes the code it mends. Its two test cases are in `T-8317-plan.md`; its changelog item (`tbus-1`) doesn't land.

## 3. What it does to existing lines

| | From the notes and my run on 632 lines |
|---|---|
| Trip time, landing 6 against 0.6 | all lines together -0.6%. 88% stay within 5%; 55 get over 5% faster, 19 over 5% slower |
| The worst | 581N in the Belgrade game, 83 to 103 minutes (+24%). It was 100 before 0.6. 17 of the 19 are in that game, where no route has its motorways marked; redrawing a line marks them |
| By save | San Francisco -1.0% (worst line +11%), Sao Paulo -0.5%, Belgrade -0.7%, Poland -2.0%, all lines together |
| Needed buses | They follow the trip time where a line is set by headway: about even overall, up to a quarter more on the worst line. A line set by number of buses runs less often instead |
| Cost | A bus-km costs the same. By reading: missing buses are bought by the next edit that costs money, $0.6M each, so that edit can look dear |
| BRT | Its "in town" part shrinks a little, 360 to 353 km on the 29 BRT lines scanned, and the upkeep with it |
| Riders and profit | **Not known.** Earlier case: T-7866 made 143 of Belgrade's 231 lines faster, riders +0.9% |
| Hills, buses | **Not known**, no save scanned says which ground its lines are on. If every km of those 632 lines were mountain: +4% in all and +83% on the worst; high hills +3%. Town lines hardly move, as they are at the 25 km/h floor already |
| Hills, everything else | More commutes of 5-60 km by transit: Nepal +39%, Peru +20, Switzerland +13, Austria +12, Italy +9, China +6, Japan +3, US +2. Hong Kong +2, Medellin +7 |

**Measure once, after landing 10**, the released code against the finished one, each with its own data:
- **Belgrade** (`belgrade-df9whrkk-r1-converted`, 231 lines), **Sao Paulo** (`sao-paulo-buses-day207`, 200), **San Francisco** (`san-francisco-day-1386`, 124): 555 of the 632 lines scanned.
- **One hilly game.** After landing 4, count which saves have the most bus route in high hills or mountains and take the top one. Without it the hills half ships unmeasured on buses.
- The two players' saves, for riders on rail. The typical one has a single bus line, so it says nothing about buses.
- Per line: trip time, buses needed, riders, fares minus running cost. In all: riders, profit, how many lines go from profit to loss. Anita gets the worst five lines and the totals before the release.
- Each landing's own figure diff still runs. 1, 5, 9 and 10 must show no line moved.

Related: T-7640 ("bus lines that made money don't suddenly lose it") waits for a player's answer. Look at its save in the same run if it has come.

## 4. What changed in the older plans

- **T-7723-plan.md:** the strength (1.5 and 2.5, settled 01-01) and the data half hold. Its bus half is void, since landing 6 deletes what it edits; `T-8777-plan.md` replaces it. Two things differ for players: bus streets slow in hills too (an out of town line with a stop every 400 m takes about 29% longer than today in open mountains), and BRT's faster floor counts in town only. Its car half is now `T-8778-plan.md`.
- **Hills between two flat ends: settled, they get nothing.** Measured with slope (`T-7723-evidence.md`): 15M people's worth of such commutes against 237M where the rule acts, and the drives there aren't clearly wrong (Dali - Eryuan is 76 minutes in the game and 80 in life; a rule by the line between gives 97). The pairs that raised the question, Dali - Midu and Dali - Binchuan, would gain 4 minutes each of the 33 and 92 they lack; Binchuan's fault is a road far longer than the game's. It would need a figure for every pair of zones.
- **The design page (`scratch/busdesign/index.html`):** the double decker's price and size are out of date (`T-8318-plan.md` has them). The coach's stand.
- T-8320 has two notes that look like plans (`-design`, `-plan`), so name `notes/T-8320-plan.md` at launch, and `notes/bus-depots-plan.md` for T-8730. T-7723 has three: one task each for 7 and 8 avoids that.
- If time runs short: 2A helps every player with a bus. Drop 12 first, then depots as a whole (never depots without the driving buses).

**Files other open trees change too** (trees compared with master, 01-01 late)

| Tree | Landings it meets | Files |
|---|---|---|
| sometracks (T-8607) | 1, 2A, 2C, 3.1, 3.2, 10 | protocolState.ts, clockEdits.ts, clockClient.ts, net.rs, wasm/money.rs, issues.ts, texts, docs |
| turnends (T-8769) | 1, 2A, 2C, 3.2, 9b, 10 | protocolEdits.ts, protocolState.ts, saveFile.ts, clockClient.ts |
| boardstop, in the round next185 | 5, 8, 9a, 1 | demand's api, kernel tests, trip.rs, network.rs; clockDemand.ts and the demand workers |
| walkways | 9a, 3.2 | networkTypes.ts, docs/ui-map.md |
| hillspacks (landing 4) | none | pipeline, pack gate |
| gap178, regionsmap, shares | 8, 9a | pack.rs, demand-rules.md, texts; all 97 commits behind |

## 5. Answered
Anita, 01-01: the depot figures (5%, 2 km, $0.2M a bus), laying stops, hills and their strength. 12-31: the speed rule, 70 and 100 km/h, the double decker and, "in general", the coach. Her yes is needed again for the release. To tell her before then: bus streets slow in hills too, and BRT's speed holds only in town.
