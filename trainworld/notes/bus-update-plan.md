# The bus update (planned 2027-01-01 against master a3bb474fd)

Anita, 12-31: "lets do all the bus changes at once so people only get their buses messed with once." Tasks: T-8317, T-8318, T-8319, T-8320, T-8727, T-8730, T-8595, T-7723.
Updated 01-01 after her yes to all six changes in T-8320 and two wishes: bus depots, and deleting all stops but the ends.
Planned by reading, plus a copy of the speed formulas run on 632 bus lines from 12 saves (`scratch/busplan/whole.py`, `best.py`). Nothing was built or played.

## 1. What a player sees
- **A bus goes as fast as its road, and each stop costs time.** Streets are 25 km/h in town and up to 50 outside; motorways 35 in town and up to 70 outside. How far the next stop is no longer matters. City buses top out at 70 (today an empty road gives up to 94).
- **You can see why a line is slow.** The hover on a line's average speed gives its minutes on streets, on motorways and at stops. The speeds on the map while drawing are the real ones.
- **Two new buses.** Double decker: more riders, longer stops. Coach: up to 100 km/h, a seat for everyone, a minute at each stop. Articulated and standard buses keep their size and price.
- **Hills slow the roads.** Main roads and highways take 1.5 times as long in high hills and 2.5 times in mountains, for cars and buses, so trains, trams and cable cars there get more riders.
- **Laying stops.** A click while drawing is a stop. Stops can be dragged, added and deleted one by one, and one button deletes all but the ends. Switching to Manual keeps the stops (`T-8320-plan.md`).
- **Bus depots.** Draw one like a station building. Lines that end within 2 km keep their buses there, and those buses cost 5% less to run (`bus-depots-plan.md`).

Changelog, draft:
- changed bus speeds: a bus goes as fast as its road, and each stop costs 28 seconds
- lowered the top speed of city buses to 70 km/h
- added double deckers and coaches
- a bus line's average speed has a hover with its time on streets, on motorways and at stops
- driving is slower in high hills and mountains, for cars and buses
- clicks while drawing a bus line are stops
- drag bus stops to move them, or delete them one by one
- switching a bus line to Manual keeps its stops
- delete all of a bus line's stops except the ends with one button
- added bus depots: buses of lines that end nearby cost a bit less to run

## 2. The landings

| # | Task | What | Minutes | Needs | Moves existing lines |
|---|---|---|---|---|---|
| 1 | T-8318 | Double decker, and one table of bus types. Plan ready: `T-8318-plan.md` | 80-90 | her answer on the figures, before it lands | no |
| 2 | T-8320, T-8727 | Laying stops, five landings in this order: Manual keeps its stops and the delete button (45), a click is a stop (90), dragging (90), clicking in Edit route (45), Delete (30). Plan ready: `T-8320-plan.md` | 300 | its plan check | no |
| 3 | T-8730 | Bus depots: the simulation (90), then placing and panels (90) in the same round, then buses drawn inside (60). Plan ready: `bus-depots-plan.md` | 240 | 1, and her answer on the figures | no, until a player builds one |
| 4 | T-7723 data | Each zone's share of high hills and of mountains, in the packs (world data's) | 60, and a 30 minute run | the last data pass | no, the game ignores it |
| 5 | T-7723 prep | One function for a drive's minutes in place of the copies in seven files. Same figures to the bit | 50 | `wayback` landed | no |
| | | **Everything below moves existing lines or their riders** | | | |
| 6 | T-8317 | The speed rule, in the simulation (T-8595 is part of it) | 80 | 1 | **yes** |
| 7 | T-7723 buses | Hills in the new bus speed function | 45 | 4, 6 | **yes** |
| 8 | T-7723 cars | Hills in the demand model | 60 | 4, 5; same round as 7 | **riders** |
| 9 | T-8319 | Coach, and seats as a column of the table | 90 | 1, 6 | no |
| 10 | T-8317 | The hover on average speed, the Modes window, the wiki, 15 languages | 60 | 6 | no |
| 11 | - | Measure once (section 3) and tune | 60, and the runs | all | - |
| 12 | T-8320 | Roads with separate sides (change 6). Last, and the one that can wait for a later update | 60 to plan, 90 or more to build | 2, played | no |

The minutes are guesses from T-5565 (340 lines) and T-7840 (102 minutes).

**Keeping the movers back: by order.** 1 to 5 and 12 land on master as they are ready. 6 to 10 land one after another, and only once the update before this one has its release branch. Repairs to live players start from the released commit, so master may then hold the new speeds.
- No switch: it would keep two speed rules side by side, and every landing would have to be tested with both.
- No waiting tree: `tbus` is 445 commits behind after one day.
- If 1 goes out in an earlier update, no old line changes. Double deckers bought before landing 6 then drop from 94 to 70 on empty motorways, as all buses do.

**T-8595 as its own landing should be dropped.** It was a small step for 0.6. Landing 6 deletes the code it mends, and both would reach players on the same day.
Keep its test cases for landing 6 (40 km of dense street at 25; a motorway keeps its speed) and don't land its changelog item (`tbus-1`).

**Landing 9 needs more than a table row.** Everyone on a coach sits, and the demand model works seats out as a fixed share of any vehicle; only cable cars are excepted, by name. Seats and the 100% load become columns of the table, the cable car's exception goes, and the double decker gets its real 86 seats (24 until then).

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

## 4. The older plans

**T-8317-plan.md.** The rule and its figures hold; the two landings don't.
- Landing 1 is dropped (above). Landing 2 becomes 6 and 10 here, since the rule plus the texts is over 90 minutes.
- "The top speed is one figure on `BusSize`" becomes a column of the table from landing 1. `Pace` learns the bus type there; landing 6 adds the top speed, also where the drawing tool reads speeds (`wasm/bus.rs:640`).
- Its line numbers in `bus.rs`, `streets.rs` and their tests are still right (neither file changed since). `service/build.rs` and the Modes window did: search again. The Modes window's bus hover has been worked on since; read it before deleting it.
- It doesn't know about hills. Leave one place in the speed function where landing 7 divides.

**T-7723-plan.md.** The strength, the data half and the cars half hold. **Its bus half is void once landing 6 is in**: `bus_kmh_at`, `bus_trunk_kmh`, `car_main_kmh`'s bus use, `CAR_TRUNK_KMH` and the highway middle, which it edits, are what landing 6 deletes.
- New bus half: in the one function, divide the street's or motorway's speed by the hill factor, then apply the floor (25, BRT 35; motorway 35 and 49), then the bus's top speed. A busway keeps its speed. In open mountains a street goes from 50 to the floor of 25 and a motorway from 70 to 44.
- So "the first and last 2 km are unchanged" holds for cars only. Without the distance from a stop a bus has no such stretch, and sparing streets would leave a bus at 50 where a car does 35. An out of town line with close stops gets slower in hills too, about 29% longer than today in open mountains with a stop every 400 m.
- "A bus doesn't pass a car because of its floor" is no longer true for BRT on a mountain motorway (49 against 44). It has its own lanes, so that is fine.
- Split the cars half in two (5 and 8): its own estimate is 100 minutes.
- **The strength is settled at 1.5 and 2.5.** TASKS.md still says "with a softer figure than planned", and the ask log has "a slight change, not super aggressive" (09:06). She took that back at 09:20 ("ok maybe we can do full first version ... itll be tunable anyways") and chose the map's classes at 10:17.
- Its own open point stands: two flat ends with hills between get nothing. That is a known gap, not a reason to wait.

**The design page (`scratch/busdesign/index.html`).** The double decker's price and size are out of date after research/bus-types.md (question below). The coach's figures stand: 55 seats, 60 s a stop, $0.7M, $6 a km, 100 km/h. bus-types.md didn't cover coaches.

**T-8320 and the depots.** Both move no existing line by themselves, so they can land before the movers. Two places touch: the bus line panel (`BusInspector.tsx`) and `toolDelete.ts` change in both, so laying stops goes first. Depots and landing 1 both change `wasm/money.rs`, a few lines each.
If time runs short: T-8320's first landing (45 minutes) helps every player with a bus, drop wide roads first, then the buses drawn inside depots. T-8320 has two notes that look like plans (`-design`, `-plan`), so its task needs `Plan: notes/T-8320-plan.md`, and T-8730 needs `Plan: notes/bus-depots-plan.md`.

**Files other open work changes too**

| File | Landings here | Open trees and tasks |
|---|---|---|
| sim/src/track/bus.rs, streets.rs | 1, 2, 6, 7 | stack104, stack105, t4248 (old, kept trees) |
| sim/src/demand/kernel/mode.rs, demand/api/pass.rs, demand/network.rs | 1, 5, 8, 9 | wayback |
| sim/src/track/service/build.rs | 1 | stack172; the passing work (T-8652, T-8704, T-8699) |
| sim/src/track/params.rs | 1 | wikipass |
| app saveFile.ts, protocolEdits.ts, protocolState.ts | 1 | takingturns, platarrows, t8438 |
| app clockState.ts | 1 | t8438 |
| app i18n/messages/en.json, docs/track-and-service.md | 1, 6, 10 | most trees |
| app busDraw.ts, BusInspector.tsx | 2, 3, 10 | none now |
| app protocolEdits.ts, turn.test.ts, StationInspector.tsx | 2, 3 | takingturns |
| pipeline/, checks/pack_gate.py | 4 | world data's runs |

## 5. Questions for Anita
**Double decker figures.** The real ones, looked up: a double decker costs about 1.5 times a normal bus, not less, and nothing says it is slower. So I'd give it Mexico City's 130 riders, the same price as an articulated bus ($0.9M, which holds 120), $7 a km to run
against $8, and 40 seconds at each stop against 28. It is then the best bus on busy lines with few stops, and articulated stays best where stops are close. OK? I'd say yes, and tune it after you have played with it.

Not asked, because she has answered: the speed rule, 70 and 100 km/h, the coach's figures "in general" (12-31), hills and their strength (01-01). Laying stops has her yes (01-01). The depots' own figures are in `bus-depots-plan.md`: 5% saved, 2 km, $0.2M a bus. Her yes is needed again for the release.
