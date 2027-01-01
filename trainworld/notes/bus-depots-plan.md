# Bus depots (T-8730), planned 2027-01-01 against master 5b4069e1d

Anita, 01-01: "u plop a bus depot somewhere and nearby bus routes will have their buses path over to it if their endpoint is close enough and then they will spend the night there [...] each bus that goes to a depot gets slightly lower running cost." Size is capacity, perhaps drawn like a station box; you see which lines could use it, and how full it is; the line isn't drawn to it; very little for the player to do.
Later the same day: "i'd like to see the buses like going off their normal path and driving over to the depot thatd be cute. i just meant like the colored line should not be drawn for that part."
Planned by reading, plus bus counts read from four saves (`scratch/busplan/depots.mjs`, `dep.py`, `leave.mjs`). Nothing was built or played. Fixes from `T-8730-check.md` are in.

**To know first**
- It reverses a decision, for buses only: DECISIONS.md, 2026-11-29, "i dont want depots in the game at all". The orchestrator adds the new line there. `docs/track-and-service.md` line 12 ("no yards, no depots") changes with landing 1.
- Players meet new refusals, all of them a station building's own: 3 to 200 points, an outline that crosses itself, points over 1 km apart, too small, overlapping a depot or station building, not enough money. GOALS.md lists refusals for track and stations only, so no goal changes.
- Buses driving over and standing inside are landing 3, in the same update as 1 and 2, never later: the first depot a player builds has them.
- **About half the buses still vanish as today.** A bus drives to the depot only from a line end in reach (727 of Belgrade's 1,560 go home from one end, 833 from the other). One that stops at the far end disappears there and turns up in the depot.

## 1. The rule
**A bus line that ends within 2 km of a depot keeps its buses there, as many as fit. Each bus in a depot costs 5% less to run.**

| Asked | Rule |
|---|---|
| How near | 2 km in a straight line, from either end stop to the depot's outline |
| Depot too small | The nearest line end goes first, then the next nearest. A line can have part of its buses in |
| Two ends, several depots | Nothing extra: every pair of a line and a depot in reach is taken nearest first, until the line's buses or the depot's places run out. A bus is in one depot at most |
| Ties | Lower line number, then lower depot number |
| A longer bus | One place, like any bus. A place is 100 m2, which fits an 18 m bus and its share of the driveway, so "38/40 buses" always adds up |
| Which buses count | All that the line needs at its busiest, the number the player buys. Constructed lines only |
| A loop | Its one start and end stop |
| The saving | Running cost x (1 - 5% x buses in a depot / buses of the line) |
| Price | $2,000 a m2, a station building's price, so $0.2M a place. Least 1,000 m2 (10 buses) |
| Upkeep | None. Removing it refunds nothing |
| The trip to the depot | Free. The buses are seen driving it (section 4); the line's colour isn't drawn there. Riders, fares and the 5% never read it |

Why nothing simpler works: without a count of places, size would mean nothing, and she asked for it. A player's own list of lines per depot would be one more thing to look after. First come first served would need storing; nearest first is worked out from what is there, and a line added farther away never pushes one out.

**Night today.** Fewer buses do run. A new line has a bus every 8, 15 and 30 minutes, the last from midnight to 6. In Belgrade the middle line runs 17% of its daytime buses at night, in the Sao Paulo save 47%, in the typical save none. Of 431 lines, 3 run as many at night. The saving doesn't read the timetable: a line with night buses saves the same. Only the buses on the map do (section 4).

## 2. Does it pay
World prices, one game day, 5% saving, $0.2M a place.

| Save | Bus lines | Buses | Running cost a day | Best first depot (2 km) | Costs | Saves a day | Paid back |
|---|---|---|---|---|---|---|---|
| typical | 1 | 2 | $0.19M | 1 line, 2 buses, the smallest depot | $2M | $0.01M | about 210 days |
| big | 0 | 0 | 0 | none | - | - | - |
| Belgrade | 231 | 1,645 | $256M | 85 lines, 461 buses | $92M | $3.6M | 25 days |
| Sao Paulo | 200 | 1,581 | $294M | 6 lines, 88 buses | $18M | $0.8M | 22 days |

- A full place pays back in about 22 to 26 days on the two bus saves, a half full depot in twice that. A bus costs $0.6M and $100k to $190k a day to run, so the saving is $5k to $9k a day each.
- Typical and big say little here: they have one bus line between them. A player with two buses should not build one, and nothing tells them to.
- Never a must: with every bus in a depot, running costs fall 5% and nothing else changes. No free money: the price never comes back, and an empty depot saves nothing.
- Reach, tried at 1, 2 and 3 km: the best 8 depots hold 139, 194 and 211 of Belgrade's 231 lines, and 25, 50 and 80 of Sao Paulo's 200. 1 km makes the player hunt for spots; at 3 km one depot takes 108 Belgrade lines.
- These counts share each save's buses out by route length and frequency, so a depot's own number is rough; the totals are the game's.

**Real depots** (from search results, the pages themselves not opened): about 13% of US bus miles carry no riders, mostly trips to and from the garage (2,135.5 million bus miles, 1,861.8 million with riders' service, 2022 Public Transportation Fact Book), which is what a nearer depot cuts. New garages cost about $1.1M a bus in Detroit ($160M, 144 buses) and $1.2M in Winnipeg ($200M, 171), and San Diego's has 170 m2 a bus (10.6 acres, 250). The game's place is smaller and far cheaper; at the real price a depot would take over 100 days to pay.

## 3. What is stored, and what is reused
**A depot is a station building with a mark.** `Building` gets `depot: bool`. The outline, its checks, price, paying at once, adding, reshaping, renaming, removing, copying a network and the frame change all work as they are. A depot has no member stations, so it joins nobody and has no shops, crowd. The game does charge upkeep on a building with no station in it, so both places that do (`net/costs.rs` `upgrade_upkeep_by_node`, `wasm/kept.rs` `extras`) leave depots out.
- Saved: `BLD1` as it is, plus a small block `DEP1` listing which of those buildings are depots, written only when there is one. Needs `sim/save-levels/T-8730.level`. Nothing about lines is saved.
- Old saves have no depots and open unchanged. Shared maps carry depots as part of the save; an older game can't open a save that has one, as with every new block.
- As a station building, a depot is not in the undo history. Removing it asks first.

**One function decides**: `building::housed(ends, needs, depots)` gives rows of (depot, line, buses). The saving, the panel, the line's row and the tag while placing all read it; the tag calls it with the outline under the pointer added.

Derived state: the rows of `housed`, on `Kept` beside its list of building members.
- Worked out again when a building or any bus line's ends or number of buses changed. `LineMoney` has no end positions today, so it gets a bus line's first and last route point; otherwise moving an end that leaves the length alike would go unseen.
- `kept_check` compares the rows with fresh ones.
- Moving line A can push line B out of a full depot, so B's figures must be sent again too. `stateRows.ts` reads all rows of `housed` once per state (one call, which refreshes the kept money first) and adds each line whose number of housed buses moved to `deepLines`, the lines it reads again. The line panel shows that number.
- Recomputing in each `line_run_rates` call would be a pass over all lines for every line.

Edit time: no depot, no work. Otherwise bus lines x depots distances (231 x 8 in Belgrade) and one sort, only on the changes above.

**Trams and trains later:** the rule would carry over (an end in reach, places by length). But a train should reach its depot on track you can see (goal Track 3), so it would need drawn track. Buses only.

## 4. The drive to the depot
**When a bus leaves service at an end near its depot it drives there over the streets, stands inside, and drives back in time for its first trip. All of it follows from the clock and the timetable.**

- **Which buses, and when.** The timetable already says it: each trip knows the next trip of its bus, or that the bus leaves service there (`Service::hand_over`, `nexts` NaN). A trip no bus hands over to is one coming out. No clock hour is written anywhere: a line with no evening service sends its buses home in the evening, and one that thins out after the morning peak does it then too.
- **How many stand inside** at any moment: the line's buses in depots, or its buses not out now if that is fewer. A bus going home drives in if that number rises with it, one starting work drives out if it falls. So a line with 5 of 12 buses in a depot fills its 5 places with the first to go home. With two depots the nearer fills first.
- **The street route** is the bus tool's own (`BusRoads.leg`, from the line's end to the depot, then straight in). The simulation has no streets, so it can't keep the route with `housed`. The page finds it once for each pair of line end and depot, only for a depot in view, one a frame at most, keeps it while both stay where they are and doesn't save it. The way back is the same road.
- **Speed:** the game's town street speed (`busSpeeds`). 2 km is about 5 minutes: 5 s on screen at the slowest clock speed, 1 s at the middle, under half a second at the fastest. The router allows at most 3 times the straight line or 1 km more, so about 15 minutes at worst.
- **Paused** they stand where they are. After a jump of the clock they are where the new time puts them, since nothing is counted from frame to frame.
- **No street reaches the depot:** the bus disappears and appears as today. It still has its place, its saving, and stands inside.
- **On the map:** from zoom 13, where the depot's floor starts. The bus looks as it does on its line, in the line's colour, hidden or faded with it. Not clickable on this stretch.
- **How it is drawn:** as the riders changing trains are (`transferBubbles.ts`): a list made once a game hour, and one draw call where the graphics card places each bus from the time. A bus is one row for each straight piece of its street plus one for its stand. It joins `gameTimeLayers`, so the map keeps moving in an hour with no trips.
- **Cost:** no work on the processor per frame. Counted on Belgrade (1,645 buses): 331 buses start or end service in its busiest 15 minutes, so with every one in a depot about 10,000 small rows in one draw call, if a route has 30 pieces. Sao Paulo: 123. A save with 400 buses is well under either. Landing 3 measures it on Belgrade: frame time with its depots full against the same view with none, in one run. Making the hour's list is the other cost: `line_trips` for housed lines only, 20 minutes past the hour on both sides.

Why nothing simpler works: a straight line over the houses needs no route, and looks wrong. Real trips in the timetable to the depot would change fleets, riders and money.

## 5. Landings

| # | What | Minutes | Builder |
|---|---|---|---|
| 1 | The simulation: the mark, `DEP1`, `housed`, the saving, the quote. No button yet | 90 | Opus |
| 2 | The page: the button, placing, the floor on the map, the panel, the line's row, Delete | 90 | Opus |
| 3 | Buses drive to the depot, stand inside and drive back | 90 | Opus |
| 4 | Wiki, languages | 30 | Sonnet |

All four go out in one update, 1 and 2 in one round and 3 right after. If 3 is late, the update waits or depots do.

**1.** `building.rs`: the mark; `refusal` skips "no built station" for a depot only; `members` of a depot is empty; `housed`. `wasm/buildings.rs`: `add_building` and `building_quote` take the mark (a new outline has no id to read it from); the quote also gives lines in reach, their buses, and its rows from `housed`; a reader for all rows. `net/costs.rs` and `wasm/kept.rs`: no upkeep on a depot; `kept.rs` keeps the rows. `wasm/money.rs` `line_run_rates`: one more factor, from the kept rows, so it becomes `&mut self` and asks for fresh kept money first, as `upkeep` does.
That changes `run_hour` in `wasm/tests/util.rs` and its callers (bus, balloon, ferry, `t1071`, fleet, blueprint and ground tests), and the `Building` literal at `tests/util.rs:950`.
Tests must not raise the count of track tests no rule names, so their cases go into tests already there:
- `building.rs` `inside_and_gaps`: `housed`, nearest first, a full depot, a line split over two and never counted twice
- `wasm/buildings.rs` `station_upgrades_passages_and_buildings_pay_upkeep_shared_by_the_lines_stopping_there`: a depot pays none and joins no station; `each_refusal`: a depot needs no station; `buildings_outlive_their_stations_and_ride_in_the_save`: a depot round trips, and a save without one has no `DEP1`
- `wasm/kept_tests.rs` `kept_money_is_what_a_whole_rebuild_gives_after_each_edit`: adding, reshaping and removing a depot, and moving a line's end
- `wasm/bus_tests.rs` `a_bus_lines_rate_follows_its_buses`: the rate falls by exactly its share; a line removed frees its places

**2.** The station building tool draws it. With the depot tool on, an 80 by 50 m rectangle (40 buses, $8M) follows the pointer with a 2 km circle round it, and the lines that would use it light up as the bus tool lights connections (`setToolHot`). A click puts it down with its handles: drag to resize, Enter or Construct to buy. Esc first drops the rectangle so an outline can be clicked out by hand, as today. The floor is drawn in the bus colour. Clicking it opens a building's panel with the depot's rows. The button is there when Bus is (`modeShown("bus")`, or the tool on).
A depot nobody named is called "Bus depot" everywhere: `shownBuildings` fills the name in, as it fills in a complex's for a station building.
Check: typecheck and one game run (place by a line, read the line's panel before and after, remove), with one screenshot while placing.

**3.** The clock worker lists, with each hour's trips, the buses of housed lines that start or end service: line, end, depot, place, time. A new layer `depotBuses.ts` finds the routes and draws them and the standing buses in rows across the floor (`buildingFrame`).
Tests: `depotBuses.test.ts`: a line with part of its buses in; two depots; a line that stops for the night; an end out of reach; the same picture for a time reached by playing or by a jump.
Check: typecheck and one game run on a small bus line at the hour its service thins, two screenshots (on the way, and inside), and the frame measurement above.

## 6. What the player sees (drafts, landing 2)
- Build tab button: **Depot**. Hover: "Bus depot" / "Buses of lines that end within 2 km cost 5% less to run" / "$200k per bus"
- Tag while placing: "Room for 40 buses" / "$8M" / "12 lines end nearby, 96 buses". With none: "No bus lines end within 2 km"
- Notice: "Bus depot built for $8M."
- Depot panel: "Bus depot", its name, "Floor area", "Buses 38/40", "Saves $310k/day", then its lines, each "12/14 buses". Buttons: Edit outline, Remove depot
- Bus line panel, only when a depot is in reach: "In a depot" with "12/14 buses"
- Refusals: "A depot needs at least {area}." and "Depots and station buildings cannot overlap."
- Delete: "the {name} bus depot", and "the bus depot" when nobody named it
- The timetable says "Uses {unit} from the depot" for spare vehicles (`schedule.uses`). With real depots that misleads: "Uses {unit} you already have"
- Changelog: "added bus depots: buses of lines that end nearby drive there when they finish, and cost a bit less to run"

## 7. Readers (grep on master; owner: `net.buildings`)
Work for a depot as they are: `net/append.rs:347,547`, `save/blocks/early.rs:391,400`, `save/frame.rs:94`, `wasm/saves.rs:323`, `building.rs:401` (overlap), `building.rs:432` (built value).
Read members, so an empty list is enough: `complexes.rs:117`, `wasm/demand.rs:21`, `wasm/kept.rs:1293`. Landing 1 checks each.
**Charge a building with no station, so they must leave depots out:** `net/costs.rs:620-629` and `wasm/kept.rs:1302-1313`.
`wasm/kept.rs:1254` (the key of passages and buildings) gains the mark.
Page: `clockDemand.ts:346-355` (`buildingsOf`, `shownBuildings`), `clockSnapshot.ts:399`, `clockEdits.ts:650-657,730`, `remove.ts:60,130`, `toolDelete.ts:116-120`, `main.ts:855` (a click on the floor), `stationLabels.ts:255,543`, `StationInspector.tsx:445-475`, `clockWorked.ts:198` (a city with a building isn't dropped; right for a depot).
`line_run_rates`: `stateRowsParts.ts` (`runRates`), `clockDemand.ts:558`, `clockMoney.ts:148`, `bin/frontier.rs:381`, `bin/edit_fuzz.rs:535`, `tests/util.rs:183`. All get the saving with no other change.
End of service: `wasm/service.rs:141` (`trips`), `clockDemand.ts` `sliceTrips`, `profiles.ts` `nextTrip`. Only read.

## Deletes
Nothing is replaced. The docs' "no depots" and the "from the depot" wording go. Track rules: none added, none removed.

## Not asked for (out of the build until yes)
- Should a depot turn to line up with the street under it? It lies north to south until you drag its corners.
- Should Ctrl+Z take back a depot? Station buildings don't have that either.

## Production files
- `trainworld/sim/src/track/building.rs#Building#refusal#members#housed` (`housed` new), `trainworld/sim/src/track/wasm/buildings.rs#add_building#building_quote#buildings_info`, `trainworld/sim/src/track/wasm/kept.rs#LineMoney#extras_key#extras#lines_moved#money_moved`, `trainworld/sim/src/track/net/costs.rs#upgrade_upkeep_by_node`, `trainworld/sim/src/track/wasm/money.rs#line_run_rates#kept_check`
- `trainworld/sim/src/track/save.rs#BLOCKS`, `trainworld/sim/src/track/save/blocks/late.rs#*`, `trainworld/sim/src/track/save/blocks/early.rs#read_bld1`, `trainworld/sim/save-levels/T-8730.level` (new)
- `trainworld/app/src/map/buildingDraw.ts#*`, `trainworld/app/src/map/buildingFloors.ts#*`, `trainworld/app/src/map/buildingNet.ts#*`, `trainworld/app/src/game/buildings.ts#*`, `trainworld/app/src/game/buildingView.ts#*`, `trainworld/app/src/map/tools.ts#*`, `trainworld/app/src/map/toolDelete.ts#deletePick`, `trainworld/app/src/map/trackHover.ts#*`, `trainworld/app/src/map/stationLabels.ts#*`, `trainworld/app/src/main.ts#*`
- `trainworld/app/src/map/depotBuses.ts` (new), `trainworld/app/src/map/renderer.ts#*`, `trainworld/app/src/map/rendererDraw.ts#*`, `trainworld/app/src/map/rendererTrains.ts#*`, `trainworld/app/src/map/busRoads.ts#*`, `trainworld/app/src/workers/clockPost.ts#*`, `trainworld/app/src/workers/clockClient.ts#*`, `trainworld/app/src/workers/stateRowsParts.ts#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`, `trainworld/app/src/workers/protocolState.ts#*`, `trainworld/app/src/workers/editTraits.ts#*`, `trainworld/app/src/workers/clockEdits.ts#*`, `trainworld/app/src/workers/clockDemand.ts#*`, `trainworld/app/src/workers/clockSnapshot.ts#*`, `trainworld/app/src/workers/stateRows.ts#*`
- `trainworld/app/src/game/remove.ts#*`, `trainworld/app/src/game/issues.ts#*`, `trainworld/app/src/game/types.ts#*`, `trainworld/app/src/ui/BuildTab.tsx#*`, `trainworld/app/src/ui/ToolNotes.tsx#*`, `trainworld/app/src/ui/inspector/StationInspector.tsx#*`, `trainworld/app/src/ui/inspector/BusInspector.tsx#*`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/app/src/i18n/glossary.json`
- `trainworld/docs/track-and-service.md` (line 12, and "Station buildings", which the Rust tests' comments name), `trainworld/docs/ui-building.md` (The Build tab), `trainworld/docs/ui-inspectors.md` (Station buildings), `trainworld/docs/ui-map.md` (Station buildings on the map), `trainworld/wiki/buses.md`, `trainworld/changelog/next.json` (through `tools/changelog.py`)
- Tests: in `building.rs` and `wasm/buildings.rs`, `trainworld/sim/src/track/wasm/kept_tests.rs`, `trainworld/sim/src/track/wasm/bus_tests.rs`, `trainworld/sim/src/track/wasm/tests/util.rs`, `trainworld/sim/src/track/wasm/t1071_tests.rs`, `trainworld/sim/src/track/wasm/balloon_tests.rs`, `trainworld/sim/src/track/wasm/ferry_tests.rs`, `trainworld/sim/src/track/wasm/tests/fleet_tests.rs`, `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs`, `trainworld/sim/src/track/wasm/tests/ground_tests.rs`, `trainworld/app/src/map/depotBuses.test.ts` (new)

Done when: `agent_cargo.py test --full`, the typecheck, the game runs of landings 2 and 3 and their screenshots pass, and the landing's figure diff is empty on saves with no depot.

VERDICT: simplest
