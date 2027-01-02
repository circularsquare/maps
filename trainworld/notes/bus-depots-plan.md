# Bus depots (T-8730), planned 2027-01-01 against master 5b4069e1d

Anita, 01-01: "u plop a bus depot somewhere and nearby bus routes will have their buses path over to it if their endpoint is close enough and then they will spend the night there [...] each bus that goes to a depot gets slightly lower running cost." Size is capacity, perhaps drawn like a station box; you see which lines could use it, and how full it is; the line isn't drawn to it; very little for the player to do.
Later the same day: "i'd like to see the buses like going off their normal path and driving over to the depot thatd be cute. i just meant like the colored line should not be drawn for that part."
Planned by reading, plus bus counts read from four saves (`scratch/busplan/depots.mjs`, `dep.py`, `leave.mjs`). Nothing was built or played. The fixes of `T-8730-check.md` and `T-8730-check2.md` are in, and what the picture showed (`artifacts/trainworld/review/bus-depot.png`).
On that picture, 17:20: yes to 5%, 2 km and $0.2M a place, and "bus depot looks fine, maybe have a door for buses to enter. and maybe layout the parking spaces in a realistic way along an open like hallway".

**To know first**
- It reverses a decision, for buses only: DECISIONS.md, 2026-11-29, "i dont want depots in the game at all". The orchestrator adds the new line there. `docs/track-and-service.md` line 12 ("no yards, no depots") changes with landing 1.
- Players meet new refusals, all of them a station building's own: 3 to 200 points, an outline that crosses itself, points over 1 km apart, too small, overlapping a depot or station building, not enough money. GOALS.md lists refusals for track and stations only, so no goal changes.
- Buses standing inside and driving over are landings 3 and 4, in the same update as 1 and 2, never later: the first depot a player builds has them.
- **About half the buses still vanish as today.** A bus drives to the depot only from a line end in reach (727 of Belgrade's 1,560 go home from one end, 833 from the other). One that stops at the far end disappears there and turns up in the depot.

## 1. The rule
**A bus line that ends within 2 km of a depot keeps its buses there, as many as fit. Each bus in a depot costs 5% less to run.**

| Asked | Rule |
|---|---|
| How near | 2 km in a straight line, from either end stop to the depot's outline |
| Depot too small | The nearest line end goes first, then the next nearest. A line can have part of its buses in |
| Two ends, several depots | Nothing extra: every pair of a line and a depot in reach is taken nearest first, until the line's buses or the depot's places run out. A bus is in one depot at most |
| Ties | The exact distance decides; exactly equal, the lower line number, then the lower depot number |
| A longer bus | One place, like any bus, so "38/40" always adds up |
| A place | 125 m2 of floor: a bay and its share of the aisle (section 4). It was 100 m2 before the aisle |
| Which buses count | All that the line needs at its busiest, the number the player buys. Constructed lines only |
| A loop | Its one start and end stop |
| The saving | Running cost x (1 - 5% x buses in a depot / buses of the line) |
| Price | $0.2M a place, so $1,600 a m2 (a station building is $2,000). Least 1,250 m2 (10 buses) |
| Upkeep | None. Removing it refunds nothing |
| The trip to the depot | Free. The buses are seen driving it (section 4); the line's colour isn't drawn there. Riders, fares and the 5% never read it |

Why nothing simpler works: without a count of places, size would mean nothing, and she asked for it. A player's own list of lines per depot would be one more thing to look after. First come first served would need storing; nearest first is worked out from what is there, and a line added farther away never pushes one out.

**No band for near ties.** Counting distance in whole 100 m, with the line's number deciding inside a step, makes it worse: a full depot of 40 places moved 20 m changed which lines have places in 25% of tries in Belgrade, against 10% by exact distance (Sao Paulo 7% against 3%; `ties.py`, rough bus counts). A whole group of ends crosses a step at once. By exact distance under one bus changes line per move.

**The figures Anita approved** stand once each in the simulation: `DEPOT_SAVING` 0.05 and `DEPOT_REACH_M` 2,000 in `params.rs`, `DEPOT_PLACE_PRICE` 0.2 (US$M) in `upgrades.rs`; `DEPOT_PLACE_M2` 125 and `DEPOT_MIN_PLACES` 10 in `building.rs`. `money_params` sends the first four to the page (`pricesOf`), which keeps no copy. The wiki fills them in from the code.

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
- Never a must: with every bus in a depot, running costs fall 5% and nothing else changes. No free money: the price never comes back, and an empty depot saves nothing.
- Reach, tried at 1, 2 and 3 km: the best 8 depots hold 139, 194 and 211 of Belgrade's 231 lines, and 25, 50 and 80 of Sao Paulo's 200. 1 km makes the player hunt for spots; at 3 km one depot takes 108 Belgrade lines.

**Real depots** (from search results, the pages themselves not opened): about 13% of US bus miles carry no riders, mostly trips to and from the garage (2,135.5 million bus miles, 1,861.8 million with riders' service, 2022 Public Transportation Fact Book), which is what a nearer depot cuts. New garages cost about $1.1M a bus in Detroit ($160M, 144 buses) and $1.2M in Winnipeg ($200M, 171), and San Diego's has 170 m2 a bus (10.6 acres, 250). The game's place is smaller and far cheaper; at the real price a depot would take over 100 days to pay.

## 3. What is stored, and what is reused
**A depot is a station building with a mark.** `Building` gets `depot: bool`. The outline, its checks, paying at once, adding, reshaping, renaming, removing, copying a network and the frame change all work as they are. A depot has no member stations, so it joins nobody and has no shops, crowd. The game does charge upkeep on a building with no station in it, so both places that do (`net/costs.rs` `upgrade_upkeep_by_node`, `wasm/kept.rs` `extras`) leave depots out. The price per m2 is a depot's own, so `building_price` takes the mark.
- Saved: `BLD1` as it is, plus a small block `DEP1` listing which of those buildings are depots, written only when there is one. Needs `sim/save-levels/T-8730.level`. Nothing about lines is saved.
- Old saves have no depots and open unchanged. Shared maps carry depots as part of the save; an older game can't open a save that has one, as with every new block.
- As a station building, a depot is not in the undo history. Removing it asks first.

**One function decides**: `building::housed(ends, needs, depots)` gives rows of (depot, line, buses). The saving, the panel, the line's row and the tag while placing all read it; the tag calls it with the outline under the pointer added. The page gets the rows on each line (`ClockLine`: depot and buses); the line's panel, the depot's panel and section 4 read them there.

Derived state: the rows of `housed`, on `Kept` beside its list of building members.
- Worked out again when a building or any bus line's ends or number of buses changed. `LineMoney` has no end positions today, so it gets a bus line's first and last route point; otherwise moving an end that leaves the length alike would go unseen.
- `kept_check` compares the rows with fresh ones.
- Moving line A can push line B out of a full depot, so B's figures must be sent again too. `stateRows.ts` reads all rows of `housed` once per state (one call, which refreshes the kept money first) and adds each line whose number of housed buses moved to `deepLines`, the lines it reads again. The numbers it keeps to compare are cleared in `StateRows.reset`. The line panel shows that number.

Edit time: no depot, no work. Otherwise bus lines x depots distances (231 x 8 in Belgrade) and one sort, only on the changes above.

## 4. Inside the depot, and the drive there
**Bays stand at right angles on both sides of an open aisle, and the aisle leads to the one door.** The page lays this out (`depotBays.ts`, new) from the outline, the side with the door, and the lengths of the buses that have places. Nothing is saved, and the simulation never reads it: it has no streets, so it can't know the door, and the number of places is the floor area alone.

- **The door** is a 6 m opening in the outline, on the side nearest a street (`BusRoads.street` from the middle of each of the floor's four sides, within 100 m). Every bus uses it. With no street within 100 m it goes on the side facing the nearest line end, and no bus is seen driving there. Until the streets are loaded, no door is drawn.
- **Aisles** are 8 m wide, one or several side by side, each with a row of bays on both sides (one side where there is no room). A driveway from the door runs straight in and crosses them all; with the door at the end of a single aisle, the aisle is the driveway. Aisles run the way that gives more bays.
- **Bays** are 3.5 m wide, 13 m deep for 12 and 13 m buses and 19 m for 18 m ones. Long buses fill their rows first, and only as many rows are deep as they need. As many bays are marked as the depot has places, nearest the door first, so a full depot looks full. Each place keeps its bay until the lines' places change.
- **Does everything fit in 125 m2 a place?** Tried with the door on each side (`bays.py`, `bays2.py`). All buses get a bay, with none, a third or all of them articulated: the 100 by 50 m rectangle (40), a 35 m square (10), 150 by 125 m (150), and a slanted four-sided depot (40 and 100). An L and a triangle (40 and 100) hold all with up to a third articulated, but only 74% to 90% when every bus is. A 50 by 25 m depot (10) is short by 2 with articulated buses and the door on a short side.
- At 100 m2 a place, 44% of plain rectangles came up short for some door with a third of the buses articulated, and 77% with all of them, so the place grew. Making an articulated bus take more places would fix the last cases, but then "38/40" would count something other than buses.
- **A bus left without a bay** still has its place and its saving, and drives in; it is not drawn standing.

**The drive. When a bus leaves service at an end near its depot it drives there over the streets, goes in through the door and along the aisle to its bay, and drives back in time for its first trip. All of it follows from the clock and the timetable.**

- **Which buses, and when.** The timetable already says it: each trip knows the next trip of its bus, or that the bus leaves service there (`Service::hand_over`, `nexts` NaN). A trip no bus hands over to is one coming out. The page already holds these trips for this hour (from 20 minutes before it) and the next (`rnd.tripsBy`: departure, end, next), the same ones the buses on the map are drawn from, so after an edit the two can't disagree. Trips past the hour's end come from the next hour's list, and the drives are made again when either list is replaced. No clock hour is written anywhere: a line with no evening service sends its buses home in the evening, and one that thins out after the morning peak does it then too.
- **How many stand inside** at any moment: the line's buses in depots, or its buses not out now if that is fewer. A bus going home drives in if that number rises with it, one starting work drives out if it falls. So a line with 5 of 12 buses in a depot fills its 5 places with the first to go home. With two depots the nearer fills first. A line's buses take its bays in order, and the last one taken empties first.
- **The street route** is the bus tool's own (`BusRoads.leg`, from the line's end to the street point at the door, then door, driveway, aisle, bay). The simulation has no streets, so it can't keep the route with `housed`. The page finds it once for each pair of line end and depot, only for a depot in view, one a frame at most, keeps it while both stay where they are and doesn't save it. The way back is the same road; a bus backs out of its bay into the aisle first.
- **Speed:** the game's town street speed (`busSpeeds`). 2 km is about 5 minutes: 5 s on screen at the slowest clock speed, 1 s at the middle, under half a second at the fastest. The router allows at most 3 times the straight line or 1 km more, so about 15 minutes at worst.
- **Paused** they stand where they are. After a jump of the clock they are where the new time puts them, since nothing is counted from frame to frame.
- **No street path to the door:** the bus disappears and appears as today. It still has its place, its saving, and stands inside.
- **On the map:** from zoom 13, where the depot's floor starts. The bus looks as it does on its line, in the line's colour, hidden or faded with it. Not clickable on this stretch.
- **How it is drawn:** as the riders changing trains are (`transferBubbles.ts`): a list made once a game hour, and one draw call where the graphics card places each bus from the time. A bus is one row for each straight piece of its way plus one for its bay. It joins `gameTimeLayers`, so the map keeps moving in an hour with no trips.
- **Cost:** no work on the processor per frame. Counted on Belgrade (1,645 buses): 331 buses start or end service in its busiest 15 minutes, so with every one in a depot about 10,000 small rows in one draw call, if a route has 30 pieces. Sao Paulo: 123. A save with 400 buses is well under either. Landing 4 measures it on Belgrade: frame time with its depots full against the same view with none, in one run. Making the hour's list is one pass over trips the page already has. The worker does nothing for it, so edits cost nothing more.

Why nothing simpler works: a straight line over the houses needs no route, and looks wrong. Real trips in the timetable to the depot would change fleets, riders and money.

## 5. Landings

| # | What | Minutes | Builder |
|---|---|---|---|
| 1 | The simulation: the mark, `DEP1`, `housed`, the saving, the quote. No button yet | 90 | Astra, and an Opus review: it changes saves |
| 2 | The page: the button, placing, the floor on the map, the panel, the line's row, Delete | 90 | Astra |
| 3 | The door, the aisles and the bays, with the buses standing in them | 75 | Astra |
| 4 | Buses drive to the depot and back | 75 | Astra |
| 5 | Wiki, languages | 30 | Neon |

360 minutes, 60 more than before the door and the aisle. All five go out in one update, 1 and 2 in one round, 3 and 4 right after. If either is late, the update waits or depots do.

**1.** `building.rs`: the mark; `refusal` skips "no built station" for a depot only; `members` of a depot is empty; `housed`. `wasm/buildings.rs`: `add_building` and `building_quote` take the mark (a new outline has no id to read it from); the quote also gives lines in reach, their buses, and its rows from `housed`; a reader for all rows. `net/costs.rs` and `wasm/kept.rs`: no upkeep on a depot; `kept.rs` keeps the rows. `upgrades.rs` and its callers: a depot's price. `wasm/money.rs`: `money_params` gives the figures; `line_run_rates`: one more factor, from the kept rows, so it becomes `&mut self` and asks for fresh kept money first, as `upkeep` does.
That changes `run_hour` in `wasm/tests/util.rs` and its callers (bus, balloon, ferry, `t1071`, fleet, blueprint and ground tests), the `Building` literal at `tests/util.rs:952`, and every test that calls `add_building` (`service/inactive_tests.rs:306`, `wasm/demand.rs:308`, `wasm/kept_tests.rs`, `tests/util.rs:598`, `wasm/buildings.rs`).
Tests must not raise the count of track tests no rule names, so their cases go into tests already there:
- `building.rs` `inside_and_gaps`: `housed`, nearest first, a full depot, a line split over two and never counted twice
- `wasm/buildings.rs` `station_upgrades_passages_and_buildings_pay_upkeep_shared_by_the_lines_stopping_there`: a depot pays none and joins no station; `each_refusal`: a depot needs no station; `buildings_outlive_their_stations_and_ride_in_the_save`: a depot round trips, and a save without one has no `DEP1`
- `wasm/kept_tests.rs` `kept_money_is_what_a_whole_rebuild_gives_after_each_edit`: adding, reshaping and removing a depot, and moving a line's end
- `wasm/bus_tests.rs` `a_bus_lines_rate_follows_its_buses`: the rate falls by exactly its share; a line removed frees its places

**2.** The station building tool draws it. With the depot tool on, a 100 by 50 m rectangle (40 buses, $8M) follows the pointer with a 2 km circle round it. Lines whose buses would get a place light up as the bus tool lights connections (`setToolHot`), other lines in reach at half that strength. At most 16 lines can be lit today (`busLayer.ts` `LIT_MAX`) and a Belgrade depot reaches 85, so a small texture with one strength per line number replaces that list, for the bus tool too. Zoomed out, the rectangle is drawn at least 24 px long round its middle; what gets built stays 100 by 50 m. A click puts it down with its handles: drag to resize, Enter or Construct to buy. Esc first drops the rectangle so an outline can be clicked out by hand, as today. The floor is drawn in the bus colour. Clicking it opens a building's panel with the depot's rows. The button is there when Bus is (`modeShown("bus")`, or the tool on).
A depot nobody named keeps an empty name in the worker, which has no player text: `shownBuildings` leaves depots alone. On the page one function in `game/buildingView.ts` gives the name or "Bus depot" to the hover, the map label and the panel, and `remove.ts` reads whether there is a name. The map labels only buildings with stations in them (`placeBuildings`), so depots are let in there.
Check: typecheck and one game run (place by a line, read the line's panel before and after, remove), with one screenshot while placing.

**3.** Page only. `depotBays.ts` gives the door, the driveway, the aisles and the bays in the floor's own frame (`buildingFrame`); `buildingFloors.ts` opens the rim at the door and draws the bay marks; `depotBuses.ts` (a new layer) reads `tripsBy` for lines with a place and draws the buses standing in.
Tests: `depotBays.test.ts`: 10 buses, 150, an L and a triangle, each with 12 and 18 m buses mixed: no two bays overlap, all are inside the outline, and each is reached from the door over aisle alone.
Check: typecheck and one game run at night, one screenshot with a small, a large and an L-shaped depot.

**4.** Page only. `depotBuses.ts` also lists the buses that start or end service, finds their routes and draws the drive.
Tests: `depotBuses.test.ts`: a line with part of its buses in; two depots; a line that stops for the night; an end out of reach; the same picture for a time reached by playing or by a jump.
Check: typecheck and one game run on a small bus line at the hour its service thins, two screenshots (on the way, and at the door), and the frame measurement above.

## 6. What the player sees (drafts, landing 2)
- Build tab button: **Depot**. Hover: "Bus depot" / "Buses of lines that end within 2 km cost 5% less to run" / "$200k per bus"
- Tag while placing: "Room for 40 buses" / "113 buses on 11 lines nearby" / "$8M". With none: "No bus lines end within 2 km"
- Notice: "Bus depot built for $8M."
- Depot panel: "Bus depot", its name, "Floor area", "Places taken 38/40", "Saves $310k/day", then its lines, each "12/14 buses". Buttons: Edit outline, Remove depot
  "Places taken" counts the buses that belong there, out on the road or not. The floor shows the ones in now
- Bus line panel, only when a depot is in reach: "Depot places" with "12/14 buses"
- Refusals: "A depot needs at least {area}." and "Depots and station buildings cannot overlap."
- Delete: "the {name} bus depot", and "the bus depot" when nobody named it
- The timetable says "Uses {unit} from the depot" for spare vehicles (`schedule.uses`). With real depots that misleads: "Uses {unit} you already have"
- Changelog: "added bus depots: buses of lines that end nearby drive there when they finish, and cost a bit less to run"

## 7. Readers (grep on master; owner: `net.buildings`)
Work for a depot as they are: `net/append.rs:349,555`, `save/blocks/early.rs:391,400`, `save/frame.rs:94`, `wasm/saves.rs:325`, `building.rs:401` (overlap), `building.rs:432` (built value).
Read members, so an empty list is enough: `complexes.rs:117`, `wasm/demand.rs:21`, `wasm/kept.rs:1293`. Landing 1 checks each.
**Charge a building with no station, so they must leave depots out:** `net/costs.rs:620-629` and `wasm/kept.rs:1302-1313`.
`wasm/kept.rs:1254` (the key of passages and buildings) gains the mark.
Page: `clockDemand.ts:346-355` (`buildingsOf`, `shownBuildings`), `clockSnapshot.ts:399`, `clockEdits.ts:650-657,730`, `remove.ts:60,130`, `toolDelete.ts:116-120`, `main.ts:855` (a click on the floor), `stationLabels.ts:255,543`, `StationInspector.tsx:445-475`, `clockWorked.ts:198` (a city with a building isn't dropped; right for a depot).
`line_run_rates`: `stateRowsParts.ts` (`runRates`), `clockDemand.ts:558`, `clockMoney.ts:148`, `bin/frontier.rs:381`, `bin/edit_fuzz.rs:535`, `tests/util.rs:183`. All get the saving with no other change.
End of service: `wasm/service.rs:141` (`trips`), `rendererTrains.ts` `putTrips` and `sync` (`tripsBy`), `profiles.ts` `nextTrip`. Only read.

## Deletes
`LIT_MAX`, its list and the loop over it in the bus layer's shader, for the texture. The docs' "no depots" and the "from the depot" wording go. Track rules: none added, none removed.

## Not asked for (out of the build until yes)
- Should a depot turn to line up with the street under it? It lies north to south until you drag its corners.
- Should Ctrl+Z take back a depot? Station buildings don't have that either.
- Should a built depot show below zoom 13? It disappears there, as station buildings do.

## Production files
- `trainworld/sim/src/track/building.rs#Building#refusal#members#housed` (`housed` new), `trainworld/sim/src/track/wasm/buildings.rs#add_building#building_quote#buildings_info`, `trainworld/sim/src/track/wasm/kept.rs#LineMoney#extras_key#extras#lines_moved#money_moved`, `trainworld/sim/src/track/net/costs.rs#upgrade_upkeep_by_node`, `trainworld/sim/src/track/wasm/money.rs#line_run_rates#money_params#kept_check`, `trainworld/sim/src/track/params.rs#RUN_COST_BUS_KM` (new figures beside it), `trainworld/sim/src/track/upgrades.rs#building_price`
- `trainworld/sim/src/track/save.rs#BLOCKS`, `trainworld/sim/src/track/save/blocks/late.rs#*`, `trainworld/sim/src/track/save/blocks/early.rs#read_bld1`, `trainworld/sim/save-levels/T-8730.level` (new)
- `trainworld/app/src/map/buildingDraw.ts#*`, `trainworld/app/src/map/buildingFloors.ts#*`, `trainworld/app/src/map/buildingNet.ts#*`, `trainworld/app/src/game/buildings.ts#*`, `trainworld/app/src/game/buildingView.ts#*`, `trainworld/app/src/map/tools.ts#*`, `trainworld/app/src/map/toolDelete.ts#deletePick`, `trainworld/app/src/map/trackHover.ts#*`, `trainworld/app/src/map/stationLabels.ts#*`, `trainworld/app/src/main.ts#*`
- `trainworld/app/src/map/depotBuses.ts` (new), `trainworld/app/src/map/depotBays.ts` (new), `trainworld/app/src/map/renderer.ts#*`, `trainworld/app/src/map/rendererDraw.ts#*`, `trainworld/app/src/map/rendererTrains.ts#*`, `trainworld/app/src/map/busRoads.ts#*`, `trainworld/app/src/map/busLayer.ts#*`, `trainworld/app/src/map/hovered.ts#*`, `trainworld/app/src/map/rendererParts.ts#DrawOptions`, `trainworld/app/src/workers/clockState.ts#pricesOf`, `trainworld/app/src/workers/stateRowsParts.ts#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`, `trainworld/app/src/workers/protocolState.ts#*`, `trainworld/app/src/workers/editTraits.ts#*`, `trainworld/app/src/workers/clockEdits.ts#*`, `trainworld/app/src/workers/clockDemand.ts#*`, `trainworld/app/src/workers/clockSnapshot.ts#*`, `trainworld/app/src/workers/stateRows.ts#*`
- `trainworld/app/src/game/remove.ts#*`, `trainworld/app/src/game/issues.ts#*`, `trainworld/app/src/game/types.ts#*`, `trainworld/app/src/ui/BuildTab.tsx#*`, `trainworld/app/src/ui/ToolNotes.tsx#*`, `trainworld/app/src/ui/inspector/StationInspector.tsx#*`, `trainworld/app/src/ui/inspector/BusInspector.tsx#*`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/app/src/i18n/glossary.json`
- `trainworld/docs/track-and-service.md` (line 12, and "Station buildings", which the Rust tests' comments name), `trainworld/docs/ui-building.md` (The Build tab), `trainworld/docs/ui-inspectors.md` (Station buildings), `trainworld/docs/ui-map.md` (Station buildings on the map), `trainworld/wiki/buses.md`, `trainworld/changelog/next.json` (through `tools/changelog.py`)
- Tests: in `building.rs` and `wasm/buildings.rs`, `trainworld/sim/src/track/wasm/kept_tests.rs`, `trainworld/sim/src/track/wasm/bus_tests.rs`, `trainworld/sim/src/track/wasm/demand.rs`, `trainworld/sim/src/track/service/inactive_tests.rs`, `trainworld/sim/src/track/wasm/tests/util.rs`, `trainworld/sim/src/track/wasm/t1071_tests.rs`, `trainworld/sim/src/track/wasm/balloon_tests.rs`, `trainworld/sim/src/track/wasm/ferry_tests.rs`, `trainworld/sim/src/track/wasm/tests/fleet_tests.rs`, `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs`, `trainworld/sim/src/track/wasm/tests/ground_tests.rs`, `trainworld/app/src/map/depotBuses.test.ts` (new), `trainworld/app/src/map/depotBays.test.ts` (new)

Done when: `agent_cargo.py test --full`, the typecheck, the game runs of landings 2, 3 and 4 and their screenshots pass, and the landing's figure diff is empty on saves with no depot.

VERDICT: simplest

**Orchestrator, 01-01:** figures have her yes (5%, 2 km, $0.2M a place). A built depot hides below zoom 13, as station buildings do. Exact distance for ties. Built after T-8320.
