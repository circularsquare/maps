# Bus depots (T-8730), planned 2027-01-01 against master 5b4069e1d

Anita, 01-01: "u plop a bus depot somewhere and nearby bus routes will have their buses path over to it if their endpoint is close enough and then they will spend the night there [...] each bus that goes to a depot gets slightly lower running cost." Size is capacity, perhaps drawn like a station box; you see which lines could use it, and how full it is; the line isn't drawn to it; very little for the player to do.
Planned by reading, plus bus counts read from four saves (`scratch/busplan/depots.mjs`, `dep.py`). Nothing was built or played.

**To know first**
- It reverses a decision, for buses only: DECISIONS.md, 2026-11-29, "i dont want depots in the game at all". The orchestrator adds the new line there. `docs/track-and-service.md` line 12 ("no yards, no depots") changes with landing 1.
- Players meet new refusals, all of them a station building's own: 3 to 200 points, an outline that crosses itself, points over 1 km apart, too small, overlapping a depot or station building, not enough money. GOALS.md lists refusals for track and stations only, so no goal changes.
- Her "maybe the buses sit inside" is landing 3. Landings 1 and 2 are complete without it.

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
| The trip to the depot | Free, never drawn, takes no time |

Why nothing simpler works: without a count of places, size would mean nothing, and she asked for it. A player's own list of lines per depot would be one more thing to look after. First come first served would need storing; nearest first is worked out from what is there, and a line added farther away never pushes one out.

**Night today.** Fewer buses do run. A new line has a bus every 8, 15 and 30 minutes, the last from midnight to 6. In Belgrade the middle line runs 17% of its daytime buses at night, in the Sao Paulo save 47%, in the typical save none. Of 431 lines, 3 run as many at night. The saving doesn't read the timetable: a line with night buses saves the same. Only the drawing does (landing 3).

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
**A depot is a station building with a mark.** `Building` gets `depot: bool`. The outline, its checks, price, paying at once, adding, reshaping, renaming, removing, copying a network and the frame change all work as they are. A depot has no member stations, so it joins nobody and has no shops, crowd or upkeep.
- Saved: `BLD1` as it is, plus a small block `DEP1` listing which of those buildings are depots, written only when there is one. Needs `sim/save-levels/T-8730.level`. Nothing about lines is saved.
- Old saves have no depots and open unchanged. Shared maps carry depots as part of the save; an older game can't open a save that has one, as with every new block.
- As a station building, a depot is not in the undo history. Removing it asks first.

**One function decides**: `building::housed(ends, needs, depots)` gives rows of (depot, line, buses). The saving, the panel, the line's row and the tag while placing all read it; the tag calls it with the outline under the pointer added.

Derived state: each line's share in depots, in the kept money's record of a line (`kept.rs` `LineMoney`), refreshed with that record when a line, its stops or buses, or a building changes, and compared afresh by `kept_check`. Recomputing it for each `line_run_rates` call would be lines x lines.
Edit time: no depot, no work. Otherwise bus lines x depots distances (231 x 8 in Belgrade) and one sort, only when a line's record or a building changed.

**Trams and trains later:** the rule would carry over (an end in reach, places by length). But a train should reach its depot on track you can see (goal Track 3), so it would need drawn track. Buses only.

## 4. Landings

| # | What | Minutes | Builder |
|---|---|---|---|
| 1 | The simulation: the mark, `DEP1`, `housed`, the saving, the quote. No button yet | 90 | Opus |
| 2 | The page: the button, placing, the floor on the map, the panel, the line's row, Delete | 90 | Opus |
| 3 | Buses inside, by the hour. Wiki, languages | 60 | Sonnet |

1 and 2 go out in one round, since 1 alone shows nothing.

**1.** `building.rs`: the mark; `refusal` skips "no built station" for a depot; `members` of a depot is empty; `housed`. `wasm/buildings.rs`: `add_building` takes the mark; `building_quote` for a depot also gives lines in reach, their buses, and its rows from `housed`; a reader for all rows. `wasm/kept.rs`: the share in `LineMoney`. `wasm/money.rs` `line_run_rates`: one more factor, from the kept record, so it asks for fresh kept money first, as `upkeep` does; `t1071_tests.rs` borrows around that call and is reordered.
Tests (Rust): nearest first and a full depot; a line split over two depots and never counted twice; the rate falls by exactly its share; a line removed frees its places; `kept_check` is empty after each of these edits; a save with a depot round trips, one without writes the bytes master writes; a depot over a station joins nothing.
**2.** The station building tool draws it. With the depot tool on, an 80 by 50 m rectangle (40 buses, $8M) follows the pointer with a 2 km circle round it, and the lines that would use it light up as the bus tool lights connections (`setToolHot`). A click puts it down with its handles: drag to resize, Enter or Construct to buy. Esc first drops the rectangle so an outline can be clicked out by hand, as today. The floor is drawn in the bus colour. Clicking it opens a building's panel with the depot's rows.
Check: typecheck and one game run (place by a line, read the line's panel before and after, remove), with one screenshot while placing. The line's running cost must change at once on both panels: `BUILDING` edits don't send line rows again today.
**3.** Each line's buses in the depot, minus the part of them out at this hour, drawn in its colour in rows across the floor (`buildingFrame`). From the zoom where a station building's shops show. Drawing only.

## 5. What the player sees (drafts, landing 2 unless said)
- Build tab button: **Depot**. Hover: "Bus depot" / "Buses of lines that end within 2 km cost 5% less to run" / "$200k per bus"
- Tag while placing: "Room for 40 buses" / "$8M" / "12 lines end nearby, 96 buses". With none: "No bus lines end within 2 km"
- Notice: "Bus depot built for $8M."
- Depot panel: "Bus depot", its name, "Floor area", "Buses 38/40", "Saves $310k/day", then its lines, each "12/14 buses". Buttons: Edit outline, Remove depot
- Bus line panel, only when a depot is in reach: "In a depot" with "12/14 buses"
- Refusals: "A depot needs at least {area}." and "Depots and station buildings cannot overlap."
- Delete: "the {name} bus depot"
- The timetable says "Uses {unit} from the depot" for spare vehicles (`schedule.uses`). With real depots that misleads: "Uses {unit} you already have"
- Changelog: "added bus depots: buses of lines that end nearby cost a bit less to run"

## 6. Readers (grep on master; owner: `net.buildings`)
Work for a depot as they are: `net/append.rs:347,547`, `save/blocks/early.rs:391,400`, `save/frame.rs:94`, `wasm/saves.rs:323`, `building.rs:401` (overlap), `building.rs:432` (built value).
Read members, so an empty list is enough: `complexes.rs:117`, `net/costs.rs:620`, `wasm/demand.rs:21`, `wasm/kept.rs:1293,1302`. Landing 1 checks each.
`wasm/kept.rs:1254` (the key of passages and buildings) gains the mark.
Page: `clockDemand.ts:346-355` (`buildingsOf`, `shownBuildings`), `clockSnapshot.ts:399`, `clockEdits.ts:650-657,730`, `remove.ts:60,130`, `toolDelete.ts:116-120`, `main.ts:855` (a click on the floor), `stationLabels.ts:255,543`, `StationInspector.tsx:445-475`, `clockWorked.ts:198` (a city with a building isn't dropped; right for a depot).
`line_run_rates`: `stateRowsParts.ts` (`runRates`), `clockDemand.ts:558`, `clockMoney.ts:148`, `bin/frontier.rs:381`, `bin/edit_fuzz.rs:535`. All get the saving with no change.

## Deletes
Nothing is replaced. The docs' "no depots" and the "from the depot" wording go. Track rules: none added, none removed.

## Not asked for (out of the build until yes)
- Should a depot turn to line up with the street under it? It lies north to south until you drag its corners.
- Should Ctrl+Z take back a depot? Station buildings don't have that either.

## Production files
- `trainworld/sim/src/track/building.rs#Building#refusal#members#housed` (`housed` new), `trainworld/sim/src/track/wasm/buildings.rs#add_building#building_quote#buildings_info`, `trainworld/sim/src/track/wasm/kept.rs#LineMoney#extras_key#extras`, `trainworld/sim/src/track/wasm/money.rs#line_run_rates`
- `trainworld/sim/src/track/save.rs#BLOCKS`, `trainworld/sim/src/track/save/blocks/late.rs#*`, `trainworld/sim/src/track/save/blocks/early.rs#read_bld1`, `trainworld/sim/save-levels/T-8730.level` (new)
- `trainworld/app/src/map/buildingDraw.ts#*`, `trainworld/app/src/map/buildingFloors.ts#*`, `trainworld/app/src/map/buildingNet.ts#*`, `trainworld/app/src/game/buildings.ts#*`, `trainworld/app/src/game/buildingView.ts#*`, `trainworld/app/src/map/tools.ts#*`, `trainworld/app/src/map/toolDelete.ts#deletePick`, `trainworld/app/src/map/trackHover.ts#*`, `trainworld/app/src/map/stationLabels.ts#*`, `trainworld/app/src/main.ts#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`, `trainworld/app/src/workers/protocolState.ts#*`, `trainworld/app/src/workers/editTraits.ts#*`, `trainworld/app/src/workers/clockEdits.ts#*`, `trainworld/app/src/workers/clockDemand.ts#*`, `trainworld/app/src/workers/clockSnapshot.ts#*`, `trainworld/app/src/workers/stateRows.ts#*`
- `trainworld/app/src/game/remove.ts#*`, `trainworld/app/src/game/issues.ts#*`, `trainworld/app/src/game/types.ts#*`, `trainworld/app/src/ui/BuildTab.tsx#*`, `trainworld/app/src/ui/ToolNotes.tsx#*`, `trainworld/app/src/ui/inspector/StationInspector.tsx#*`, `trainworld/app/src/ui/inspector/BusInspector.tsx#*`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/app/src/i18n/glossary.json`
- `trainworld/docs/track-and-service.md`, `trainworld/docs/ui-building.md`, `trainworld/docs/ui-inspectors.md`, `trainworld/docs/ui-map.md`, `trainworld/wiki/buses.md`, `trainworld/changelog/next.json` (through `tools/changelog.py`)
- Tests: in `building.rs` and `wasm/buildings.rs`, `trainworld/sim/src/track/wasm/t1071_tests.rs`, `trainworld/app/src/workers/turn.test.ts`

Done when: `agent_cargo.py test --full`, the typecheck, the game run of landing 2 and its screenshot pass, and the landing's figure diff is empty on saves with no depot.

VERDICT: simplest
