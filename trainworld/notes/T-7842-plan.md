# T-7842 plan: Holidays as their own purpose

Written 2026-12-26 from reading code only: nothing built or run. Code names are those of T-7789's tree. Rule, constants, names and colors are settled in `T-7842.md`. Minutes and sizes are estimates unless marked measured.

## Where x is stored (for T-7797's, H2's and H3's builders; stands alone)

x is the part of a destination's draw that is its holiday extra, 0 to 1. A draw has a nearby part (`a`) and a faraway part (`ta`), so there are three x.

| x | Open zone | Place known by its row only |
|---|---|---|
| nearby, visitors from home and abroad | `hol` nearby x s / `a` | 1 - `pop` x min(`inc`, 1)^eps / `a` |
| faraway, visitors from home | `hol` faraway x s / `ta` | **`hh`**, new row field |
| faraway, visitors from abroad | its place's `hx` | **`hx`**, new row field |

- **"No new row field" in T-7600-holidays.md holds for the draw, not for this.** A place that isn't open has only its row, and `ta`'s people part can't be worked out back from it.
- **Faraway x from home is not divided by `th`** (T-7955's factor on a place's draw at home, `T-7600-draws.md`), for zones and places alike. Exactly, a place's share is `hh` / `th`, since income moves only the residents' part. But `th` is one number for the whole place, so its zones can't follow: a hotel zone in a poorer town would go over 1,
  and opening a place would change its Holidays. With `hh` a place's x is exactly its zones' x added up by `ta`, open or closed. The price: the holiday part of trips is off by 0.3 points on average, by faraway draw, and by more than 5 points on under 1% of it (Orlando 0.81 for 0.84, Las Vegas 0.64 for 0.67, Maceio 0.36 for 0.45).
- **T-7797 adds nothing.** It writes `near_open` only.
- **H2 adds nothing** beyond its own plan: `hol` = [zone, faraway, nearby, visits a year] with the two extras apart and before s, and `zone_nh`. If H2 stored one summed extra, x would need another pass over the zone files.
- **The switch writes `hh` and `hx`** in `market-rows.json`, left out where 0. No extra run. `hh` comes from the sim's row builder (H3a, T-7939), which reads the zone files' `hol`; `hx` from T-6730 F, in the same step as `fx` and `tx`.
  - `hh` = the place's summed `hol` faraway x s / `ta`.
  - `hx` = 1 - (people's part of the abroad weight / the weight), never under 0; for a place on the abroad list, 1 - (its people's share of the country / its share of the country's visitors), as `artifacts/trainworld/scratch/t6730-plan/r16/hol60.py`.
  - `market_check.py` fails on: either outside 0 to 1; `hh` off the summed `hol`; and, for open places, the row formula for nearby x off the summed `hol` nearby x s / `a` by over 0.01. The last one proves the formula on the switch's new `a`.
- **H3a gives `Row` and `Place` their `hh`, and F their `hx`** (`#[serde(default, skip_serializing_if = "is_zero")]`). **The x of each `Zone` and `Place`, nearby and faraway from home, comes from whichever of landing 2 and T-7840 is built first**, by the table above, set in `build.rs` where H3a reads `hol` (a `Place`'s faraway x is its `hh`). H3a leaves them out because nothing in the switch reads them. No trip sum may read them, but for T-7840's sharing inside a zone.
- **Cost**: about 1,330 places have one, about 30 KB in a 14.5 MB file before compression (world data's planning session, 12-25). Memory about 24 bytes a place (4,944 places, 0.1 MB) and 16 a zone. Any change to the rows' text makes the corridor file again (`world_key`); the switch does that anyway.

## The rule

A long trip's holiday part is b + (1 - b) x at the end it visits; b = 0.25 inside a country, 0.40 across a border. Holidays is that part, Long trips the rest. One exception: on networks past the size limit in landing 1, lines and stations show one Long trips row. For one direction from p to q, with G its nearby trips and T its faraway ones (the two terms of `directed_by`, `market.rs`):

    holidays(p to q) = b (G + T) + (1 - b) (G x_near(q) + T x_far(q))

- **A pair's trips are both directions' halves**: p's people visiting q, and q's visiting p. Its share is both directions' holidays over both directions' trips. Pairs whose trips are scaled after the rule (near pairs, changed borders) use that share.
- A selected place: trips starting there use the far end's x, trips ending there its own x.
- The two b are constants in `purpose.rs` (`HOLIDAY_B`), written into the generated `purposeTable.ts`. Not in the registry's rule: that is part of the corridor file's key.

## How it reaches the screen

**The calculation keeps one long-trip purpose**, `longer`, whole. No tenth row in `purpose.rs` `TABLE`: its order is a file format and every purpose there has its own trips and timing.
"holidays" is a key only the app knows. In every `purposes` / `byPurpose` map the page holds, `longer` is the rest and `holidays` the part. Trips and riders between places come from a share worked out when asked. Riders on lines and at stations need the solve, because transfers move them: landing 1 makes room for that.

**Follow the list with no change** once `purposes.ts` has the key: the dropdown and Settings (`DemandSelector.tsx`), `PurposeBreakdown.tsx`, `PurposeSplit.tsx` (line, station, city and country panels), `TripGraph.tsx`, `tripText.ts`, `trackHover.ts`, `diagram/view.ts`, `LineInspector.tsx`, `CommutersInspector.tsx`, `carryLoads.ts`, `demandLayers.ts`, `riderSample.ts`, and the code that keeps or merges purposes by key (`demandCache.ts`, `demandAside.ts`, `demandClientPublish.ts`).

| Reader that changes | What |
|---|---|
| `game/purposes.ts` | `PurposeKey` = the model's keys or "holidays"; `PURPOSES` (before Long trips), `COLOUR` `#f0c808`, `purposeWords`; new `allLong(map)`: `longer` plus `holidays` |
| `game/fareEstimate.ts` 95, `game/transitModes.ts` 62 | need every long trip: read `allLong` |
| `workers/demandSums.ts` | `SEL_Z`, `intercityHead`, `intercityRow`, `addIntercity`, `selectionFlows`, `purposeDemand`, `dayResult` (block count 6 to 9) |
| `workers/demandWorkerMarket.ts#purposeParts`, `marketWindow.ts` 39-48 | 9 blocks; `longer` stays last in `parts.keys` |
| `workers/demandQueries.ts#purposeModes` | the two new kind bits |
| `map/purposeRows.ts` 31, `map/commuterView.ts` 1168 | Holidays has long trips' timing |
| `map/tripView.ts` (`longOnly`), `ui/inspector/TripInspector.tsx` 435, `ui/inspector/OneRider.tsx`, `game/trip.ts` 370-386 | both keys are long trips; numbers times the pair's share |
| `map/intercityView.ts` 502-572 and 693, `map/selectionTotal.ts` 59 | both keys |
| `game/tripLengths.ts#purposeLayers`, `game/zoneLengths.ts#farTrips` | split by the place pair's share, from `marketRule.ts` |

**Don't change**: circles colored by the three purpose groups, `airportMarks`, `attractionMarks`, `networkTips`, station circles, train fill, crowding, City overview, the day tables.

## Old saves and kept results

Saves hold no purpose figures, so nothing converts. Results kept in the browser do (`demandCache.ts`): an older build's has `longer` whole and no `holidays`. The game already shows such a result only until the first new solve replaces it. Until then charts show all of it as Long trips and `allLong` is still right. Picking Holidays in those seconds draws no line widths, as for any purpose with no entry today.
**Don't raise `CACHE_FORMAT`**: that would throw the kept figures away and leave the player waiting with none. The filter isn't remembered, so nobody loads into Holidays.

## Landings

| | What | Model, minutes | Past task (measured) | When |
|---|---|---|---|---|
| 1 | One walk for the weighted long trips | Opus, 60 | T-5958, 56 | after T-7789; may go in before 0.5.2's version is chosen, since no figure moves |
| - | `hh`, `hx` in rows and `Row` | inside H3a (`hh`) and T-6730 F (`hx`) | | the switch |
| 2 | Sim: the share and its answers, nothing shown | Opus, 75 | T-5998, 66 | after the switch |
| 3 | App: Holidays on screen, text, docs | Sonnet, 75 | T-6048, 42 | after 2, same release (0.6) |

2 can be written before the switch lands. 3 must not land without the rows: every place would show a flat 25%.

### Landing 1: one walk

Today `pass_window` (`intercity/pass.rs`) keeps two weighted copies of the long trips' riders (`odw`: by place size, by touristiness; `mw` for turned-round legs) and walks the network twice per destination (`wl`, `mwl`). The holiday share would be a third.
1. Make `DestAssign` and `DestWalk` (`kernel/assign.rs`) take a number of lanes: `flow`, `eflow` as `[f32; L]`, one `Loads` a lane, default 1. A node is skipped when every lane is 0. Transfers and fares stay with one lane. One copy of the walk. `Strategy::fold_start` (`kernel/search.rs`) takes `&mut [f32]` and only `walk` calls it: give it lanes too. `everyday.rs` has its own 8-lane `LaneWalk`, but it knows no planned first waits (`take_entry`), so it can't be used here; leave it.
2. `wl` and `mwl` become one two-lane assign each. `r_loads` keeps its shape, so nothing outside changes.
3. **Count before going on**: in the tree, add the third lane (weight 0.25 for every pair) and count the long trips' solve in WASM instructions, master against tree with 2 lanes and with 3, plus the bytes of the station tables. `checks/lib/wasm-count.mjs#countedWasm` counts any module; `edit-work.mjs` counts track only. `checks/t1177-cross-everyday.mjs` runs the real demand worker in Node and is the one to copy into scratch, with the typical save's network. Not tried: if it isn't counting within 30 minutes, stop and ask the orchestrator for a `perf_bench` pair instead.
4. Take the third lane out again and land the two-lane walk.

**If 3 lanes cost more instructions than master in the same run, use the fallback**: lines and stations keep one "Long trips" row holding both, and either filter draws all long trips there; circles, places, charts of trips and the explorer still split. If 2 lanes cost more too, land nothing. The third table costs S x 4 bytes for each destination station held at once (S stations; `live_w` in `pass_window`, its peak in `stats[1]`), twice that for a window: report it for the big save. `LEAN_OD_BYTES` (256 MB) is only the guard, S x S x 4 at worst. The fallback also applies to networks over that limit.

**The build players get (the `wasm` profile) judges the count** (orchestrator, 12-26): the agents' build is opt-level 1.

**Must stay the same**: every load to the bit (each lane does today's additions in today's order). **The one place a load may differ** (orchestrator, 12-26, no guard): a weighted column whose sum is exactly 0 though its parts aren't, which the signed lean can give. Today its walk is skipped and those riders' lean is lost from the lines; in one walk it is loaded whenever the other lane has riders, which is the right figure. The tests that read `lean_loads` (`intercity/tests.rs` 407, 480) pass unedited.

Checks: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; `node trainworld/checks/gates.mjs --change feature`. One new kernel test beside `kernel/tests.rs` 1523, its comment citing `docs/demand-kernel.md` "Loading and crowding": two lanes in one walk equal two walks, to the bit.

## Production files

- trainworld/sim/src/demand/kernel/assign.rs#DestAssign#DestWalk#take#take_entry#walk#board_entries#run
- trainworld/sim/src/demand/kernel/search.rs#fold_start
- trainworld/sim/src/demand/intercity/pass.rs#pass_window

### Landing 2: sim

1. `market.rs`: `holiday_share(a, b)` for zones and for places by the rule above; `directed_by` untouched. Only the solve's third weight and questions call it, never `zone_row_each`'s other callers.
2. `pass.rs`: third weight = the pair's share; `r_avg` and `r_loads` three long; `lean_loads` 6 to 9 blocks. Lines use the weekday's share on weekends too: the lie, small.
3. `selection.rs`: holiday trips and rail riders beside each long-trip pair of numbers, 4 more a far zone and 4 more a place in the head. `zone_longer_all`'s sums per own place go from 8 to 12 (the far halves times x), inside today's loops, so the work grows by a fixed part and no new scan starts. `zone_legs`: one kind bit for holidays, one for the rest; with neither, today's path to the bit. `station_sel` the same.
4. `market_trip.rs`: one more head number, the pair's holiday share. Its train, car and plane split is the pair's own.
5. The app reads past the new numbers and shows nothing. `t1177-cross-everyday.mjs` and `t1177-data.mjs` read the same blocks: move their offsets with the layout. `lean_loads` going to 9 blocks also changes `demandWorkerMarket.ts#purposeParts`, `marketWindow.ts`, `marketWindow.test.ts` (31-32 build 6 blocks), `demandSums.ts#dayResult` and `intercity/tests.rs` 407 and 480: all in this landing.

Tests: the share is b with x = 0 and 1 with x = 1; both parts add up to the whole for a selection, a place, a line and a station; every old number unchanged. Checks as in landing 1, then `npm run check --prefix trainworld/app` and the two below.
**Master's results, not recorded yet**: the orchestrator runs `node trainworld/checks/t1148-market-rule.mjs` and `node trainworld/checks/t1177-cross-everyday.mjs` on master and writes the results here before landing 2 starts, once the switch is in (it changes t1148).

### Landing 3: app

The table above, the strings, and `marketRule.ts#holidayShare` (its copy of the rule; `t1148-market-rule.mjs` compares it with the sim). Docs: `ui-demand-views.md` "Purpose colours" and "Purpose filter", `demand-market.md`, `regional.md`; wiki `between-cities.md`.
Checks: `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`; `node trainworld/checks/t1148-market-rule.mjs` (against master's result above); gates; one game run on the typical save with `checks/play.mjs`: All, Holidays and Long trips on one line, one station and one city, Holidays + Long trips = master's Long trips. One screenshot of a chart with Airports and Holidays side by side.

**Stop and report** if any trip or rider total moves, if a check fails that passes on master, or if a list outside the table needs its own rule.
Plan-check: derived state none (all of it is part of a solve's answer). Unasked and visible: none. No stop rule uses a fixed speed or memory number. No goal gets further away.

## Text for Anita

- New: **Holidays** (dropdown, legends, charts, panels), yellow. "Long trips" stays as it is.
- New word before "trips": **holiday**, giving "Holiday trips only" and "12,400 holiday trips per day at homes here". The game also says "on a holiday day" for public holidays; they rarely meet.
- Changelog, Demand: "added Holidays to the purpose dropdown and charts in yellow, split off from Long trips, so you can see where resort towns are".
- Hers to look at: yellow beside Airports' olive. Color distance 16, where the closest pair is 22 today (figures from `T-7842.md`). Moving Airports is her call.
