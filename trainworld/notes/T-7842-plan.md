# T-7842 plan: Holidays as their own purpose

Landing 1 is on master (bd0a64022). Landing 2, the sim part, is in the tree t7790, uncommitted; how it works is in `docs/demand-market.md` "The holiday share" there and its results are in the tree's `notes/T-7842.md`. **Landing 3, the app part, is next, in the same tree on top.** Its part here was written 2026-12-27 from the tree's code by reading only: nothing built or run. Rule, constants, names and colors are settled in `T-7842.md`. Minutes are estimates unless marked measured.

## The rule

A long trip's holiday part is b + (1 - b) x at the end it visits; b = 0.25 inside a country, 0.40 across a border; x is the part of the destination's draw that is its holiday extra, 0 to 1. Holidays is that part, Long trips the rest. One exception: on networks past the station limit, lines and stations show one Long trips row ("Networks over the station limit"). For one direction from p to q, with G its nearby trips and T its faraway ones:

    holidays(p to q) = b (G + T) + (1 - b) (G x_near(q) + T x_far(q))

- **A pair's trips are both directions' halves**: p's people visiting q, and q's visiting p. Its share is both directions' holidays over both directions' trips. "Across a border" is `p.country != q.country`.
- A selected place: trips starting there use the far end's x, trips ending there its own x.
- The two b are `HOLIDAY_B` in `purpose.rs`, written into the generated `purposeTable.ts` in landing 3. No trip count may read x.
- Faraway x from home is a place's `hh`, not divided by `th` (T-7955's factor, China only). The price: the holiday part there is off by 0.7 points on average and by up to 11 in a few small places (Sanya 0.80 for 0.85).

**The calculation keeps one long-trip purpose**, `longer`, whole. "holidays" is a key only the app knows. In every `purposes` / `byPurpose` map the page holds, `longer` is the rest and `holidays` the part; both are written together, always.

## Landings

| | What | Model, minutes | Past task (measured) | When |
|---|---|---|---|---|
| 1 | One walk for the weighted long trips | Opus | T-5958, 56 | in, bd0a64022 |
| 2 | Sim: the share and its answers, nothing shown | Opus | T-5998, 66 | done and reviewed 12-27, in the tree |
| 3 | App: Holidays on screen, text, docs | Sonnet, 90 | T-6048, 42 | once landing 2's builder has stopped; same release (0.6) |

3 must not land without the holiday rows: every place would show a flat 25%.

## Landing 2: files, and what its landing still checks

`sim/src/demand/`: `purpose.rs#HOLIDAY_B`; `intercity.rs#Zone#Place#Pair#holiday_rates`; `intercity/build.rs#build_for`; `market.rs#holiday_parts#zone_row_each#zone_row#ClosedPlace#eachway`; `setup.rs#set_served`; `pass.rs#WEIGHTS#pass_window`; `costs.rs#Pass`; `logsum.rs#Period`; `exports.rs#lean_loads#selection_all_day`; `selection.rs#SEL_Z#Selection#head_len#dense#selection#selection_all#selection_rail#zone_legs#zone_longer_all`; `market_trip.rs#MT_HEAD#head_from_rows#market_trip_w`; `api.rs#place_trip_bands`; `tests.rs`; `t7789.rs`; `t7842.rs` (new).
`app/src/workers/`: `demandWorkerMarket.ts#purposeParts`; `marketWindow.ts#applyWindow`; `marketWindow.test.ts`; `demandSums.ts#SEL_Z#intercityHead#dayResult`; `demandProtocol.ts#MARKET_TRIP_LAYOUT`; `demandWorkerQuery.ts`. Also `checks/t1177-cross-everyday.mjs#layout#block`, `docs/demand-market.md`, `docs/demand-timing.md`.

**Its builder's results to match** (the switch, recorded 12-27, in `artifacts/trainworld/scratch/t7842/switch/`): t1148 3 PASS (`t1148.out`: worst car 0.0022 min, reference 0.0079 min, plane share 3.2e-7, trips 5.9e-8); t1177 PASS (`t1177.out`, to the digit).
**The landing agent runs**, on the players' build (`wasm` profile), the switch against landing 2, for `typical` and `big`: `node artifacts/trainworld/scratch/t7842/count-figures.mjs <maps root> <label> artifacts/trainworld/scratch/t7842/<save>-net.json <wasm>`, then `python artifacts/trainworld/scratch/landing/figrest.py <label> <label>`. Every old number equal to the bit; only `lean`, longer by three blocks, may differ. Expect about +0.86 G typical and +56 G big; **if it is clearly more, report before landing**.

## Landing 3: app

### What landing 2 gives

| Data | Where the holiday part is |
|---|---|
| `parts.lean`, 9 blocks of `nr` | blocks 6, 7, 8: holiday riders on segments, boardings, alightings, the weekday's. No `lean` at all on a network over the station limit |
| A selection, per place `p` and end `dir` | `1 + 12 * P + 4 * p + 2 * dir`: all, then + 1 rail. One way, like the long trips: times `LONG_LEGS` |
| A selection, per far zone row `r` | the last 4 of `SEL_Z`: `r + 4 + 8 + 6 * CROSS_KINDS.length + 2 * dir`: all, then + 1 rail. Times `LONG_LEGS` |
| `zone_legs` kinds | with bit 0: bit 9 holidays alone, bit 10 the rest alone. Already in legs |
| `market_trip` head | `v[29]`: the share, -1 with no trips |

### Every reader of the purposes, and what changes

Paths under `app/src/`. Steps in this order.

| # | Reader | Change |
|---|---|---|
| 1 | `sim .../purpose.rs#render_ts`, `game/purposeTable.ts` | write `export const HOLIDAY_B = [0.25, 0.4] as const;` (inside a country, across a border); regenerate, never by hand |
| 2 | `sim .../market_trip.rs#head_from_rows` | one line: `h[29]` = `holiday_parts` of the two places, the pair's (`.1`). Today -1. So t1148 can compare the page's copy of the rule. **Approved changed result**: `t7842.rs`'s last assert, `-1.` becomes that share; there are no trips there, so no figure moves. Its comment and the -1 in `demandProtocol.ts` follow |
| 3 | `game/purposes.ts` | `PurposeKey` = the model's keys or "holidays"; in `PURPOSES` just before `longer`; `COLOUR` `#f0c808`; `purposeWords` ("holiday"). New `isLong(key)`: `longer` or `holidays`. New `splitFilter(filter, holidays, longer)`: "longer" when `filter` is "holidays", `holidays` is 0 and `longer` is over 0, else `filter` |
| 4 | `workers/demandSums.ts#purposeDemand`, `#dayViews` | `dayViews` works out once, from the weekday's `input.res`, each route node's holiday share for segments, boardings and alightings: block 6, 7 or 8 over `longer`'s own number, held to 0 to 1, 0 where either is missing. `purposeDemand` takes them on every kind of day: `holidays` = the day's `longer` x share, `longer` = the day's `longer` - that. It writes `holidays` whenever it writes `longer`, zeros without `lean`. **Never call `dayFactor` with "holidays"**: an unknown key gives work's factor with no error; type `PURPOSE_INDEX` by the model's keys so the typecheck refuses it. `dayResult` doesn't change |
| 5 | `demandSums.ts#selectionFlows` | the numbers above: `holidays` = them, `longer` = whole - them, "all" = whole; both keys in `byPurpose` |
| 6 | `workers/demandQueries.ts#purposeModes` | the mask line: `longer` asks `REG_LONG` and bit 10, `holidays` `REG_LONG` and bit 9, named beside `REG_LONG` as `1 << (2 + EVERYDAY_KEYS.length)` and the next. `REG_ALL` stays. `bareKinds` already gives none for both |
| 7 | `map/purposeRows.ts` 31 | `isLong(key)`: Holidays has long trips' timing |
| 8 | `game/demand.ts`, new `allLong(dv)` | `PurposeLine`s of `longer` and `holidays` added up by line. `game/fareEstimate.ts` 95 and `game/transitModes.ts` 62 read it instead of `longer`. Adding two fare estimates would not do: the estimate works from each line's mean trip length |
| 9 | `game/carryLoads.ts` | new `purposeOnLine(dv, lineId, filter)`: `splitFilter` with that line's `ridersPerDay` under both keys. `lineLoadsFor` starts with it, so line widths (`map/demandLayers.ts`), hovers and stretches all follow |
| 10 | `map/trackHover.ts` (`lineTip`, `edgeRiders`), `diagram/view.ts` ~651, `ui/inspector/LineInspector.tsx#stretchLooks` | where a hover names the purpose, `purposeOnLine(...)`'s name in place of the filter's. `edgeRiders` adds up several lines: the first line whose answer isn't the filter names it. `busRows` calls `dailyRiders` and names the purpose itself, so it uses `purposeOnLine(dv, l.id, purpose)` too.|
| 11 | `ui/inspector/PurposeSplit.tsx` | the parts follow the list. The highlighted part (`shown`) is `splitFilter`'s on the split's own two numbers |
| 12 | `game/trip.ts` | `MarketPeriod.holidays` = trips x `v[29]`, 0 when that is under 0; `mergeMarketPeriods` adds it up; `marketKinds` returns it in legs; `MarketShown.long?` = the key asked for, when the filter is one of the two |
| 13 | `map/tripView.ts` | `longOnly` (a boolean) becomes `long: "longer" \| "holidays" \| null` through `explore`, `farEnd`, `exploreMarket`. `exploreMarket` keeps that part of each period before merging: trips, rail, air and car x the period's share, or 1 - it. `farEnd` 596 asks `byPurpose` for that key; `beforeLine` 270 and `riderTrip` 487 use `isLong`. `noLongTrips` keeps `purpose: "longer"`, so `TripInspector.tsx` 435 doesn't change |
| 14 | `ui/inspector/MarketTrip.tsx` | words by `m.long` (strings below). Under All purposes the panel stays as it is (orchestrator, 12-27: a new hover line there wasn't asked for, so it is left out). The heading (`marketTrip.interCityPeriod`, ~448) is `tripInspector.purposePeriod` with `purposeName(m.long)` when Holidays is picked |
| 15 | `ui/inspector/OneRider.tsx` 64, 65 | `isLong` in both |
| 16 | `game/marketRule.ts` | `MarketRow` gets `hh?`, `hx?`; new `holidayShare(a, b)`, a pair's share by "The rule": `directed` once with q's `a` and `ta` and once with its extras (`a` - `pop` x min(`inc`, 1)^`RULE.eps`, never under 0; `ta` x `hh`, or `hx` abroad), `pairFactors` both ways, curves 1 and 0 under `RULE.near_km`; b alone with no trips. `rowsAnswer` fills `holidays` with it |
| 17 | `game/zoneLengths.ts#farTrips`, `game/tripLengths.ts#purposeLayers`, `ui/inspector/TripGraph.tsx` | `FarTrips.holidays` = `holidayShare` x (`v.trips` - `v.commutes`), 0 before the rows are in; `purposeLayers` puts it in `holidays`, the rest in `longer`. The graph asks `loadMarketRows()` only when it shows Purpose, and lists `marketRowsReady.value` in its memo |

**Follow the list or the keys with no change** (checked one by one): `DemandSelector.tsx` (dropdown and Settings), `PurposeBreakdown.tsx` (pie, legend, timing), `CityDetails.tsx`, `CommutersInspector.tsx`, `CityInspector.tsx`, `tripText.ts`, `trip.ts#tripMix`, `riderSample.ts`, `farChunks.ts`, `commuterView.ts` 1172 (one more question a selection), `selectionTotal.ts`, `intercityView.ts`, `demandCache.ts`, `demandAside.ts`, `demandClientPublish.ts` (they merge by key, so both must always be there), `demandSums.worker.ts`, `packDays`, `alignParts`, `demandWorkerQuery.ts#baseLegs`.
**Don't read the split at all**: bubbles by the three purpose groups, `airportMarks`, `attractionMarks`, `networkTips`, `demandViews.ts`, station circles, train fill, crowding, city overview, money.

### Changed from the old plan, 2026-12-27

- `dayResult` works out nothing: the share is taken once from the weekday, for every kind of day, in `purposeDemand`. One place in place of two, and no second path for weekends. The lie, small: a weekend's lean towards touristy places isn't in a line's Holidays.
- `intercityView.ts` and `selectionTotal.ts` left the table: they go by key. New in it: `purposeRows.ts` alone for timing, `PurposeSplit.tsx`, `trackHover.ts`, `diagram/view.ts`, `LineInspector.tsx`, `TripGraph.tsx`, `demandLayers.ts` through `carryLoads.ts`.
- t1148 could not compare the share: it asks about places that aren't open, where `h[29]` was -1. Hence step 2.
- Holidays picked before the first new solve no longer draws no line widths (below). `docs/regional.md` states no rule this changes.

### Networks over the station limit, and old kept results

The limit is `LEAN_OD_BYTES`, about 8,192 stations in one connected network. One world can have such a network beside a small one, so the rule goes line by line: **a line with long-trip riders and no Holidays wasn't split** (a split one is at least 25% Holidays). The player sees, on such a network:
- The purpose bar of a line, a station or a city: one dark green part, "Long trips: 31% of riders", holding both. No yellow part.
- With **Holidays** picked: the line's width, its hover and its stretches count all its long trips, and the hover says "Long trips only". The bar's Long trips part is the highlighted one.
- With **Long trips** picked: the same numbers, the same words.
- Bubbles, a selection's pie and timing, far bubbles, the trip length graph and the trip explorer split as everywhere.

No notice says so. Results kept in the browser by an older build have `longer` whole and no `holidays`; the same rule shows them right until the first new solve replaces them. **Don't raise `CACHE_FORMAT`.** Saves hold no purpose figures, so nothing converts, and the filter isn't remembered.

## Production files

- `trainworld/sim/src/demand/purpose.rs#render_ts`
- `trainworld/sim/src/demand/intercity/market_trip.rs#head_from_rows`
- `trainworld/sim/src/demand/intercity/t7842.rs`
- `trainworld/app/src/game/purposeTable.ts`
- `trainworld/app/src/game/purposes.ts`
- `trainworld/app/src/game/demand.ts#allLong`
- `trainworld/app/src/game/fareEstimate.ts#estimateFares`
- `trainworld/app/src/game/transitModes.ts`
- `trainworld/app/src/game/carryLoads.ts#lineLoadsFor#purposeOnLine`
- `trainworld/app/src/game/trip.ts#MarketPeriod#readMarketPeriod#marketKinds#mergeMarketPeriods#MarketShown`
- `trainworld/app/src/game/marketRule.ts#MarketRow#holidayShare#rowsAnswer`
- `trainworld/app/src/game/zoneLengths.ts#farTrips`
- `trainworld/app/src/game/tripLengths.ts#FarTrips#purposeLayers`
- `trainworld/app/src/workers/demandSums.ts#selectionFlows#PURPOSE_INDEX#purposeDemand#dayViews#dayViewsOf`
- `trainworld/app/src/workers/demandQueries.ts#purposeModes`
- `trainworld/app/src/workers/marketWindow.test.ts`
- `trainworld/app/src/map/purposeRows.ts#purposeRows`
- `trainworld/app/src/map/tripView.ts#explore#exploreMarket#farEnd#riderTrip`
- `trainworld/app/src/map/trackHover.ts#lineTip#edgeRiders`
- `trainworld/app/src/diagram/view.ts`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#stretchLooks`
- `trainworld/app/src/ui/inspector/PurposeSplit.tsx#PurposeSplit`
- `trainworld/app/src/ui/inspector/MarketTrip.tsx#MarketTrip`
- `trainworld/app/src/ui/inspector/OneRider.tsx`
- `trainworld/app/src/ui/inspector/TripGraph.tsx`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/checks/t1148-market-rule.mjs#compare`
- `trainworld/docs/demand-market.md`
- `trainworld/docs/ui-demand-views.md`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/wiki/between-cities.md`

**Docs**: `demand-market.md` "The holiday share", its last line "The app reads past all of these for now." -> where the app splits, and the line-by-line rule above. `ui-demand-views.md` "Purpose colours" (Holidays yellow, 16 from Airports' olive, now the closest pair), "Purpose filter", the lists of purposes at the selection's inspector, its Timing and "Inter-city trips". `ui-inspectors.md`: the graph by purpose, riders by purpose, the explorer under a filter. Wiki, under "Holiday places": "In the purpose list, long trips are split into Holidays and Long trips. Every extra trip to a holiday place is a holiday, and so are {{sim/src/demand/purpose.rs:HOLIDAY_B[0]*100|0}}% of the other long trips inside a country and {{sim/src/demand/purpose.rs:HOLIDAY_B[1]*100|0}}% across a border."

## Text for Anita

New messages get new keys and a note in `context.json`; no old message changes, so no translation goes stale. The other languages come with the release's translation pass.

| Where | Old -> new | Seen by her |
|---|---|---|
| Dropdown, legends, charts, panels (`purposes.holidays`) | none -> **Holidays** | yes, her split; yellow is hers |
| The word before "trips" (`purposes.holidayWord`): "Holiday trips only", "12,400 holiday trips" | none -> **holiday** | **no** |
| Explorer, Holidays picked, under half a trip | "Under one long trip" -> **Under one holiday trip** | **no** |
| Explorer, hover of the count | "{amount} long trips {day} {where}: visits, business and leisure trips of 25 km and more" -> **{amount} holiday trips {day} {where}** | **no** |
| Explorer, end of the mode hovers | "the {amount} long trips {day} between the two ends" -> **the {amount} holiday trips {day} between the two ends** (and without the amount, as now) | **no** |
| Explorer, a period's hover | "{period}: {amount} long trips, transit {share}" -> **{period}: {amount} holiday trips, transit {share}** | **no** |
| Explorer, the train part's hover | "Long trips in the {period}: every pair of 6 km areas between the two ends, added up by its trips; the period with most of them" -> **Holiday trips in the {period}: ...** the rest the same | **no** |

- **Reused as they are**: the explorer's count "12k holiday trips" (`tripText.tripsAmount`), its heading "Holidays, midday" (`tripInspector.purposePeriod`), "{purpose} trips only" (`trackHover.tripsOnly`), "No trips in this scope". "Long trips" and all its messages stay.
- Changelog, not seen: `venv/Scripts/python.exe trainworld/tools/changelog.py add "added Holidays to the purpose dropdown and charts in yellow, split off from Long trips, so you can see where resort towns are" --area demand --task T-7842 --by t7790`.
- Hers to look at: yellow beside Airports' olive. Color distance 16, where the closest pair is 22 today. Moving Airports is her call. The screenshot below is for this.

## Landing 3's checks

From the tree's root, in this order. App logic budget: no benchmarks, one game run.
1. After steps 1 and 2: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand write_purpose_table -- --ignored`, then `... agent_cargo.py test --demand`, then `... agent_cargo.py wasm`.
2. `npm run check --prefix trainworld/app`.
3. `npm run test:ts --prefix trainworld/app src/workers/marketWindow.test.ts`, the same with `src/workers/purposeRows.test.ts`, `src/workers/demandWorkerQuery.test.ts` and `src/map/demandLayers.test.ts`. Add one case to the first, in its `dayViews` part: a line with `lean` gives Holidays + Long trips = the whole `longer`, on a weekday and a Saturday, and one without `lean` gives Holidays 0, Long trips whole, and `lineLoadsFor(..., "holidays")` equal to `longer`'s loads.
4. `node trainworld/checks/i18n.mjs`; `node trainworld/checks/t1148-market-rule.mjs`: 3 PASS, the worst figures as in "Landing 2", plus a new one, the holiday share, within 1e-4 of `h[29]` on every pair.
5. **The game run**, own Vite, about 5 minutes: `node trainworld/checks/dev-nowatch.mjs <port>` with the brief's port, then `node trainworld/checks/play.mjs start artifacts/trainworld/perfbench/saves/player-typical.save --port <port> --cores 3 --timeout 170`, `... play.mjs do "wait.final()" --timeout 170` (ask again if it times out). Pick a purpose with `page.selectOption(".purpose-filter select", "holidays")`, and "all", "longer". Look at one line, one of its stations, one bubble selection and one far trip opened from it:
   - Under All, each list's purposes add up to its total. That total isn't made from the split, so it shows nothing was lost or counted twice.
   - The line's hover, the selection's count and the explorer's count under Holidays plus the same under Long trips = the Holidays and Long trips rows under All (rounding aside).
   - The explorer reads "... holiday trips" under Holidays. The city's trip length graph on Purpose has both layers.
   - No page errors. `play.mjs stop` at the end.
6. **Two screenshots** in `artifacts/trainworld/review/`: `t7842-pie.png`, a selection's pie and legend where Airports and Holidays both show, readable at full size; `t7842-map.png`, the map with Holidays picked, the yellow swatch in the dropdown and a line's hover saying "Holiday trips only" in view.
7. `node trainworld/checks/gates.mjs --change feature`.

**Stop and report** if any trip or rider total moves, if a check fails that passes on master, if a Rust assert other than the one in step 2 needs changing, or if a list outside the table needs its own rule.
The unsplit network can't be seen in the game run (the save has 690 stations); the case in step 3 stands for it.
