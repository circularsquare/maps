# T-7842 plan: Holidays as their own purpose

Written 2026-12-26 from reading code only: nothing built or run. **Landing 1 is on master (bd0a64022). Landing 2 is next, in the tree t7790 on top of the long trips switch; its parts were brought up to date 12-27 from that tree's code, again by reading only.** Rule, constants, names and colors are settled in `T-7842.md`. Minutes and sizes are estimates unless marked measured.

## Where x is stored

x is the part of a destination's draw that is its holiday extra, 0 to 1. A draw has a nearby part (`a`) and a faraway part (`ta`), so there are three x. (s = the place's min(`inc`, 1)^eps, `s_inc` in `build.rs`.)

| x | Open zone | Place known by its row only |
|---|---|---|
| nearby, visitors from home and abroad | `hol` nearby x s / `a` | 1 - `pop` x min(`inc`, 1)^eps / `a`, never under 0 |
| faraway, visitors from home | `hol` faraway x s / `ta` | its `hh` |
| faraway, visitors from abroad | its place's `hx` | its `hx` |

- **In t7790 now**: `Row.hh`, `Row.hx`, `Place.hh`, `Place.hx`, and `hol` = (zone, faraway, nearby, visits a year) in `ZoneRaw` and `ZoneIn`. `market-rows.json` has `hh` and `hx` on 1,367 places each, all between 0 and 1. `build.rs#build_for` adds `hol`'s extras to `draw_a` and `draw_ta` and then forgets them.
- **Not there: any x of a `Zone`, or a `Place`'s nearby x.** Landing 2 adds them (below). T-7840 then reads them.
- **Faraway x from home is not divided by `th`** (T-7955's factor on a place's draw at home, China only, `T-7600-draws.md`), for zones and places alike. Exactly, a place's share is `hh` / `th`, but `th` is one number for the whole place, so a hotel zone in a poorer town would go over 1, and opening a place would change its Holidays. With `hh` a place's x is exactly its zones' x added up by `ta`, open or closed. The price, in China only: the holiday part of trips is off by 0.7 points on average, by faraway draw, and by up to 11 in a few small places (Sanya 0.80 for 0.85).
- `market_check.py` in t7790 already fails when `hh` x `ta` is off the summed `hol` faraway x s, or `a` - `pop` x s off the summed nearby x s, by over 0.001 of the draw. The second proves the nearby formula on the new `a`.
- No trip sum may read x, but for T-7840's sharing inside a zone.

## The rule

A long trip's holiday part is b + (1 - b) x at the end it visits; b = 0.25 inside a country, 0.40 across a border. Holidays is that part, Long trips the rest. One exception: on networks past the size limit in landing 1, lines and stations show one Long trips row. For one direction from p to q, with G its nearby trips and T its faraway ones (the two terms of `directed_by`, `market.rs`):

    holidays(p to q) = b (G + T) + (1 - b) (G x_near(q) + T x_far(q))

- **A pair's trips are both directions' halves**: p's people visiting q, and q's visiting p. Its share is both directions' holidays over both directions' trips. Pairs whose trips are scaled after the rule (near pairs, changed borders) use that share. "Across a border" is `p.country != q.country`, as in `Rule::factors`.
- A selected place: trips starting there use the far end's x, trips ending there its own x.
- The two b are constants in `purpose.rs` (`HOLIDAY_B`), written into the generated `purposeTable.ts` in landing 3, when the app first reads them. Not in the registry's rule: that is part of the corridor file's key.

## How it reaches the screen

**The calculation keeps one long-trip purpose**, `longer`, whole. No tenth row in `purpose.rs` `TABLE`: its order is a file format and every purpose there has its own trips and timing.
"holidays" is a key only the app knows. In every `purposes` / `byPurpose` map the page holds, `longer` is the rest and `holidays` the part. Trips and riders between places come from a share worked out when asked. Riders on lines and at stations need the solve, because transfers move them: landing 1 makes room for that.

**Follow the list with no change** once `purposes.ts` has the key: the dropdown and Settings (`DemandSelector.tsx`), `PurposeBreakdown.tsx`, `PurposeSplit.tsx` (line, station, city and country panels), `TripGraph.tsx`, `tripText.ts`, `trackHover.ts`, `diagram/view.ts`, `LineInspector.tsx`, `CommutersInspector.tsx`, `carryLoads.ts`, `demandLayers.ts`, `riderSample.ts`, and the code that keeps or merges purposes by key (`demandCache.ts`, `demandAside.ts`, `demandClientPublish.ts`).

| Reader that changes | What |
|---|---|
| `game/purposes.ts` | `PurposeKey` = the model's keys or "holidays"; `PURPOSES` (before Long trips), `COLOUR` `#f0c808`, `purposeWords`; new `allLong(map)`: `longer` plus `holidays` |
| `game/fareEstimate.ts` 95, `game/transitModes.ts` 62 | need every long trip: read `allLong` |
| `workers/demandSums.ts` | `selectionFlows` and `purposeDemand` split; `dayResult` returns the day's parts without `lean`, so it must work out the day's Holidays there, from the weekday's share (landing 2 did the layouts) |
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
| 1 | One walk for the weighted long trips | Opus | T-5958, 56 | **in**, bd0a64022 |
| 2 | Sim: the share and its answers, nothing shown | Opus, 90 | T-5998, 66 | in t7790, once the switch's tests are done and the "before" results below are recorded |
| 3 | App: Holidays on screen, text, docs | Sonnet, 75 | T-6048, 42 | after 2, same release (0.6) |

3 must not land without the rows: every place would show a flat 25%.

### Landing 1: one walk (in)

`DestAssign` and `DestWalk` take a number of lanes, and the weighted copies of the long trips' riders are walked once. Its files: `kernel/assign.rs#DestAssign#DestWalk#take#take_entry#walk#board_entries#run`, `kernel/search.rs#fold_start`, `intercity/pass.rs#pass_window`. Landing 2 needs no change in the first two. What landing 2 takes from it:
- **The third lane is accepted** (orchestrator, 12-26), so lines and stations split too. Players' build, whole solve: typical save 349.24 G before landing 1, 347.23 with two lanes, 348.09 with three; big save 10,405, 10,224 and 10,280 G. One lane's station tables: 0.8 MB typical, 23.7 MB big, twice that for an edit's window. The demand worker's peak on the big save: +34 MB with three.
- **Those counts used 0.25 for every pair**, so working out the real share isn't in them. Landing 2 counts again.
- Networks over `LEAN_OD_BYTES` (about 8,192 stations) have no weighted lanes: lines and stations keep one "Long trips" row holding both, and either filter draws all long trips there. Circles, places, charts of trips and the explorer still split.

### Landing 2: sim

The rule is unchanged. Paths are under `sim/src/demand/intercity/` or `app/src/workers/` unless given; no line numbers, since master and t7790 differ.
1. **x, in `intercity.rs` and `build.rs#build_for`.** `Zone` gets `hol_a` and `hol_ta`, the holiday part of its two draws (0 in the literal, added in the `hol` loop beside `draw_a` and `draw_ta`): 16 bytes a zone. `Place` gets `hol_a`: with rows, (`a` - `pop` x `inc`^eps), never under 0; without rows, its zones' added up, where `draw_a` is. Its faraway extra is `hh` x `draw_ta`. One method for the holiday draws of a zone or place, `holiday_rates(abroad)` (a zone's also needs its place's `hx`): its `pair_rates()` with `a` and `ta` replaced by the extras; abroad, `ta` becomes `hx` x `draw_ta`.
2. **The share, in `market.rs`.** The rule in one line of existing code: holidays(p to q) = b x `directed_with`(q's `pair_rates`) + (1 - b) x `directed_with`(q's `holiday_rates`), the same factors and curves for both. New `holiday_parts`: both directions' shares of two zones (and of a zone and a place, and of two places) and the pair's share. No trips in a direction: its share is b. Near pairs have no faraway trips since the switch (`bt` is 0 under `near_km`), so their share is b + (1 - b) x_near and needs no curves. `zone_row_each` hands its callback the two directions' shares, worked out from the curves it already has for the far place; `zone_row` and `ClosedPlace#eachway` do the same. `api.rs#place_trip_bands` ignores them.
3. **The third lane.** `setup.rs#set_served` stores the pair's share in `Pair` as a u16 (65,535ths), the same for its two ways. `Pair` has 3 spare bytes, so it stays at 32. `pass.rs`: `WEIGHTS` 3, that share as the third entry of `wts`, and `r_loads`, `r_avg` three long. `r_loads` and `r_avg` are read in `costs.rs`, `logsum.rs`, `pass.rs`, `exports.rs` (first pass, averaging, capacity) and `mem.rs`: all but `lean_loads` and the types loop over them already. Lines use the weekday's share on weekends too: the lie, small.
4. **`lean_loads` goes from 6 to 9 blocks**: holiday segment loads, boardings, alightings as blocks 6 to 8. It matches a two-long pattern, so extend it. Readers that change: `demandWorkerMarket.ts#purposeParts` (length, sum, loop), `marketWindow.ts#applyWindow` (also scales (6 + b) x N + k), `demandSums.ts#dayResult`, `marketWindow.test.ts`, `intercity/tests.rs` (`rush_days_lean_towards_smaller_places`, `rush_days_lean_towards_touristy_zones`: the length only), comments in `demandProtocol.ts`. `addParts`, `demandWorkerSolve.ts` and `demandWorkerTools.ts` pass it on whole. **The trap is `dayResult`**: its test for `6 * nr` just gives no lean when it fails, so rush days and weekends would lose theirs with no error.
5. **`selection.rs`: 4 more numbers a far zone and 4 more a place, added at the end** so no old offset moves: holiday trips and rail riders of those starting in the selection, then of those ending there. `SEL_Z` + 4; `head_len` 1 + 16 x places, the new ones from 1 + 12 x places. Trips starting use the direction from the selection, trips ending the direction to it. `selection`, `selection_all` (kept, lumped and closed places) and `selection_rail` (both branches) fill them; `dense` must copy only its 4 x places, not the rest of the head. Readers: `demandSums.ts#SEL_Z` and `#intercityHead`; `t1177-cross-everyday.mjs#layout` and `#block` (12 to 16 x places, 48 to 52 a row). The rest take the lengths from these.
6. **`zone_legs`: two new kind bits**, 9 the holiday part of the long trips, 10 the rest, used with bit 0. Neither or both: today's path, to the bit (a test asks with every bit set). The everyday loop starts on `kinds >> 2`, so mask the new bits out there. All modes come from `zone_longer_all`, rail from each pair's direction.
7. **`market_trip.rs`: `MT_HEAD` 29 to 30**, `h[29]` = the holiday share of the long trips counted, weighted by `t` in `market_trip_w`: the direction's for a selection, the pair's when `both`. -1 where there are none or a place isn't open (`head_from_rows`). Its train, car and plane split is the pair's own. Readers: `demandProtocol.ts#MARKET_TRIP_LAYOUT`; `demandWorkerQuery.ts`, whose empty answer lists the -1 entries. The rest use the constant.

### Landing 2, brought up to date 12-27

| The plan said | Now | Why |
|---|---|---|
| x comes from landing 2 or T-7840, as ratios | landing 2, stored as draws (`hol_a`, `hol_ta`) | neither is built. As draws the share needs no second trip formula and no division by an empty draw. T-7840's x is `hol_a` / `draw_a` and `hol_ta` / `draw_ta` |
| Only the solve and questions call `holiday_share`, never `zone_row_each`'s other callers | `zone_row_each` hands the shares out | it holds the curves already; asking again would work them out twice for every pair of a selection. Its one other caller ignores them |
| (nothing on when a line's share is worked out) | once, when the pairs are made | each period and round passes over every pair, and a far pair's share needs two curves |
| `zone_longer_all` 8 to 12 sums | 8 to 16 | the switch left one set of 8 (four, then the same by touristiness). b and `hx` differ across a border, so it needs two holiday sums out (g, t) and the abroad part of the two sums back, each also by touristiness. Still no new scan. Rush days work from the two `directed_by` in the loop over far places. The comment above `sums` about abroad and home apart is stale: put it right |
| `station_sel` the same | left out | it isn't split by purpose: `per.st` holds commutes and outings too. A station's Holidays come from blocks 7 and 8 of `lean_loads` |
| Move the offsets in `t1177-data.mjs` | no change there | it reads no blocks |
| `HOLIDAY_B` into `purposeTable.ts` | landing 3 | nothing in the app reads it before then |
| (`lane3.patch`) | don't apply it | it still applies cleanly to t7790 (`git apply --check`, 12-27), but it is the measuring one: 0.25 for every pair, a probe export, a `black_box`. `lane3.py` writes to another tree |

## Production files

- `trainworld/sim/src/demand/purpose.rs#HOLIDAY_B` (new)
- `trainworld/sim/src/demand/intercity.rs#Zone#Place#Pair#holiday_rates` (the last new)
- `trainworld/sim/src/demand/intercity/build.rs#build_for`
- `trainworld/sim/src/demand/intercity/market.rs#holiday_parts#zone_row_each#zone_row#ClosedPlace#eachway` (the first new)
- `trainworld/sim/src/demand/intercity/setup.rs#set_served`
- `trainworld/sim/src/demand/intercity/pass.rs#WEIGHTS#pass_window`
- `trainworld/sim/src/demand/intercity/costs.rs#Pass`
- `trainworld/sim/src/demand/intercity/logsum.rs#Period`
- `trainworld/sim/src/demand/intercity/exports.rs#lean_loads#selection_all_day`
- `trainworld/sim/src/demand/intercity/selection.rs#SEL_Z#Selection#head_len#dense#selection#selection_all#selection_rail#zone_legs#zone_longer_all`
- `trainworld/sim/src/demand/intercity/market_trip.rs#MT_HEAD#head_from_rows#market_trip_w`
- `trainworld/sim/src/demand/intercity/api.rs#place_trip_bands`
- `trainworld/sim/src/demand/intercity/tests.rs`
- `trainworld/sim/src/demand/intercity/t7789.rs`
- `trainworld/app/src/workers/demandWorkerMarket.ts#purposeParts`
- `trainworld/app/src/workers/marketWindow.ts#applyWindow`
- `trainworld/app/src/workers/marketWindow.test.ts`
- `trainworld/app/src/workers/demandSums.ts#SEL_Z#intercityHead#dayResult`
- `trainworld/app/src/workers/demandProtocol.ts#MARKET_TRIP_LAYOUT`
- `trainworld/app/src/workers/demandWorkerQuery.ts`
- `trainworld/checks/t1177-cross-everyday.mjs#layout#block`
- `trainworld/docs/demand-market.md`
- `trainworld/docs/demand-timing.md`

### Landing 2's tests and checks

**Before it starts** (orchestrator, in t7790, once the switch's own tests are done). The switch is uncommitted there, so keep what landing 2 is compared with: its diff (`git -C .tw-trees/t7790 diff --binary HEAD`, and any new files) and its demand WASM, in `artifacts/trainworld/scratch/t7842/switch/`. **Done 12-27 00:34 for the diff and the new files (new-files.tgz); the builder saves the WASM as its first step**, `cp -r trainworld/app/src/wasm/demand` into that folder as `wasm-demand`, before it changes any code. Then, from the tree's root with its WASM current (`venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`):

| Command | Record | Time | Result |
|---|---|---|---|
| `node trainworld/checks/t1148-market-rule.mjs` | the three PASS or FAIL lines with their worst figures, and the London - Paris line | 91 s in the nightly run on master; longer now that it compares the pairs twice | 12-27 00:35, the old holiday zone files in data/packs: 3 PASS. Pairs 2046: worst car 0.0022 min, reference 0.0079 min, plane share 3.2e-7, trips 5.9e-8. With FR-GB at 5 and DE-FR at 0.2: 2048, the same four. London - Paris 346 km, car 678.2 min, plane 940.4 min, plane share 83.7%, 30731 a weekday each way |
| `node trainworld/checks/t1177-cross-everyday.mjs` | PASS or the first failed line, and the whole JSON line | not known: the 21 s in the notes is a run that failed early | under a minute. PASS; the JSON line is in artifacts/trainworld/scratch/t7842/switch/t1177.out |

**Tests in Rust** (fixture: `resort_towns_join_a_zones_ground_attraction` puts `hol` in packs): the share is b with no extras and 1 when the whole draw is extra, at home and abroad; holidays + the rest = the whole for a selection, a place, a line and a station; `selection_all` + `selection_rail` = `selection` for the new numbers (read them packed, `dense` leaves them out); `zone_legs` with bit 9 + with bit 10 = bit 0 alone, on a weekday, a Saturday and a rush day. `selection_all_and_rail_match_selection` and `zone_legs_add_up_to_a_whole_place_selection` pass unedited.
**The builder runs**: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `... test --demand`, then `... wasm`; `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change feature`; the two checks above, equal to the recorded results (t1177's JSON to the digit).
**The landing agent runs**, on the players' build (`wasm` profile), the switch against landing 2, for `typical` and `big`: `node artifacts/trainworld/scratch/t7842/count-figures.mjs <maps root> <label> artifacts/trainworld/scratch/t7842/<save>-net.json <wasm>`, then `python artifacts/trainworld/scratch/landing/figrest.py <label> <label>`. Every old number equal to the bit; only `lean`, longer by three blocks, may differ. Expect about +0.86 G typical and +56 G big, as counted for landing 1; **if it is clearly more, report before landing**.

### Landing 3: app

The table above, the strings, and `marketRule.ts#holidayShare` (its copy of the rule; `t1148-market-rule.mjs` compares it with the sim). Docs: `ui-demand-views.md` "Purpose colours" and "Purpose filter", `demand-market.md`, `regional.md`; wiki `between-cities.md`.
Checks: `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`; `node trainworld/checks/t1148-market-rule.mjs` (against the result recorded above); gates; one game run on the typical save with `checks/play.mjs`: All, Holidays and Long trips on one line, one station and one city, Holidays + Long trips = master's Long trips. One screenshot of a chart with Airports and Holidays side by side.

**Stop and report** if any trip or rider total moves, if a check fails that passes on master, or if a list outside the table needs its own rule.
Plan-check: derived state, the pair's share beside each pair (made with the pairs, never updated alone); the rest is part of a solve's answer. Unasked and visible: none. No stop rule uses a fixed speed or memory number. No goal gets further away.

## Text for Anita

- New: **Holidays** (dropdown, legends, charts, panels), yellow. "Long trips" stays as it is.
- New word before "trips": **holiday**, giving "Holiday trips only" and "12,400 holiday trips per day at homes here". The game also says "on a holiday day" for public holidays; they rarely meet.
- Changelog, Demand: "added Holidays to the purpose dropdown and charts in yellow, split off from Long trips, so you can see where resort towns are".
- Hers to look at: yellow beside Airports' olive. Color distance 16, where the closest pair is 22 today (figures from `T-7842.md`). Moving Airports is her call.

## Landing 2: from its second check (T-7842-L2-check.md, 12-27; it wins over the steps above)

- **Run the edited TS test**: the plan edits [marketWindow.test.ts], but line 133 only runs `npm run check --prefix trainworld/app` (typecheck only). Add `npm run test:ts --prefix trainworld/app src/workers/marketWindow.test.ts` (allowed by [worker_allowlist.py]). All other builder commands in line 133 are allowed by [worker_allowlist.py].
   - **Before-launch results**: the Result column for `t1148-market-rule.mjs` and `t1177-cross-everyday.mjs` ([T-7842-plan.md]) is still blank; record them on the switch before launching Landing 2.
   - **Docs heading & two small sim details**: name the `docs/` heading the new Rust tests will cite (e.g. `docs/demand-market.md` "Distances and the regional API" / `docs/demand-timing.md`). In [market_trip.rs], accumulate `hol_w` per zone pair (including each lumped pair before lumping into one `tally` call) so lumped pairs don't all take `lump_at`'s share; in [build.rs], clamp `r.hh` and `r.hx` to `[0., 1.]` (0 if non-finite).

### Main questions

- **Do holidays and the rest always add up to today's long trips (place, pair, line, station, across a border)?**
  Yes. In [build.rs] and [build.rs], `0 <= hol_a <= draw_a` and `0 <= hol_ta <= draw_ta` for every zone and place, and `sum(z.hol_a) == p.hol_a`, `sum(z.hol_ta) == p.hh * p.draw_ta`, `sum(p.hx * z.draw_ta) == p.hx * p.draw_ta` (open or closed, domestic or abroad). Near pairs have `bt == 0` ([intercity.rs]), so `b + (1 - b) * x_near` is exact. In [selection.rs], 16 sums (8 existing + 4 out-holiday + 4 back-abroad, each with its `q.tour` partner) split domestic and cross-border arrivals cleanly without double-counting, and `zone_legs` bit 9 + bit 10 = bit 0 for all modes and rail. For lines and stations, `Pair::hol` is symmetric across both directions (matching `pair.trips = (ab + ba) / 2` in [pass.rs]) and walks the same strategy as `all`, getting identical MSA averaging and capacity scaling in [exports.rs].
- **Is every reader of `lean_loads`, selection's numbers, and `market_trip`'s head named?**
  Yes. Checked across the repo:
  - `lean_loads` / `parts.lean`: [exports.rs], [demandWorkerMarket.ts], [marketWindow.ts], [marketWindow.test.ts], [demandSums.ts] (`6 * nr` trap), `intercity/tests.rs` lines 407 and 480, `demandProtocol.ts` comments. [busmerge.rs] `out_loads3` chunks by `3 * nd`, so 9 blocks work unchanged; `addParts`, `demandWorkerSolve.ts`, and `demandWorkerTools.ts` pass it whole.
  - Selection layout: [selection.rs] (`SEL_Z`, `head_len`, `dense` line 174 slice fix), [demandSums.ts], [t1177-cross-everyday.mjs]. `t4720.rs:56` and `demandWorkerQuery.test.ts:76` use the constants.
  - `market_trip` head: [market_trip.rs], [demandProtocol.ts], [demandWorkerQuery.ts]. `game/trip.ts:337`, `t2216.rs:185`, and `tests.rs:1216` use the constant.
  - `zone_row_each` / `ClosedPlace::eachway`: [api.rs], [t7789.rs], `market.rs`, `selection.rs` — all named.
- **Can the pair's share be kept in `Pair`'s spare bytes without moving what is saved or sent?**
  Yes. `Pair` ([intercity.rs]) has 29 field bytes (`trips: f64` align 8, `a/b/corridor: u32`, `car: Cost` 8 bytes, `band: u8`) -> `size_of::<Pair>() == 32` (3 padding bytes). Adding `hol: u16` uses 31 bytes and keeps `size_of::<Pair>() == 32`. `Pair` is internal Rust memory only (`#[derive(Clone)]`, never serialized, saved, or sent across WASM).
