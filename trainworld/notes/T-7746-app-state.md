# App state batch: families, best first

Read from the code on master, 2026-12-24. Nothing was run. All line counts are guesses.

## 1. fare-inputs: the sim holds every fare input twice

- Fixes: T-6525 here. Before it, by the code's own notes: T-1626, T-3578, T-3740.
- Now: `DemandApi` (`sim/src/demand/api/setup.rs`) and `IntercityApi` (`intercity/exports.rs`) have the same eight setters,
  nearly word for word (`set_fares`, `_mul`, `base_mul`, `base_at`, `_zones`, `_weight`, `_limit`, `_curve`), and the same
  fields. `put_fares` takes them one by one, in 5 calls.
- Rule: one struct holds the fare inputs. Its setters check, store and say "changed"; it writes itself onto the graph. Each
  API keeps a thin wrapper that drops its own solved periods. Lives in `sim/src/demand/api/fares.rs`.
- Out ~120, in ~60. A new fare rule is then written once. Player notices: nothing.
- Breaks a naive merge: `DemandApi` also clears `same`, which `EverydayApi::sync_fare` reads to drop its periods, so clearing
  must stay with each API. `set_fare_weight` comes before `set_network`. Any world with both local and intercity trips.
- Held by: `api/tests.rs` `a_fare_multiplier_on_one_line_loses_its_riders_and_scales_its_fares`,
  `a_lines_own_base_multiplier_reaches_the_solve_and_the_fares`; `intercity/tests.rs` (`set_base_at`).
- Risk: low. Size: small to medium. The plain network inputs (upgrades, passages, gaps, islands) are doubled the same way,
  but are one-liners: leave them unless it comes free.

## 2. alight-shares: who gets off where, worked out in the sim and again in the app

- Fixes: T-6855.
- Now: `alight_shares` and `line_carry` in `sim/src/track/boarding.rs` are ported by hand as `alightShares`
  (`ui/inspector/TrainStops.tsx`) and `runCarry` (`game/lineRuns.ts`, used in 5 files). I read both: they agree today.
- Rule: the sim sends the shares and the carry-on flags with the boarding account.
- Out ~45, in ~20. Player notices: nothing today; the panel could no longer disagree with the trains.
- Breaks a naive merge: just after new figures arrive, the sim's account lags them, so a panel could mix two results. Odd
  lines: a way back with another number of stops, and a loop carrying riders past its end.
- Held by: no test compares the two. Add one on those lines first. Risk: low to medium. Size: small.

## 3. charge-region: the page works out where money was spent

- Fixes: T-4451 here. The same code was touched by T-531, T-2218, T-3378, T-3844, T-3907 and T-4284.
- Now: after a paid edit the page compares its map before and after (`chargeShares`, `game/regionMoney.ts`) and posts the
  split back to the worker (`heldCharges`). Early answers need `ChargeShareTracker` to keep the right pair of maps.
- Rule: the sim's charge says where each part was spent; the clock worker sorts those points by region. The worker can
  already place a point (`zonePlace.ts`).
- Out ~150-200 with tests, in ~60-80. Player notices: spending lands in the right region at once.
- Breaks a naive merge: a BRT route through several regions (lanes only in town, minus those another route has); an upgrade
  or building that lays no track; new trains, split by where the line runs; region outlines not loaded yet.
- Held by: `clockShares.test.ts` covers the tracker only. The split needs a test on a BRT route through two regions first.
- Risk: medium. Size: medium. Not proven: that the sim can list costs by place for every kind of edit. Check first. Goes
  with or after T-7236.

## 4. upgrade-rule: which station can take which upgrade, listed twice

- Fixes: T-5449.
- Now: `set_station_upgrade` (`sim/src/track/wasm/upgrades.rs`) refuses by one-track, port and BRT. `upgradeCellState`
  (`app/src/game/upgradeRules.ts`) lists the same cases. Passing tracks already ask the sim: no price means not possible.
- Rule: every upgrade answers as passing tracks do. Lives in `station_upgrade_cost`.
- Out ~35, in ~20. Player notices: nothing, or buttons a moment later while prices load.
- Breaks a naive merge: a BRT station in an old save with a park and ride, which can be removed but not bought. The waiting
  room inside a station building is the app's own rule and stays.
- Held by: `upgradeEligibility.test.ts` (app only). None compares app and sim. Risk: low. Size: small, and a small gain.

## 5. per-run-figures: a line's boardings stored two ways

- Fixes: T-6879 here, with follow-ups T-6956 and T-6957.
- Now: `boardings` adds both directions by stop, unless the way back has its own stops (`backCount`), when it lists one
  direction after the other. Some 30 places ask which (`figuresFit`, `atStop`, `lineBaseScale(..., separate)`).
- Rule: always one direction after the other, with both stop lists on the line. Lives in `workers/demandSums.ts`.
- Out ~60-100, in ~30-50. Player notices: nothing.
- Breaks a naive merge: a line with five stops out and four back; a loop whose two ends are one station; results cached in the
  old layout (the cache version must go up). Panels that add up both directions would need to do it themselves.
- Held by: `moneyRules.test.ts` (five out, four back), `lineRuns.test.ts`. Risk: medium. Size: medium to large, for a modest gain. Last of these.

## Belongs to an open task: bad-load (T-7173)

`workers/crowdRefusal.ts` (184 lines) and its callers explain and repair a load the sim refuses. T-7173 is open to find the
source. When it is found, most of this can go. It must stay until then: with two workers, the bad number may be the other's.

## Looked at, not families

- **Memory and failed loads** (T-7630, T-7599, T-6180, T-6511, T-7628): each record lasts a different time and answers a
  different fault. Merging deletes little.
- **Ferry search** (T-7622, T-7603): one search already; thin land and long distance are separate limits.
- **Deleting track with its stations** (T-6441): two shapes of the edit, but no merge I can show deletes code.
- **The even split between two workers** (T-7561): the page's copy is needed to count memory.
- **Checks for a stale game** (T-6963): about four, one line each.
