# T-7651 plan: an edit is calculated once

Cause and counts: notes/T-7651.md. The first plan (weigh the long trips too when choosing) failed its check because this one is simpler: notes/T-7651-check.md. It passed its second check with fixes (notes/T-7651-check2.md), which are written in below. T-7621 is on master (46019ecac). Nothing was built for this plan. The lost early figures wait for Anita's answer.

## Rule

**An edit that needs only the cities it touches calculates those. An edit that needs everything calculates everything, once.**

Which edits need everything doesn't change (T-2188): new fares, a line that starts or stops running, a stop added or removed on a segment of 20 minutes or more, a run time moved by 3 minutes or more, a city reached for the first time.

Exceptions: none. Today the second kind first calculates the touched cities, plus the long trips near the edit (the market window, T-1735), waits 8 seconds, and then calculates everything including those again. It skips that first part only when the touched cities are 35% or more of the work (T-3512). All of that goes: the first part, the window, the 8 seconds and the 35%.

## Why this is the simplest

The fault was a share that left out the window. Without a first part there is no share to get wrong, no window to keep in step with the held figures, and no second copy of a city's old market. The first plan added a Rust export and a record to keep all three.

## What a player loses, and gets

Only edits that need everything, and only where the touched cities are a small part of the network. "Final" is when "calculating..." goes away.

| network | edits it changes | first figures, today -> new | final figures, today -> new |
|---|---|---|---|
| Typical, 50 lines | 0 of 100 | the same | the same |
| New York, 89 lines | 0 of 80 | the same | the same |
| Asia, 275 lines, 263 cities | 16 of 56: long lines added or deleted | edited line: ~5 s -> ~45 s. All cities: 30-75 s -> 215-245 s | 325-370 s -> ~290 s (11-22% sooner) |
| Arab Homeland, 331 lines | 20 of 47 | edited line: not known -> 140-170 s. All cities: 4-12 min -> 12-14 min | 12 edits: 19-27% sooner. 8 edits: ~28 -> ~16 min (about 40%) |

For Anita, in one sentence: *on a network of about 260 cities or more, after adding or deleting a long line, the first new numbers come after about 45 seconds instead of 5, and the final ones about 11 to 22% sooner (40% on the very biggest).*

How sure:
- Which edits change is counted (`switch.mjs`, lines picked evenly through each save). The checker's table gives the same counts and the same 11-22%.
- The seconds are worked out from each save's own pass times on one worker (two on Arab Homeland), not timed.
- **The checker's "no early figures" is wrong.** Calculating everything shows its own: the edited line's riders once its first period has 3 of 4 passes, the cities once every period has.

### A city reached for the first time (T-4614, T-4640)

The sampled edits all stay between cities already reached, so the table leaves this out. A newly reached city has no pass times, so the share is unknown and today such an edit **always** has a first part, on small networks too.

| network | new city's first rail trips, today | new, nothing done | new, with change 4 | final |
|---|---|---|---|---|
| Asia (day 568) | **56 s** (measured for T-4640, busy machine) | 215-250 s | 45-50 s | ~379 -> ~315 s |
| New York, 89 lines | ~75-82 s | ~92-104 s | ~20-30 s | over 205 -> ~122 s |
| Typical, 50 lines | ~24-29 s | ~29-33 s | ~6-7 s | ~75 -> ~39 s |

Only the 56 s and Asia's 379 s come from a run (439.8 s on the clock, sent at 60.4). The rest is worked out from pass times. So **without change 4 this would undo T-4640 on a big network**, about four times slower.

T-4614's own way (showing the estimate without crowding, 78 s) no longer runs for ordinary players: that estimate is skipped when the workers share the periods, which is everyone except phones with one worker.

## Changes

1. **The plan** (demandWorkerPlan.ts, demandWorkerNet.ts). An edit is either a city edit with its touched cities, or everything. The share, `LOCAL_SHARE_MAX`, `shareMax`, `freshShare`, the `window`, `whole` and `prev` fields and `prevOf` go. `editedStations` keeps `switched`, `stopMinutes` and `shift`, which decide the kind of edit. `WINDOW_EDIT_MIN` (20 minutes) stays under a name that says what it is.
2. **The window** goes, in Rust and TypeScript (list below).
3. **The 8 seconds** (`EDIT_SETTLE_MS`) go: nothing waits between two parts any more. The holding for a run of quick edits (`LOCAL_CHAIN_MS`, `HOLD_QUIET_MS`) stays for city edits.
4. **A new city's first rail trips, period by period** (demandClientPublish.ts, about 15 lines). `publishStep` fills a new city only when it has a figure for every period, taking missing ones from the estimate that no longer exists. Instead the missing periods come from the figures the city opened with, which `bareView` already reads one period at a time. The city's rail trips then appear with the first period and grow. Never final, as now. This replaces the old source; it doesn't sit beside it. A new city can lack opening figures: the quick solve of the city in view (`roughSoon`) can be what first showed it, so `bareOpen` and `bareKept` both miss it. Leave such a city out of the step (no `!`); it gets its figures when all its periods are in. demandKept.test.ts mocks `bareOpen` as a `Set`: make it a `Map`.
5. **Docs**: see Production files. DECISIONS.md: one line that T-1735, T-3512 and T-4640's first part are gone, and why.

## Deleted, file by file

About 1,250 lines, 330 of them tests. Counted from line ranges in the tree, so to within a tenth or so.

| file | what | lines |
|---|---|---|
| marketWindow.ts, marketWindow.test.ts | whole files | 51 + 119 |
| demandWorkerNet.ts | window limits, the changed-station masks of `editedStations` | 45 |
| demandWorkerPlan.ts | share, `freshShare`, window, old market (`prevOf`, masks) | 95 |
| demandWorkerTools.ts | `localSolve`'s window and its exchange, `delta` in `figures` | 110 |
| demandWorkerSolve.ts | `marketBlocks`, `localStationMask`, the window in `runEditLocal`, the wait for `whole` after a city part that everything else followed | 110 |
| demandWorkerState.ts | `LOCAL_SHARE_MAX`, `marketSt`, `spareParts`, `windowShown` | 25 |
| demandWorkerMarket.ts, demandWorkerPacks.ts | old markets kept past a new city (T-4640) | 47 + 14 |
| demandShown.ts, demandWorkerAside.ts | the window carried with a shown result | 12 + 30 |
| crowdRefusal.ts, crowdRefusal.test.ts | `solveCrowdedOr` and its cases | 30 + 40 |
| demandProtocol.ts, demandClientCores.ts, demandClientPublish.ts, demandClientSolve.ts | `localShare`, window facts, the 8 s, step 1 of 2 | 40 |
| game/editLeft.ts | the gap between two parts | 12 |
| sim: exports.rs, api.rs, mem.rs | `set_window`, `window_zones`, `zones_at`, `window_loads`, `set_network_ll_beside`, `solve_crowded` | 105 |
| sim: setup.rs | `refresh_window`, `same_pairs_as`, `set_served_from` | 145 |
| sim: pass.rs, logsum.rs | every "in the window" branch, `mirror_into` | 85 + 38 |
| sim: intercity/tests.rs | the 2 window tests | 165 |

Searched for readers of each: `checks/t3303-local-fares.mjs`, `checks/t3925-restart-solve.mjs` (passes `localShare: [2]`) and `checks/t2793-figure-dips.mjs` name them and change with it. `tools/diag_report.mjs` and demandTrace.ts read stages by number and work with one.

## What stays

- **T-1545's market pass that fits in memory** (`pass_window`: a block of destinations at a time). The name is alike, the thing isn't: it is how every market is calculated.
- **City edits**, whole: `runEditLocal`, `localSolve`, `endLocal`, the quiet recalculation two minutes later, T-7561's sharing out of the cities' periods.
- **After a city changes detail level** (T-1609): the city alone is calculated against the rest as held. It is a city edit in kind, opens no window, and nothing follows it. The first edit that needs everything after such a change has no pass times, so today it gets a first part; it no longer does.
- A new edit while everything is being calculated: starts over if under 40% is done, waits otherwise (T-3925).
- **A city edit's end**: its workers still wait for the page's word that every one of them is done (`endLocalGo`), or, with `?split=0`, for `whole` when they disagree. Only the wait before a second part goes. `demandStep = 1 of 2` goes, but the line beside it stays for city edits: `demandScope.value = 0` keeps "Trips in N cities being recomputed..." off the tag (StatusTag.tsx, `wholeSolveUnseen`).
- `?split=0` (developers) keeps the `whole` message. A phone with one worker has the same rule as everyone.

## Time left and the status text

No new or changed strings. What shows when changes, for these edits only:
- The tag says "Trips in N cities being recomputed..." from the start. Today it says so after the first part. "Calculating trips after your change..." shows once the city in view has its final figures and others don't.
- The time left counts one part. The 8 s gap and the first part's too-low expectation (44 and 121 s for what took 703 s) go. It should start closer to right.
- The step count "1/2" goes.

## What gets worse

- The table above: later first figures on very big networks.
- Two edits in a row that both need everything (a line, then its trains) are today calculated on top of each other in the first part's 8 seconds. Now the second restarts the calculation, as on New York today.

## Edit time

Less work on every edit it touches, none added. Nothing runs per line or per preview.

## Derived state

None added. Four things kept in step today go: `windowShown`, `marketSt`, `spareParts`, `prevOf`.

## Goals

Performance 2 (calculating trips within 20% of 0.4.7): nearer on big networks, unchanged on others. None further away: Performance 3 is about loading a game.

## Production files

- trainworld/app/src/workers/marketWindow.ts
- trainworld/app/src/workers/marketWindow.test.ts
- trainworld/app/src/workers/demandWorkerNet.ts
- trainworld/app/src/workers/demandWorkerPlan.ts
- trainworld/app/src/workers/demandWorkerTools.ts
- trainworld/app/src/workers/demandWorkerSolve.ts
- trainworld/app/src/workers/demandWorkerState.ts
- trainworld/app/src/workers/demandWorkerMarket.ts
- trainworld/app/src/workers/demandWorkerPacks.ts
- trainworld/app/src/workers/demandWorkerAside.ts
- trainworld/app/src/workers/demandShown.ts
- trainworld/app/src/workers/crowdRefusal.ts
- trainworld/app/src/workers/crowdRefusal.test.ts
- trainworld/app/src/workers/demandProtocol.ts
- trainworld/app/src/workers/demandClientCores.ts
- trainworld/app/src/workers/demandClientPublish.ts
- trainworld/app/src/workers/demandClientSolve.ts
- trainworld/app/src/workers/demandKept.test.ts
- trainworld/app/src/game/editLeft.ts
- trainworld/sim/src/demand/intercity/exports.rs
- trainworld/sim/src/demand/intercity/api.rs
- trainworld/sim/src/demand/intercity/setup.rs
- trainworld/sim/src/demand/intercity/pass.rs
- trainworld/sim/src/demand/intercity/logsum.rs
- trainworld/sim/src/demand/intercity/mem.rs
- trainworld/sim/src/demand/intercity/tests.rs
- trainworld/checks/t3303-local-fares.mjs
- trainworld/checks/t3925-restart-solve.mjs
- trainworld/checks/t2793-figure-dips.mjs
- trainworld/docs/demand-runtime.md
- trainworld/docs/code-map.md
- trainworld/docs/ui-inspectors.md
- trainworld/docs/ui-panels.md
- trainworld/DECISIONS.md

## Budget and proof

Rows: **App logic** and **Trip figures, sim**. Two landings: TypeScript first (nothing calls the window any more), then the Rust it leaves unused. Between them no old path runs.

1. Typecheck and Node tests. demandKept.test.ts gains: an edit that needs everything has no touched-cities part, whatever the pass times say, also for a city never calculated; a city edit still has one.
2. A test of change 4: with one of five periods in, a new city takes that period from the calculation and four from its opening figures, and isn't final.
3. Rust: `agent_cargo.py test --demand` passes with only the 2 window tests gone. A market pass without a window gives the same bits as before; the worker writes the hash of one market period's loads on `boblovespi-nyc-day489.save`, tree against master, in a script of its own in its scratch folder. `artifacts/trainworld/scratch/t7651/market.mjs` can't be run as it is: it picks a station of Arab Homeland, names the main checkout's WASM and calls the exports this plan deletes. Take only its market setup and solve (lines 31-34) and the helpers it imports from `count.mjs`, and pass the WASM's path in. A Gemini or Claude worker can run such a script by its full path; check a Codex one with `worker_allowlist.py` first.
4. One game run on `player-typical.save`: delete a line that runs between cities. The solve reports no local part and its final figures equal master's. In the same run a train added to a city line still ends with its touched cities.

Stop and report if proof 3's hash differs, or if the final figures in 4 differ by more than master differs from itself.

At landing, for the orchestrator: one new city on `asianita-day568.save`, the time to its first rail trips. Not later than master's in the same run.

## Changelog

One item, performance: "After big changes on very large networks, trips finish calculating sooner."
