# T-8534 plan: nothing is charged or converted on a missing file

Written 2026-12-31 against master 4ee4ba6b1. Paths start at `trainworld/`. Marks: **[run]** seen in a game run today, else read in the code.

**This differs from the brief in one place.** The brief asks old saves to wait for their water before converting. The run shows water is only part of it, so I plan to take the ground out of the conversion instead: then there is nothing to wait for. The waiting version is under "Landing B" in case you prefer it.

**Split: two landings.** A is the money (app only), about 75 minutes. B is the conversion (one test removed in the track model), about 40. They share no file except `docs/track-and-service.md`, and either can go first. B needs its own task id.

## The run: what makes 536 of 464
The typical save (level 41) opened in the published 0.5.2.1, the rest served from disk (the wall also caught the between-cities file, which a conversion doesn't read). Script and logs: `artifacts/trainworld/scratch/t8534/`.

| Files refused | Old stations counted |
|---|---|
| none (trial A, twice) | 464 |
| water only (every city's mask, `world.water`) | 491 [run] |
| water and ground heights | 536 [run], as in trial A with no city data at all |

So the cause is right (the price test in `station_merge_within`), but water explains 27 stations and ground heights the other 45. Master doesn't wait for the ground under a save before converting: only blocks the camera had already fetched count (`openNetwork` runs `terrainForLoaded` after the load). So on a working connection too, the result can depend on which files landed first.

## The invariant
**A game never charges for, or converts, what it couldn't work out because a file is missing.**
- A: a city whose trip data failed to download costs nothing until figures that include it are shown.
- B: an old save converts from what is in the save alone. No download can change the result.

Track rule rows: 0 added, 0 removed. No goal gets less true; Saves 1 and Performance 2 and 3 are untouched.

## Landing A: money
**Pick: what runs or stands in the missing city isn't charged.** The clock keeps running.

| Way | Why or why not |
|---|---|
| **Free by place (picked)** | The ledger already splits every line's running cost and all upkeep by city, so the missing city's part is left out. The rest of the network goes on as normal, and a file broken for good locks nothing. |
| The clock waits | A file broken for good stops the whole game for good, or needs a new button to get out. During a game, one small city would stop every other. |
| Lines touching the city neither earn nor pay | A Tokyo main line with one stop in a missing suburb would stop earning: worse for the player than today. |
| Lines charged at most what they earn | A player could block one small city, give every line a stop there and run any number of trains at no loss, for more riders and points. |

- **A line through two cities, one missing**: it pays for the part of its route in the city that has data, and keeps the fares that could be worked out. Riders living in the missing city are absent (I didn't trace whether trips into it still count), so it can still lose a little on the paid part. It never does worse than today.
- **Upkeep** of track and stations in the missing city is left out the same way. Loans, purchases and construction are charged as always.
- **Blocking a city on purpose** saves at most that city's running costs and upkeep, and gives up the fares of everyone living there. Points don't gain: how far a line's fares cover its costs (`coverLine`) keeps using the full cost.
- **Only the city's own file counts.** When only its file of trips between cities is missing, trips inside it are still worked out, so it still pays.
- **Nothing is paid back**: nothing was charged. When the data arrives, charges start with the first result that includes the city.

### Changes
1. `missingCities`, a new signal beside `demandByDay` in `game/demand.ts`: the reached cities whose own file failed and that no result holds. `unreachable` adds a city (not its between-cities file). A city leaves when a final result includes it or no longer reaches it (`publish`), or when the retry finds nothing wants it (`again`). It must not leave when the download succeeds: figures come later.
2. `attachDemandFeed` sends the list with every feed, so costs and fares change in the same message. `takeFeed` stores it as `cs.missing`; `forgetWorked` clears it.
3. One new helper in `clockMoney.ts`, `charged(shares)`: the shares outside missing cities, brought back to a sum of 1, and how much of the whole they were. It returns its input when nothing is missing. Two callers: `regionLines` (each line's running cost; trains' upkeep follows it) and `settle` (the flat upkeep). A line wholly in missing cities costs 0.
4. `writeFinal` doesn't keep a result made while a reached city is missing, as it already skips a `holed` one. Else the next load would show it.
5. Leave the shared price functions alone (`lineRunFactorOf`, `upkeepFactorOver`, `edgeUpkeepHere`): the blueprint, inspectors and points must still show the full price.

First step for the builder: open the typical save with every city's file refused and check that the list holds every reached city when the clock starts. Trial A shows the clock does start; I didn't trace whether an empty result is published or `settleIdle` runs. Step 1 is written so that either works.

**The lie, while a city is missing**: "profit per day" figures (line panel, Money tab forecast) are at full price and look worse than what is charged. The ledger and the cash are right. Between the failure and the next result (seconds) costs stop slightly before that city's last fares do.

### Readers, from grep
Owner of the list: `missingCities`, written by `demandClientPacks.ts` and `demandClientPublish.ts`. Owner of the charge: `clockMoney.ts`.

    app/src/workers/demandClientPacks.ts:1045, 1253, 1352   unreachable( callers; 1308 its definition; 1380 again
    app/src/workers/demandClientPublish.ts:353              publish
    app/src/workers/demandClientCache.ts:267                writeFinal
    app/src/game/demandFeed.ts:86                           post({ kind: "demandFeed"
    app/src/workers/clockMoney.ts:129, 187, 302             regionLines: definition, unsettleAfter, settle
    app/src/workers/clockMoney.ts:229, 302                  upkeepPerHour: definition, settle
    app/src/workers/clockMoney.ts:303                       cs.upkeep, the only reader of the split
    app/src/workers/clockMoney.ts:51, 134, 141              cs.lineShares: purchases (unchanged), costs, fares (unchanged)

`unsettleAfter` runs while a save opens, when the list is empty, so it still works at the full rate; its result doesn't change.
### Tests and done
- `clockMoney.test.ts`: a line half in a missing city is charged half its running cost and trains' upkeep, and its fares stay; one wholly inside is charged nothing; the missing city's share of flat upkeep isn't charged and gets no ledger entry; with an empty list every figure equals today's.
- `demandKept.test.ts`: the list keeps a city after its download succeeds, and drops it at the final that includes it.
- One game run on the typical save, cap 3 cores. Refuse all city files: cash holds still over some game hours, apart from loans and anything outside every city. Then allow them: riders and charges both come back. In the same run, refuse one neighbour only (`fki`): other cities still earn and pay.
- Done command: `npm run check --prefix trainworld/app`, the two tests through `npm run test:ts --prefix trainworld/app <file>`, and that run.

## Landing B: conversion
**Pick: remove the price test from the old-station merge.** The test's aim was that a merge doesn't move the built value. The value moves anyway when the ground lands after the load: notes/T-3961.md accepts +1.07 M on New York's 767.8 B, "not cash". The merge's other tests (length, upkeep, platforms, lines) read only the save and stay.

- **What the player notices**: saves from level 47 or older ask to redraw more stations (I expect 536 on the typical save, today 464), the same for everyone. Built value may differ slightly from today's. No cash moves. A save already converted doesn't change. A normal load isn't slower.
- **The waiting version, if you prefer it**: the load would have to wait for both the water and the ground blocks under the save, with no time limit. That slows every old save's first opening. Until they land the map can be moved but the player's network isn't on it, and a file that never comes means the save can't open at all. It also needs new text. That is why I advise against it.
- **Check before landing**: the builder reports the built value and running lines of the typical save and of New York's old save, master against tree. A line that runs on master and not in the tree stops the landing. The size of the value change is the orchestrator's call.
- **Test** in `ground_tests.rs`: one old save with station nodes, loaded with water and rough ground under a joint and without: same anchors both times. It must fail on master. Then `agent_cargo.py test --full`, and `run.mjs` in the scratch folder on a build of the tree: the same count with and without the files (I expect 536).
- **Overlap**: `sim/src/track` is being changed in three trees. None has `legacy.rs` or `net/edit.rs` uncommitted now; check again at the start.

## Deletes
- A: nothing. No old path is replaced.
- B: `Unmerged::Price`, its test in `station_merge_within`, and `price_of_fit` (its only caller). `ground_along` stays for `derive.rs`.

## What the player will see
While a city's data can't load, its lines and track there cost nothing. The "{name} could not load" tag stays as it is, and the clock and the rest of the network go on. When the data arrives, riders, fares and costs return together. Old saves convert the same way on every connection.
**Strings**: none new, none changed. **Changelog**, one raw item with A: "fixed cities losing money while their data couldn't load".

## Not asked for
- Should a click on "Nagoya could not load" try again at once, as a click on "Terrain could not load" already does?
- Should that tag also show when the player is looking at another city? Today it shows only over the city that failed.

## Edit time and derived state
Nothing is added per edit or preview. Settling money looks up each line's few cities in a small set, and skips that when nothing is missing. Derived state: one list, kept as in step 1. Each feed replaces the clock worker's copy whole, and the save holds none of it.

Found on the way, not checked: a load whose street speeds fail times buses at top speed, and `buy_missing` runs in that load. Worth one look at whether a save can be charged for buses later because of it.
## After the check (this wins over the steps)
Landing A:
1. **A city is free only while no figures of it are being paid.** Figures can come from the saved results as well as from a solve, and `settleIdle` leaves `demandByDay` as it is. So `missingCities` is worked out from two things, the cities whose own file failed and the cities `demandByDay` holds, never only from the failure. A city with old figures still pays and earns as usual. Test it: saved figures, then every file refused.
2. **The list empties when another game is opened**, on the page as well as in the clock worker.
3. **A failure alone sends a feed**: `demandFeed.ts` reads the signal in its effect, so the charge stops without waiting for a new result.
4. Tests by their path from `app/`: `npm run test:ts --prefix trainworld/app src/workers/clockMoney.test.ts`, and `src/workers/demandKept.test.ts`.
5. **Settled 02:35, after the game run** (cash rose $237M a day on fares for trips between cities): what runs or stands in a missing city neither pays nor earns. A line's fares go through the same share as its costs, so blocking a file gains nothing. A city whose kept figures are shown pays and earns as usual.

Landing B is T-8536. Its test goes into an existing one in `ground_tests.rs` (a new track test needs a rule row). Its conversion run uses the tree's own WASM and a copy of `run.mjs` in the tree's scratch folder.

## Production files
- `trainworld/app/src/game/demand.ts#missingCities` (new)
- `trainworld/app/src/workers/demandClientPacks.ts#unreachable#again`
- `trainworld/app/src/workers/demandClientPublish.ts#publish`
- `trainworld/app/src/workers/demandClientCache.ts#writeFinal`
- `trainworld/app/src/game/demandFeed.ts#attachDemandFeed`
- `trainworld/app/src/workers/protocolWorked.ts#DemandFeed`
- `trainworld/app/src/workers/clockState.ts#cs`
- `trainworld/app/src/workers/clockWorked.ts#takeFeed#forgetWorked`
- `trainworld/app/src/workers/clockMoney.ts#charged#regionLines#settle`
- `trainworld/app/src/workers/clockMoney.test.ts`
- `trainworld/app/src/workers/demandKept.test.ts`
- `trainworld/docs/track-and-service.md` (Fares and the ledgers), `trainworld/docs/architecture.md` (the paragraph on a zone left out)

## Landing B (T-8536) touches
- `trainworld/sim/src/track/legacy.rs#Unmerged#station_merge_within`
- `trainworld/sim/src/track/net/edit.rs#price_of_fit` (deleted)
- `trainworld/sim/src/track/wasm/tests/ground_tests.rs`
- `trainworld/docs/track-and-service.md` (the paragraph on an old save's station nodes)

Builder: Sonnet or Neon for A, Neon for B. Minutes are my guess from the size of the change, not from timed tasks.

VERDICT: simplest
