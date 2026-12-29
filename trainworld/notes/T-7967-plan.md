# T-7967 — Panels show the average day riders really make

**Yes.** The sim already has the number needed for each zone pair, the two ends’ touristiness added together. Send its weighted sums with the figures the panels already read. Delete the app’s flat `longerScale` rule. One multiplier per *place* pair would be insufficient because its rail riders can come from different zones than its other travelers.

## Simplest model and invariant

Every displayed longer-trip count is the sum of the same zone pairs, weighted for the same day, as the riders it describes. Rail share divides the weighted rail count by the weighted total.

Rust owns touristiness (`trainworld/sim/src/demand/intercity/market.rs:159-184`). The existing day table owns the day’s tilt (`trainworld/app/src/workers/demandSums.ts:511-521`). Carry weekday trips and the sum of weekday trips times touristiness, separately for all travelers and rail riders. One shared application of the existing day weights serves every reader. No new fitted factor, day solve or saved input.

Track rules added 0, removed 0. Demand rule M51 already says this (`trainworld/docs/demand-rules.md:98`).

## What the player will see

The city inspector’s trips within the city and to other places, its biggest destinations, the city map’s totals and selected pairs, the distance graph, the trip explorer’s corridor-based answers and the market and network totals will count the extra weekend travelers. Train, plane, car and no-route figures follow the corrected counts. Existing line loads and calculated selections stay as they are.

Average-day longer trips, thousands both ways, with both cities open, from `trainworld/notes/T-7600-pairs.md:7-18,36-43`:

| Pair | Panel today | Corrected | Increase |
|---|---:|---:|---:|
| Beijing–Shanghai | 19.6 | 22.1 | 12.8% |
| Shanghai–Guangzhou | 15.9 | 17.7 | 11.3% |
| Shanghai–Wuhan | 13.5 | 14.8 | 9.6% |
| Hanoi–Ho Chi Minh City | 14.5 | 15.6 | 7.6% |
| Madrid–Barcelona | 21.4 | 23.7 | 10.7% |
| Tokyo–Osaka | 102.7 | 112.4 | 9.4% |
| New York–Chicago | 23.2 | 25.2 | 8.6% |
| New York–Los Angeles | 12.8 | 13.9 | 8.6% |
| San Francisco–Los Angeles | 40.9 | 44.4 | 8.6% |
| Moscow–St Petersburg | 46.7 | 50.8 | 8.8% |

These are the recorded final-row comparisons, not a fresh master measurement. One closed city reduced the corrected counts by 2–6% in that study. Weekdays, rush days, commutes and everyday trips change by zero. Weekend and away-day longer trips gain up to 50% per fully touristy end. Citywide totals and rail-share changes depend on the mix. I found no measured big-save figures for those.

## Changes

- Extend the composition’s corridor book with the weighted longer-trip sums for each place’s outside trips, flying trips and own row. Include them in the book key. Keep the existing corridor file’s weekday figures independent of open packs.
- For far pairs, sum the open zones’ departure and attraction rates weighted by touristiness once per place. Use the existing directed calculation with each weighted end in turn. For nearby open pairs and own rows use the actual zone pairs and existing cutoff. For closed partners use the existing zone-to-place rule. See `trainworld/sim/src/demand/intercity/market.rs:371-411,481-504,704-724`.
- Use that same calculation for requested place rows. Keep `rows_at`’s six fields unchanged since its reader only needs the endpoints and flying share.
- Accumulate weighted rail alongside `cor` in the existing pass, including when the optional station loading columns are disabled. Average and cap it with rail. Export it with the sparse rail rows. Sum every network part’s rail and take all-mode figures once from the newest composition.
- Carry the two market-wide weighted sums into the period result too. Apply the existing tilt before summing purposes, periods, mode splits and fare sensitivity. Keep the weekday route choices. Use one shared longer-trip calculation for rows, own figures and book totals.
- Raise the demand cache format. Copy, transfer and pad the extended arrays with their book. Old cached results expire. Saves contain inputs only (`trainworld/SPEC.md:401-404`).

## Memory and edit time

Master has 11,723 places (`trainworld/app/src/game/registry.json:21`, counted from Git). The big save has 103 open cities (`trainworld/checks/player-saves.json:8-12`).

Three extra f64 sums per place cost **281,352 bytes per book**. One extra f32 per requested row costs at most **2.15 MiB** across 48 full place requests (`trainworld/app/src/game/demand.ts:237-240`). At 103 open places, 5,356 possible open corridors cost 42,848 temporary bytes per pass and at most 321,360 bytes of additional sparse rail payload over five periods per full market part (`trainworld/sim/src/demand/intercity/logsum.rs:376-388`, `trainworld/app/src/game/periods.ts:19-25`).

Those are layout estimates. Actual resident memory, worker copies, open market-place count and sparse occupancy are unmeasured. No extra field per solved zone pair or dense worldwide pair table.

**On the edge** for composition time. The current book can come straight from a file and opening a composition avoids visiting zone pairs (`trainworld/docs/demand-market.md:123-127`). Compute only contributions touching touristy open zones, reuse place-rate sums and cache with the composition. No whole-world scan per stop, network edit or preview. Count the additional composition work before accepting this approach.

## Readers and owners

- Rust book and rows → `trainworld/app/src/workers/demandWorkerMarket.ts:42,62,84,92`. Rust checks → `trainworld/sim/src/demand/intercity/tests.rs:173-194,229-237`, `trainworld/sim/src/demand/intercity/t4199.rs:44-49`.
- Worker result → `trainworld/app/src/workers/demandProtocol.ts:519-525`, `trainworld/app/src/workers/demandWorkerTools.ts:269-271`, `trainworld/app/src/workers/demand.worker.ts:135-138`, `trainworld/app/src/workers/demandSums.ts:283,391-394,429-431,664-707,806-826`.
- Book publication and cache → `trainworld/app/src/workers/demandClientSolve.ts:558-570`, `trainworld/app/src/workers/demandClientPublish.ts:293-299`, `trainworld/app/src/workers/demandClientCache.ts:385-387`, `trainworld/app/src/workers/demandCache.ts:37,274-297`.
- Day figures → `trainworld/app/src/game/demand.ts:169-187,211-215,330-356`, `trainworld/app/src/game/corridorFigures.ts:41-60,94-98,124-140`, `trainworld/app/src/game/achievements.ts:395-406,602-605`.
- Panel readers → `trainworld/app/src/ui/inspector/CityInspector.tsx:65-77`, `trainworld/app/src/ui/inspector/TripGraph.tsx:160-168`, `trainworld/app/src/game/zoneLengths.ts:60-65`, `trainworld/app/src/map/intercityView.ts:371,640`, `trainworld/app/src/map/tripView.ts:252,521`.
- Worker checks → `trainworld/checks/t149-worker-check.mjs:65-67`, `trainworld/checks/t301-worker-check.mjs:52-53`, `trainworld/checks/t409-worker-check.mjs:86-90`.

## Deletes

Remove `longerScale` from the day result, empty result, cache copy and every multiplication by it. Remove the plain-rate exception in `trainworld/docs/demand-runtime.md:124`. Supersede the T-5958 exception at `trainworld/DECISIONS.md:314`. No compatibility branch. The survey script belongs to T-7968.

## Not asked for

Should the intercity achievement and city stars use the corrected average-day shares too? They read these figures today. Settle this before landing, since retaining their old arithmetic would preserve a second rule.

## Production files

- trainworld/sim/src/demand/intercity.rs#Market#PairRates
- trainworld/sim/src/demand/intercity/build.rs#build_for
- trainworld/sim/src/demand/intercity/market.rs#tour_rates#corridor_tour (new helpers)
- trainworld/sim/src/demand/intercity/costs.rs#Pass
- trainworld/sim/src/demand/intercity/pass.rs#pass_window
- trainworld/sim/src/demand/intercity/logsum.rs#Period
- trainworld/sim/src/demand/intercity/exports.rs#solve_at#crowd_with_external#cap_with_external#table_summary#place_rows#corridor_rail#corridor_shares
- trainworld/sim/src/demand/intercity/mem.rs#mem_into
- trainworld/sim/src/demand/intercity/tests.rs#place_rows_are_the_table_rows_of_a_place#summary_is_the_table#corridor_parts_rebuild_the_summary#weekends_lean_towards_touristy_zones
- trainworld/app/src/workers/demandWorkerMarket.ts#corridorBook#rowsFor#marketCorridors#marketFigures
- trainworld/app/src/workers/demandWorkerTools.ts#figures
- trainworld/app/src/workers/demand.worker.ts#onmessage
- trainworld/app/src/workers/demandProtocol.ts#FromDemand
- trainworld/app/src/workers/demandSums.ts#DayResult#dayResult#dayCorridors#summaryOnDay
- trainworld/app/src/game/demand.ts#CorridorBook#CorridorRows#Corridors#NO_CORRIDORS#NO_ROWS#corridorAt#withinOf#longerOnDay (new helper)
- trainworld/app/src/game/corridorFigures.ts#marketPairs
- trainworld/app/src/game/achievements.ts#corridorSums
- trainworld/app/src/workers/demandClientCache.ts#writeStored
- trainworld/app/src/workers/demandCache.ts#CACHE_FORMAT#fromStored
- trainworld/app/src/workers/purposeRows.test.ts#*
- trainworld/checks/t149-worker-check.mjs
- trainworld/checks/t409-worker-check.mjs
- trainworld/docs/demand-runtime.md
- trainworld/docs/demand-market.md
- trainworld/DECISIONS.md

## Done, budget and estimate

Extend the touristy-zone fixture at `trainworld/sim/src/demand/intercity/tests.rs:503-559` and the period fixture at `trainworld/app/src/workers/purposeRows.test.ts:1-33`. Prove unequal rail and all-mode weights, own/near/far/closed rows, file parity, split parts, capacity, unchanged weekday and the five-weekdays-plus-weekend average against direct sums. Cite `trainworld/docs/demand-market.md:88-121`.

Run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `npm --prefix trainworld/app run check` and `npm run test:ts --prefix trainworld/app src/workers/purposeRows.test.ts`. Landing owns the figure diff and standing checks. Stop on a new failure or changed weekday solve. No tests run in this review. Allowlist verification failed because the read-only environment has no usable temporary directory.

**Estimate 85–90 minutes, one Gemini Neon worker**, using T-5958’s 58 minutes as the closest comparison (`trainworld/notes/launches.jsonl:637`, `trainworld/notes/landings.jsonl:444`). If composition work proves too large, separate the Rust book and rail exports from the app landing, with the flat rule deleted in the latter.

VERDICT: simplest
