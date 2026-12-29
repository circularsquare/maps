# T-4020 — Check airport ground trips

## Simplest model and invariant

**Count each airport passenger’s ground leg once, at its terminal, including passengers from other zones.** Measure the distance to the other end of that same trip.

The game already calculates these trips. A one-off measurement of the shipped packs is sufficient. No new demand model, stored figures, rebuild or permanent check is needed.

The rebuild already covered London, Shanghai and Seoul, including the cross-zone draw and market files (`trainworld/notes/T-3501.md:6–12`).

## Measurements

Use the shipped real-network saves, on the worker’s own Vite, following `trainworld/notes/T-4244.md:6–15`.

| Airport | Save under `trainworld/data/packs/real/` | Measure |
|---|---|---|
| Heathrow | `lon.save` | Share of ground legs from 80–150 km |
| Pudong | `sha.save` | Same |
| Incheon | `seo.save` | Same |
| Hong Kong | `hon.save` | All passenger ground legs per weekday |

Run each save through `node trainworld/checks/play.mjs start <save> --port <port> --cores 3`, then `node trainworld/checks/play.mjs do --file <scratch>/air.js --timeout 170`, then `node trainworld/checks/play.mjs stop`. The scratch probe waits for `wait.final()` before reading the weekday result.

Command references are `trainworld/checks/play.mjs:5–19,44,52`. The previous airport probe was not retained (`trainworld/notes/T-4244.md:13`).

### Existing readers and owners

| Read | Existing owner |
|---|---|
| Terminal cells and all-mode airport totals | `trainworld/app/src/map/airportMarks.ts:82–100`, `cellModes("airport", zone, true)` |
| Cross-zone legs already included in that total | `trainworld/app/src/workers/demandQueries.ts:548–556,569–573`, `airportAcross` |
| Local far ends, all four modes, without a purpose-level cut | `trainworld/app/src/workers/demandSums.ts:266–272`, `mergeEveryday` |
| Visitor trips counted in the opposite orientation | `trainworld/sim/src/demand/everyday/selection.rs:138–145`, `selection_parts` |
| Cross-zone airport origins weighted by selected terminals | `trainworld/sim/src/demand/intercity/selection.rs:346–348,507–522`, `selection_all` |
| Cross-zone far-zone coordinates and daily legs by purpose | `trainworld/app/src/workers/demandSums.ts:148–169`, `selectionFlows` |
| Query entry points | `trainworld/app/src/game/demand.ts:752–759,774–780`, `cityCells`, `cellModes`, `flows`, `intercitySelection` |

Select terminal cells within 5 km of the OurAirports point, following T-4244. Sum their airport-purpose destination legs for the denominator and Hong Kong total. Exclude staff commutes.

For the three distance shares, read local airport flows at both ends to include visitors, and the airport purpose’s cross-zone destination selection once. Sum legs whose far-end coordinates are 80–150 km straight-line from the airport. Divide by the full terminal total. Never add cross-zone legs to that denominator again.

Reconcile the selected legs against the terminal total before accepting a share. Report any discrepancy. Cross-zone origins are located at 6 km zone centres, so flag a borderline result that depends on that resolution (`trainworld/app/src/game/demand.ts:630–655`).

## Published comparisons and done when

Set these comparisons before the first run, following `trainworld/docs/demand-rules.md:6–14`.

| Airport | Reference and source | Near |
|---|---|---|
| Heathrow | **Approximately 13%**. CAA Passenger Survey 2023, tables 4.1 and 5, allocated from counties and regions. `trainworld/notes/T-3502.md:30–55` | Within a factor of 1.5, approximately **8.7–19.5%** |
| Pudong | **Published share still to look up.** The 17% figure is a GHSL model prediction. `trainworld/notes/T-3502.md:62–69,89–91` | Same factor against a comparable published share |
| Incheon | **Published share still to look up.** The 7.6% figure is a GHSL model prediction. `trainworld/notes/T-3502.md:62–69,89–91` | Same factor against a comparable published share |
| Hong Kong | **Approximately 145,000 legs/day**, from HKIA’s 53.1 million passengers in 2024, assuming O&D share 1 and dividing by 366. `trainworld/notes/T-3485.md:29,34–35,108–110` | Within 15%, approximately **123,300–166,800/day**, following T-4244 |

The distance tolerance comes from `trainworld/notes/T-3502.md:55–60`. Use all terminating passengers as the published denominator, including those beyond 150 km.

**On the edge:** Hong Kong’s reference assumes every passenger makes a ground trip. The published passenger count is real, but the O&D assumption needs checking against published transfer figures. The later measurement already found **128,000/day**, about 12% below that reference (`trainworld/notes/T-4244.md:29,45–47`). I would use that note’s 15% precedent and record the assumption explicitly.

For Pudong and Incheon, seek airport ground-access or passenger-origin surveys. Nationality, rail share and passenger totals cannot establish the distance share. Keep the GHSL predictions as separate diagnostic comparisons.

## Outcomes

- **Near:** record the measured figure, source, denominator and ratio. Close that comparison.
- **Outside:** report a follow-up task naming the airport, measured discrepancy and whether the missing legs are local or cross-zone. Leave demand parameters unchanged.
- **No comparable publication:** record the measurement and unsuccessful source search. Leave a sourced-comparison task open. Do not declare the prediction validated.
- **Totals fail to reconcile:** stop that comparison and report the measurement discrepancy before drawing conclusions about demand.

## What the player will see

Nothing changes. This establishes whether the existing airport trips reach far enough and whether Hong Kong still loses passengers across the border.

## Deletes

Remove the disposable scratch probe after recording the method and results. No production system or save format is replaced.

## Production files

- `trainworld/notes/T-4020.md` — new measurement note only.

No production functions change. No readers move or acquire a second owner. Track-rule rows added **0**, removed **0**. No edit-time work, cache changes or derived state.

## Completion and budget

One worker, one notes landing. Estimate **45–75 minutes**, including source searches. Gemini Neon. Comparable investigation landings are `trainworld/notes/landings.jsonl:123,1430`. Those entries establish scope but do not record elapsed minutes, so the estimate is mine.

The four completed probes and recorded comparisons are the done check. No builds, Rust tests, benchmarks or new standing checks. Request the four measurement runs explicitly in the brief.

I reviewed master `5d98af4cf` read-only. I did not run the measurements or change files. Worker allowlist verification could not complete because Python found no writable temporary directory (`trainworld/tools/worker_allowlist.py:912–929`, `trainworld/tools/gemini_agent.py:136`).

VERDICT: simplest
