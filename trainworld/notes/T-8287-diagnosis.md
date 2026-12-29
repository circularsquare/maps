## T-8287 — measure again before choosing a fix

**Simplest model first.** Keep one removal planner and one route calculation for both the warning and the real edit. Do work proportional to the pieces removed and the lines affected. Never wait for passenger trips to finish before showing the map.
The code already has much of this model. I found no evidence that another stored relationship or repair pass is needed. Reusing a dry run across confirmation is **on the edge** because the world can change while the question is open.

All paths below are relative to `trainworld/`.

## What was measured

`TASKS.md:96-99`, `ARCHIVE.md:295`, `notes/T-7184-diagnosis.md:1-21`. December 19, `asianita-day568.save`, 242 lines, 7,884 pieces, three cores on a loaded machine.

| Pieces / km | Warning | Apply | Edit to state | State to map | Total |
|---|---:|---:|---:|---:|---:|
| 1 / 180 | 30 ms | 10 ms + 100 ms patch | 900 ms | ~400 ms | 1.4 s |
| 1 / 120 | 40 ms | unknown | unknown | unknown | 1.1 s |
| 80 / 902 | 600 ms | 240 ms | 4.2 s | <1.7 s | ~6 s |
| 80 / 485 | 360 ms | 500 ms | 1.75 s | <600 ms | 2.9 s |
| 80 / 854 | 320 ms | 220 ms | 2.35 s | <1.6 s | 4.2 s |
| 68 / 761 | 400 ms | 210 ms | 1.27 s | <1.2 s | 2.7 s |

Apply is inside edit-to-state. The warning precedes confirmation. Map times are polling bounds. Sending the edit took under 10 ms where measured.
The 144 s trip recalculation left the map responsive. One unexplained 11.5 s delay preceded confirmation. Neither establishes the reported hang.

## Delete path and growing work

1. `app/src/main.ts:1003`, `app/src/map/toolDelete.ts:231-276,416-458` — Delete key or `deleteClick`. Resolve pieces, parts, spans and length.
2. `app/src/game/blueprintPick.ts:584-643` — `removePicked`, `pickStations`, `removePieces`. Collect stations and sum distinct pieces. `app/src/workers/clockQueries.ts:112-118` asks separately for gone and partial stations.
3. `app/src/game/remove.ts:80-127,154-164`, `app/src/workers/clockQueries.ts:105-109` — `lineEffects` requests the warning and decodes affected lines.
4. `sim/src/track/wasm/links.rs:695-740,770-844,969-978,1062-1214` — `pick_removal_report` or `removal_report`. Choose targets, inspect stations, scan bus and ferry stops, collect and group impacts.
5. `sim/src/track/wasm/edits.rs:1475-1493` — `dry` saves broken-line flags, tries the edit and rolls it back. The warning measured the combined work above, without separate timings.
6. `app/src/game/blueprintPick.ts:152,630-643`, `app/src/workers/clockClient.ts:1604` — `leaveAtConfirm` hides the selection immediately, sends the edit and restores it on refusal.
7. `app/src/workers/clock.worker.ts:679-775`, `app/src/workers/clockEdits.ts:234-251,285-290,318-323` — `handleEdit` and `applyInner` dispatch `delete_parts`, `delete_pick` or individual-track removal.
8. `sim/src/track/wasm/links.rs:95-118,661-692,1019-1052,1295-1490,1595-1694` — plan cuts, sketch splits, unlink, narrow tracks, remove nodes, check turnbacks and possibly retry. Repeated list searches can grow quadratically.
9. `sim/src/track/wasm/crossovers.rs:365-383`, `sim/src/track/wasm/edits.rs:165-184` — `run_and_clean` tries crossover cleanup. `run_answered` handles owed work, local commit or whole commit.
10. `sim/src/track/world/reroute.rs:170-298,441-481`, `sim/src/track/world/impact.rs:327,496,597` — derive topology, find affected lines, search replacement routes, clear missing paths, compare impacts. Both warning and real edit pay route work.
11. `sim/src/track/world/history.rs:457,719-781,1571-1751` — dry application, recorded inverse, service changes and timing. The old combined warning and apply took under 1.1 s. No individual loop was measured as dominant.
12. `app/src/workers/clockPatch.ts:20-33,52-74`, `app/src/workers/clockPatchLines.ts:35-92` — `mapPatch` reads changed paths and records, sometimes settles services first. Above 2,000 records or on a miss the page waits for state.
13. `app/src/workers/clock.worker.ts:789-878`, `app/src/workers/clockClient.ts:1387-1406` — send and take the patch, answer eligible clicks early, schedule remaining work.
14. `app/src/workers/clockFollowUp.ts:101-164`, `app/src/workers/clockDemand.ts:140,201` — `followSteps` settles services, weekends, departures and timings, then boarding work. Passenger calculation can continue separately.
15. `app/src/workers/clockMain.ts:494-555,641-783,991-1085` — `buildState` and `stateSteps` read rows, rail geometry, train samples, costs and phases. Yielding adds elapsed time between pieces.
16. `app/src/map/network.ts:190-246`, `app/src/map/networkLines.ts:741-816,988-1079,1100-1226` — count changes, build edges, stations, line strokes, samples, speeds, buildings and marks. Reuse unchanged records where possible.
17. `app/src/workers/clockPost.ts:227-258,466-507` — `netForPost` and `postState` compare, pack and transfer buffers, rows and money.
18. `app/src/workers/clockClient.ts:995-1082`, `app/src/main.ts:452-460`, `app/src/map/renderer.ts:727-783` — apply state, run development checks, replace the click world, update guards, marks, GPU strokes and simplified geometry. Page long tasks measured 100–300 ms.

## What changed since December 19

`notes/T-7184-diagnosis.md:23-44` measured buffers at 700–1,500 ms, including `ribbonSlots` at 360–1,080 ms. Its suggested saving was only 15–25%.
**That drawing code has gone.** Stored line places shipped December 23 and the old drawing was removed December 28 (`ARCHIVE.md:820,142`). Changed lines retain existing places (`ARCHIVE.md:833`).
T-7190 fixed stale broken paths (`ARCHIVE.md:1305`). T-7237, T-7316, T-7313, T-7462 and T-7483 narrowed train work, snapshots, weekend settling and timing keys (`ARCHIVE.md:1068,1012,905,914,899`).
The old timings cannot identify today's largest cost. Even the old ribbon saving would leave most of the six seconds.

## Measurement required

Repeat the December probe on current master with the same save, piece IDs and ordered selections. Record several warm runs with trips settled and calculating, both published settings and development checks.
Timestamp confirmation, worker receipt, apply, patch, applied answer, full state receipt, `setNetwork` and first painted frame. Capture `settleWall`, `patchSettle`, `s*`, `gapRows`, `gapNet`, `n.*`, `w.*`, `buffers`, `post`, patch misses, frame gaps and long tasks. Separate waiting from computation.
`checks/edit-work.mjs:1-17,289-354` counts WASM instructions and copied bytes. `checks/lib/edit-steps.mjs:115-165,287,330` currently trials one freshly laid edge, including undo and redo. It does not measure the expensive browser drawing.
Add a fixed real 80-piece picked chain and a busy single piece to `runCity`, counting station queries, warning, apply with normal state reads, undo and redo separately. Compare master and tree with `node trainworld/checks/edit-work.mjs <tree> --saves typical,big`.
The standard big save is a different 336-line network (`checks/player-saves.json:8-12`). Retain the original Asia reproduction separately.
Require identical warnings, removed stations and parts, surviving and broken routes, timetables, eventual trips, and undo/redo results. Existing tests include `sim/src/track/world/impact_tests.rs:374-415` and `sim/src/track/wasm/pick_removal_tests.rs:8-75,109-147`.
The main risks are measuring an early answer as completion, mistaking scheduling gaps for CPU work, and changing route or history semantics. The reported hang still needs the player's save or diagnostics (`notes/T-7184-diagnosis.md:38-42`).

## Production files

None justified yet. Estimated production change is zero lines pending measurement. The benchmark extension belongs in `trainworld/checks/lib/edit-steps.mjs`.

**VERDICT: MEASURE FIRST — the largest measured cost was removed. A current long-delete trace is required before choosing or sizing a production fix.**
