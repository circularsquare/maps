**Short answer:** yes on both counts, in specific places. The main design holds: the page changes the game only by sending edit ops, the clock worker owns the track model, and in the Rust crate demand reads track but track never reads demand outside tests. The failures are below. This was a read-only review: no files edited, nothing run.

## 1. Encapsulation failures

- **`sim/src/track/wasm/` is where the rules live, so it is no adapter.** `wasm/crossovers.rs` holds the turnback planner as `TrackApi` methods (`run_line_turnbacks_core` at line 1919, `plan_crossover_ex` at 778, the offer code at 2618-2836). Core tests (`net/cycle_tests.rs`, `overtake/tests.rs`, `timing/tests.rs`, `save/tests.rs`) have to build a `TrackApi` to test model rules. The rule a player meets is split between `net/`, `world/` and `wasm/` with no line between them.
- **Sim rules kept a second time in TypeScript, with hand-matched constants.**
  - `app/src/game/complexes.ts` mirrors `complexes.rs`: `PLATFORM_GAP_M` 50 and `DEMAND_MERGE_M` 100 are "kept equal" by comment. The Rust header says the copy exists.
  - `app/src/game/buildings.ts` mirrors `building.rs`: `BUILDING_TOUCH_M` 8, `BUILDING_PER_M2` 0.002.
  - `app/src/map/terminalBays.ts` decides which platform each arriving train takes and whether single track splits at a station (`splitsAt`). It runs inside the clock worker so the drawing matches what "the capacity sums count". That is a sim rule living in a map file.
  - `app/src/map/stationGeometry.ts` still works out platform shapes on the page.
- **`app/src/map/` is two things in one folder.** The clock worker imports `map/network`, `lineBands`, `corridors`, `runRows`, `profiles`, `strokePost` and `terminalBays` to build draw buffers. The draw anchor (`map/geo.ts` `anchor`) is a module global that exists in both threads and is kept in step by message (`setAnchor` at `clock.worker.ts:1110` and `clockClient.ts:933`). That is why states, patches and undo each carry "unless the anchor moved" cases.
- **Clock worker state is one shared bag.** `clockState.ts` has 66 `export let` bindings and the clock files 105 in total, each written through a `put*` setter that any module may call. Nothing owns money, the frame or the follow-up state. The audit's D3 fix (one state object) saves lines but leaves ownership as it is.
- **`demandClient.ts` `*Host` splits are real and shallow.** Lines 347-421 and on are getter bags that hand the whole client to each "sub-controller". It is one object spread over 9 files. Passing `this` (audit D1) is the honest form.
- **Folders are not layers in the app.**
  - `game/` imports `map/` or `ui/` in 30 files. `pending.ts` imports renderer types; `crossoverOffer.ts` does arc geometry and calls the renderer.
  - `map/` imports `ui/` in 16 files. `stopCircleLayout.ts` and `stopMarkers.ts` read `ui/inspector/exactRows`; `trackTagRows.ts` reads prices from `ui/trackPrice`.
  - 70 files across `ui/`, `map/` and `game/` import `clockClient` directly.
- **Save decode:** `save/decode.rs` mixes old and current formats in one file (26 version markers). The audit calls it one 1,234-line function; I did not re-measure that.
- **Stop pinning has two representations** (`exact` beside `runs.rs` Pinned/Auto, with `sync_views`): 101 hits in 31 non-test files. T-5472 and T-5484 already cover it.

## 2. One-way flow failures

- **Money runs through the page. This is the biggest one.** `game/money.ts` says it outright: "Fare income is worked out here, on the main thread, because the riders are here", then sent back to the worker.
  - `game/clockFeeds.ts` posts `income`, `points`, `regionShares` and `star` to the clock worker, which owns the cash and the save.
  - Saved money therefore depends on a UI signal graph, an idle callback (line 123) and page-side stand-in rules (`settledIncome`, lines 49-79, for lines whose riders are still being calculated).
  - Stars are awarded by a page `effect` (lines 149-159).
  - The loop is: clock worker, page, demand workers, page signals, clock worker.
- **Three versions of the world on the page.** `world` (panels, layers, money), `clickWorld`/`clickNet` (what tools pick on, patched early), and the pending `Show` list (`game/pending.ts`, with guesses from `game/editGuess.ts`). Each kind of edit is described three times: the sim op, the worker's word (`clockWord*.ts`), and the page's guess. The 15 s, 30 s and 120 s backstops in `pending.ts` are there for when these disagree.
- **Message order is the protocol.** The "Map" bullet in `docs/architecture.md` runs about 300 lines of ordering rules (`later`, `early`, `rows`, `nameOnly`, `goesAhead`, `standAside`, `keepUntilState`, `whenNoneWaits`, `loadsFollow`, `ghostFirst`). Only `editTraits.ts` and `PASS_KINDS` in `clockFollowUpOrder.ts` state any of it as data. The rest is control flow across the `clock*.ts` files.
- **Auto crossovers feed back into routing.** The offer is state held on `TrackApi` (`set_auto_crossovers`, `accept_crossover_offer`, `clear_crossover_offer`), drawn by the page, then re-applied. T-5486 is the right fix.
- **Worker clients read UI signals.** `demandClient.ts` has 16 `effect(` calls and `clockClient.ts` 4, and `main.ts` has 30. Transport, policy and view state are mixed there.

## 3. Places beyond track

- **Clock worker (`app/src/workers/clock*.ts`):** the scheduler and the money loop above. Highest risk outside track.
- **`sim/src/demand/`:** direction is clean. Two smells: `api.rs` is over 3,000 lines, and demand reaches into track internals for shared constants (`track::boarding::shape_cum`, `track::span::gaps::SAME_RIDE_S`, `upgrades::BRT_STATION`) with no shared rules module.
- **`app/src/game/`:** the signal graph has side-effect `effect`s that post to workers (`clockFeeds.ts` 6, `ui.ts` 7). Worth a rule: computed values in `game/`, posting in one place.
- **`app/src/map/`:** split the worker-side buffer builders from the page-side renderer, and move bays and station shapes to the sim.
- **`app/src/ui/`:** the healthiest area. The main leak is `map/` importing inspector helpers, which belong in `game/`.
- **Docs:** `docs/track-rules.md` still marks R6 and R37-R39 as `(target: T-5473)` or `(target: T-5474)`, but both are archived as done on 2026-12-05.

## 4. Top moves, ranked by leverage

1. **New: make money one-way.** Work out fare income, points, region shares and stars off the page (in the clock worker, or a demand-side worker that posts straight to it). The worker already gets each day's riders for boarding. This removes the page from the saved-money path and deletes most of `clockFeeds.ts`. Any shift in figures on the NYC save gets reported.
2. **New: a declared scheduler for the clock worker.** One table of message classes (edit, preview, pass, question, timer) and their rights, grown from `editTraits.ts` and `PASS_KINDS`, replacing the hand-written holds. Design first; it is big.
3. **Widen T-5475: one description per edit.** T-5475 makes previews dry runs in the sim. Extend it so the dry run's result is also what the page draws ahead, and shrink `editGuess.ts` to what cannot wait for the worker's word. Measure click-to-word time first; if it is under a frame or two, most guesses can go.
4. **Fold into T-5486 and T-5472: `wasm/` holds exports only.** Whenever a stage touches `wasm/crossovers.rs`, `wasm/turns.rs` or `wasm/lines.rs`, the rule moves to `net/` or `world/` and tests stop needing `TrackApi`. No separate task needed.
5. **From the audits, not filed that I could find: the sim is the only copy.** Complexes and building members read from the sim (bloat audit item 6), then terminal bays and station shapes (item 11 plus `terminalBays.ts`). Alongside it, D1 and D3 as cleanup, with D3 done as owned state per module.

Already on the roadmap and still right: T-5414, T-5476, T-5472, T-5484, T-5475, T-5486, T-5490, and T-5489 and T-5481 after 0.5.

VERDICT (sim crate direction, demand over track): PASS
VERDICT (sim/track encapsulation, `wasm/` as the domain layer): FAIL
VERDICT (clock worker orchestration and the money loop): FAIL
VERDICT (app layering across `game`, `map`, `ui`, `workers`): FAIL
VERDICT: FAIL — one-way flow breaks at money (page to clock worker) and at the three page-side worlds; encapsulation breaks at `wasm/` and at the TypeScript copies of sim rules.

**For you** (Anita, via the orchestrator)

Questions
- File move 1 (fare income, points and stars worked out off the page) as a task for after the track stages? I'd say yes, P2: it takes the page out of saved money.
- File move 2 (a declared scheduler for the clock worker) as a design-first task? I'd say yes, P3, with a short design to you before any code.
- Widen T-5475 to cover what the page draws ahead (move 3), or keep it to sim previews only? I'd widen it after one measurement of click-to-word time.
