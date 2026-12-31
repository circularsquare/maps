### Two things to weigh

1. **Landing B — why `Unmerged::Price` existed and what dropping it changes:**
   - **Why it was added:** Gemini's saves review of T-3961 (`trainworld/notes/T-3961.md#L102-L110`) flagged that joining two pieces re-samples water (12.5 m) and terrain (25 m) along the joined piece. `Unmerged::Blueprint` was widened to protect blueprint quotes, and `Unmerged::Price` (`trainworld/sim/src/track/legacy.rs#L382-L385`, calling `Network::price_of_fit` at `trainworld/sim/src/track/net/edit.rs#L951-L955`) was added so built value wouldn't shift by more than 1 mm of track. Even then, `notes/T-3961.md#L106-L110` noted terrain and roads land *after* load (`rework_ground`), moving NYC built value by +$1.07 M on $767.8 B (1.4 ppm, "not cash"), and `trainworld/DECISIONS.md#L166` (T-3965) already merges sandbox starts in `realsave` with no water or terrain.
   - **Impact on player & Goals (Saves 1):**
     - *Stations & platforms:* 72 more old station nodes on the typical save (536 vs 464, `artifacts/trainworld/scratch/t8534/out.log#L3`) become anchors (`legacy: true`) on a joined piece — the same set already produced whenever water/terrain haven't landed yet. `Unmerged::Blueprint`, `Ways`, `Kink`, `Length` (1 mm), `Upkeep`, `Reach`, `Platforms`, and `Lines` (`legacy.rs#L329-L412`) all stay, so platforms, passing loops, own-ways, turnbacks, daily upkeep, and blueprint quotes are untouched. The player only sees a consistent count in the optional "Redraw for free?" prompt.
     - *Lines running:* `TrackWorld::merge_old_stations` (`trainworld/sim/src/track/world/load.rs#L602-L655`) checks `check_line` for every previously running line and reverts/pins stations on any broken line, so **no running line can break** (Goal Saves 1 in `trainworld/GOALS.md#L50` is upheld).
     - *Built value:* Built `edge_cost` (net worth, not cash; also read if the player later rebuilds that constructed piece in `trainworld/sim/src/track/wasm/rebuild.rs#L1169` and `#L1198`) can shift slightly on the extra water/terrain merges; the plan gates landing on reporting typical + NYC old-save built values for the orchestrator's call.

2. **Landing A — can a player end up better off with a city's data missing than with it, over a whole day?**
   - **Yes, in three ways:**
     1. **Loss-making network:** Any city whose network loses money over a day (`fares < running + wear + flat upkeep`, e.g. a newly built or unprofitable city) nets **$0/day** while its file is missing instead of losing cash every hour.
     2. **Partially-missing line / inter-city fares:** On a line spanning a loaded city A and a missing city B, A's local fares (and inter-city/market fares when the market pack loaded) still pay while B's share of running cost, wear, and flat upkeep are waived; if B's stretch is costly and low-ridership, the player nets more than with B loaded.
     3. **Bug in the plan's cache/stale-result path:** `unreachable` (`trainworld/app/src/workers/demandClientPacks.ts#L1308`) adds a city to `missingCities` without checking whether `demandByDay` still holds figures for it (e.g. from the demand cache on load, `trainworld/app/src/workers/demandClientCache.ts#L245`, or a prior solve before going offline). If all packs fail, `settleIdle` (`trainworld/app/src/workers/demandClient.ts#L353-L368`) never clears `demandByDay`, so the player collects **100% of cached fares while paying $0 running cost and $0 upkeep** for the whole day. (Fix in item 6 below.)

---

### Plan check

1.
VERDICT: simplest
- Both landings are the simplest model: A reuses the clock worker's existing per-city shares (`clockMoney.ts`) with no parallel money model or clock-freeze mode; B deletes `Unmerged::Price` and `price_of_fit` so old saves convert from the save alone with no waiting path.
- rule: While a city's trip data cannot load, its lines and track there cost nothing until figures that include it appear, and old saves convert from the save alone without waiting for downloads; exceptions: loans, purchases, construction, and lines' parts outside missing cities still charge (keep — otherwise one missing suburb freezes the whole game or gives free track/trains), and missing only the between-cities file still charges (keep — local trips still earn).

2. edit time ok
- Nothing is added per edit, trial, or preview. `clockMoney.ts#settle` skips the missing-city check when `cs.missing` is empty and otherwise checks only each line's few cities; Landing B removes `price_of_fit` ground reads during old-save load.

3. derived state: `missingCities` signal in `trainworld/app/src/game/demand.ts` (mirrored to `cs.missing` in `clockState.ts` via `demandFeed`).
- Needs refresh in `demandClientPacks.ts#unreachable` and `#again`, `demandClientPublish.ts#publish`, **and** clearing on game reset/switch (missing from plan), plus gating so a city whose fares are still being paid from a cached/prior `demandByDay` is not treated as free. `coverFor` (`clockWorked.ts#L178`) and `lineRunFactorOf`/`upkeepFactorOver` stay on full costs as intended; note in `clockMoney.ts#L135-L138` that passing renormalized non-missing shares to `lineRunFactorOf`/`upkeepFactorOver` and scaling `run` by `keep` correctly prices the non-missing cities at their own countries' rates.

4. visible: as asked; controls: none new
- No new UI strings or controls; the existing "{name} could not load" tag is unchanged, and the two "Not asked for" items are explicitly deferred.

5. limits: ok
- No fixed speed or memory stop rules. No track rule rows added or rewritten (0 words <= 30). Landing B removes `Unmerged::Price` (`sim/src/track/legacy.rs#L383-L384`), naming what it held up (`notes/T-3961.md#L102-L110`) and what it lets through (72 old station nodes on the typical save); all other `Unmerged` refusals stay.

6. gaps: four fixes needed before launch:
- **Landing A — cached/prior fares paid at $0 cost & reset/reactivity:** Gate `missingCities` (or `clockMoney`) so a city is only free when `demandByDay` does not hold figures for it (otherwise cached fares on an offline load pay 100% at $0 cost because `settleIdle` at `demandClient.ts#L353` leaves `demandByDay` intact). Clear `missingCities` on game reset/switch (not only `cs.missing` in `forgetWorked`). Read `missingCities.value` synchronously inside `demandFeed.ts`'s `effect` (`demandFeed.ts#L56-L65`) so a failure without a new `demandByDay` still posts a feed.
- **Landing B — new track test breaks `track-rules.mjs`:** No row in `trainworld/docs/track-rules.md` names `ground_tests.rs`, so adding a new `#[test]` in `sim/src/track/wasm/tests/ground_tests.rs` increases the unnamed track test count (`trainworld/checks/track-rules.mjs#L1`). Extend an existing test in `ground_tests.rs` (or merge/delete an unnamed track test to make room).
- **Landing B — worker allowlist & build for `run.mjs`:** `trainworld/tools/worker_allowlist.py#L336-L337` and `#L695` only allow `node` on the worker's *own* tree scratch folder (`artifacts/trainworld/scratch/<tree>`), not `scratch/t8534/run.mjs`. Furthermore, `artifacts/trainworld/scratch/t8534/run.mjs#L11` hardcodes the published `0.5.2.1` `dist` rather than a tree build (`CLAUDE.md#L89` forbids full builds). Have the worker build WASM via `agent_cargo.py wasm` and run an adapted copy in its own scratch folder (or `play.mjs` against its Vite).
- **Landing A — TS test path & master baseline:** Spell the done command with `src/` (`npm run test:ts --prefix trainworld/app src/workers/clockMoney.test.ts` and `src/workers/demandKept.test.ts`, required by `worker_allowlist.py#L210`), and state master's offline-run baseline for the typical-save check.
- Verified clean: `Unmerged::Price` and `Network::price_of_fit` have no other callers or tests in `sim/src/`; `clockMoney.test.ts` and `demandKept.test.ts` exist and already cite `docs/track-and-service.md` and `docs/demand-runtime.md` headings; `docs/track-and-service.md` ("Fares and the ledgers" `#L3070`, old-save stations `#L1407-L1413`) and `docs/architecture.md` (`#L762-L777`) exist as cited.

### Goals

- Task head tags (`TASKS.md#L62-L67`) name no `GOALS.md` goal id.
- goals: none further away (Saves 1 is upheld by `merge_old_stations`'s `check_line` rollback/pin in `world/load.rs#L647-L655`; Performance 2 and 3 are untouched).

CHECK: PASS WITH FIXES
