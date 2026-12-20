# T-7252 plan: a save keeps demand costs only from a whole solve

**Call made mid-build, 12-20 16:13 (orchestrator, to t7252):** Neon review: PASS (artifacts/trainworld/review/t7252-review.md), no findings to fix. Finish the plan's remaining checks: the one game run on resaved-nyc.save (own Vite, ?demandWorkers=3) with its two savedCosts reads, t5453-split-balance.mjs, held-saves.mjs (load path) and the gates, then report. The bench (perf_bench compare) is mine; ask for it in your report, don't run it.

**Call made mid-build, 12-20 16:22 (orchestrator, to t7252):** t5453-split-balance.mjs is broken on master the same way (the demandCache.ts import is unchanged since 12-18; your tree doesn't touch it), filed as T-7298: skip it, it is not yours. Run held-saves.mjs (load path) and report; I run the bench.

Written 12-20 against master e93998527 from the diagnosis (notes/T-7252.md, run records
`artifacts/trainworld/perfbench/runs/t7252-costs-*.json`). Paths are under `trainworld/app/src/` unless they start with
`trainworld/`. Nothing here was run. Serves P2 ("Loading and editing are within 20% of 0.4.7, on players' big saves as
well as the test saves"). This speeds a load's trips; it does not touch the wait after an edit (that is T-7259).

## Simplest model and invariant
- **Invariant (one sentence):** a cost row Holding keeps, and so a save carries, is a whole measurement of the game's
  own network: all five periods timed (each at least 1 ms once saved), from a solve sent after the loading game's network
  arrived; anything else is no row, and the unit plans as a guess.
- **Why it broke:** three places each half-check a row (`solveDone` "every >= 0 and some > 0", `noteMeasured` and
  `seed` "sum > 0", `buildUnits`/`loads`/`savedCosts` "sum > 0" again), the worker fills an untimed pass with 0, and
  `solveDone` takes rows from any non-rough solve, including the near-empty one of the old network with the new save's
  packs open (v2 in run nyc-2: 63 ms over 4 zones, sent at 7.8 s, before "loaded" arms the hold).
- **The model:** one predicate, `wholeRow` in workers/demandPlan.ts, decides what enters `Holding.measured` (in
  `noteMeasured` and `seed`). Readers then trust `m.cost` as it is. One gate in `solveDone` decides which solves may
  report. The worker reports -1 (not timed) instead of 0, the encoding `demandWorkerPlan.ts:243` already uses.
- **Nothing simpler:** dropping only zero rows at load leaves the gate open, so the next save written mid-load is bad
  again (the 12-12 save's way). Gating only the solve leaves Warsaw's and Leeds' rows. Repairing rows after a whole solve
  is what happens today, and the window before it is the bug. Deleting saved costs altogether may be simpler still; see
  "Not asked for".
- **Part 3, the 13.4 MB (same goal line):** `realms.ts` reads a new game's start beside the old game's stations. The
  "opened" message sets `mapStart` at once, while `built` still holds the previous game's realms, so a save with
  stations and no `start` shows every realm (`ALL_REALMS`) until its first world is counted. The `loadRealms` effect
  then asks for all of them, and more than 16 loads `packs/outlines.json`. **Invariant:** `shownRealms` reads the start
  and the stations of one game. `setGameStart` keeps the start pending, and `followStations` applies `startRealm`,
  `mapStart` and `built` together when that game's first world arrives (`w !== waitFor`, already its test for `gameIn`).
  This needs no protocol change. The T-1133 rule (a game started on the map shows every realm until it has a station or
  track) is unchanged.
- **Track rules:** none touched; 0 rows added, 0 removed.

## Changes
- **workers/demandPlan.ts**
  - New exported `wholeRow(row)`: five finite periods, each > 0. The doc comment on `SavedCosts` says every saved
    period is at least 1 ms.
  - `seed`: a row that fails `wholeRow` on its first five entries is skipped whole: no cost, no open, no mem. Its open
    and mem came from the same bad solve (the 12-12 row's 32 MB for New York). The partial-row branch goes.
  - `noteMeasured`: `cost` is taken only when `wholeRow`. The `length` and `sum > 0` test goes.
  - `savedCosts`: each period is written as at least 1 (a sub-ms pass is still a pass), so every saved row passes
    `wholeRow` on reload. The `sum <= 0` skip becomes `!m?.cost`.
  - `buildUnits` (`known` twice, the `measMs` sum guard) and `loads` (`hasMeasured`): `!!m?.cost` in place of the sum
    tests.
- **workers/demandWorkerSolve.ts `finishJob`:** a city row's period is -1 when the pass it solved has no `passMs` time
  (city or its everyday layer). A market row's period is -1 when any part it solved there has none. The `?? 0` goes.
  demandProtocol.ts:664's comment says "-1 for periods not solved or not timed here".
- **workers/demandClientPacks.ts:** new `netOnItsWay()`: `gameLoadArmed()` or `ahead` set and not arrived (the
  loading game's network has not reached the client). `inGameLoad()` becomes `hold || netOnItsWay()`, so there is one
  copy of the test.
- **workers/demandClientPublish.ts `solveDone`:** the stage-8 block (noteMeasured, noteWork, report, re-deal) runs only
  when `!this.h.packs.netOnItsWay() && s.svc === this.h.latest()`, the same "own network" test `settledDemand`
  uses at :94. Otherwise only `packs.endKeeping()` runs, as the else branch does today. The inline row check goes:
  rows go straight to `noteMeasured`.
- **game/realms.ts:** `setGameStart` sets `startZone`, `clicked` and `waitFor` as now, and stores the start as
  pending. `followStations`, on the first world after `waitFor`, sets `startRealm` and `mapStart` from the pending start,
  `gameIn`, and `built` from that world in the same effect run (one batch, so no reader sees them apart).
  `gameStartZone` (playtime ping, Money tab) is unchanged.
- **trainworld/docs/demand-runtime.md**, the `demandCosts` sentence (:232-233): rows come only from a whole solve of the
  game's own network; a row with an untimed period loads as a guess.

## Readers, from a search
- **`Holding.measured` cost (owner: `Holding`, demandPlan.ts):** demandPlan.ts:48-60 `seed`, :63-73 `noteMeasured`,
  :80-81 and :85 `noteWork`, :97-110 `savedCosts`, :117-118, :125-128, :135-138 `buildUnits`, :148 `loads`.
- **Writers into it:** demandClientPublish.ts:459-465 (costs; the only cost writer); demandClientSolve.ts:480, :485, :491
  (open and mem only, unaffected). `seed` caller: demandClientPacks.ts:238.
- **`unitMs` (owner: the worker's `finishJob`):** demandWorkerSolve.ts:903-921; demandProtocol.ts:664-665;
  demandClientSolve.ts:551-557 (merge keeps -1 where no worker timed it); demandClientCores.ts:278;
  demandClientPublish.ts:459-461. The `passMs` reader with the same -1 rule: demandWorkerPlan.ts:243.
- **Header `demandCosts` (stored and passed through, never read for meaning outside `seed`):** saveFile.ts:170, :370,
  :436-442; sharedSave.ts:69 (shape only, >= 0 stays valid); clockSaveOpen.ts:347, :354, :418-419, :429;
  clockState.ts:412; clock.worker.ts:934-935 (replaced whole by each report); protocolEdits.ts:543;
  protocolState.ts:921; clockFollowUpOrder.ts:95; clockFeeds.ts:17; openedZones.ts:45-50.
- **Checks on `Holding`:** checks/t3373-plan.mjs:124, :137, :141-149, :170, :205-210 (all rows positive: pass
  unchanged); checks/t5453-split-balance.mjs:40, :116-141 (`trueCost` positive: unchanged).
- **The gate's parts (owner: `DemandClientPacks`):** `ahead`: demandClientPacks.ts:248-250, :297-299, :310, :493, :496;
  demandClient.ts:556, :635; demandAside.ts:837. `inGameLoad`: demandClient.ts:201; demandClientMemory.ts:589;
  demandClientPacks.ts:317, :542, :953. `latest()`: demandClient.ts:240.
- **Realms (owner: realms.ts):** `startRealm`/`mapStart`/`gameIn` only in realms.ts:175-198, :228-234, :244, :259.
  `setGameStart`: clockClient.ts:1144. `followStations`: realmOverlay.ts:54. `shownRealms`: realms.ts:121, :146, :202,
  :210, :216; cityBoundaries.ts:358; intercityView.ts:360, :563; realmOverlay.ts:163; zoneFocus.ts:35, :74-76; the
  whole-file switch at coarseOutlines.ts:165, :204. `gameStartZone`: playtime.ts:80; MoneyTab.tsx:125.

## Deletes
- `solveDone`'s inline row test (demandClientPublish.ts:461).
- The `sum > 0` guards in `seed`, `noteMeasured`, `savedCosts`, `buildUnits`, `loads`, and `seed`'s partial-row branch
  (open or mem kept from a row whose cost is dropped).
- `finishJob`'s `?? 0` for an untimed pass.
- `inGameLoad`'s own copy of the ahead/armed test (now `netOnItsWay`).
- `setGameStart`'s immediate `startRealm`/`mapStart` writes (moved, not copied).
- Old saves: their rows are read through `wholeRow` in `seed`. A bad row is a guess, and the first whole solve's report
  replaces the header's rows whole (clock.worker.ts:935). No old path or "unconverted" branch is kept.

## What the player will see
A save written while its trips were still being calculated (Save, Save and quit, or an autosave during a load) loads
as fast as any other save. On the New York test save re-saved 12-12, that is about 33% off the trips wait, 43.6 of 133.2 s
(diagnosis: 133.2 s as made against 89.6 s with its costs removed). Saves with zero rows (Warsaw day 356, Leeds day 26)
plan like a save with no costs; not measured, probably small. Saving during a load no longer writes bad costs, so this
stops recurring. A 0.4 save re-saved in the beta (no start zone), and boblovespi's, download 13.4 MB less on every
load: about 26% of the bytes, 86.6 to about 64 MB with both parts. It saves no seconds (89.6 against 88.5 s). Saves
with good costs, new games and edits see no change. No new player text. One changelog item:
`tools/changelog.py add` (loading, `--fix`): "Loading a save made while trips were still calculating is as fast as
loading any other save."

## Not asked for
- **Delete saved costs altogether?** The 0.4 save (no costs) plans as well as the fixed one (88.5 against 89.6 s), and
  T-5453's hedge now covers guessed plans. If a save with good costs loads no faster than the same save without them,
  the whole `demandCosts` path (header field, `seed`, `savedCosts`, the report message, the clock worker's copy) could
  go. The stop-rule bench can tell for two more loads (below). If it is equal within run spread, I'd file "Saves stop
  carrying demand costs" as a delete task. Is that worth measuring?
- **The near-empty solve itself** (the old network solved with the new save's packs, between `stationsAhead` and
  "loaded") is work for nothing, and it ends the load's `keeping` early. Holding solves back while `netOnItsWay()` is
  true would remove it. It is not needed for this goal. File it?

## Edit time and derived state
- **Edit time ok.** The gate is O(1) per finished solve and `wholeRow` is 5 compares per unit. `realms.ts` does the same
  work, moved one message later. No scan in a loop, no cache skipped, no whole-save work per edit or preview.
- **Derived state:** none new. `Holding.measured` stays derived from solves; the clock worker's `demandCosts` stays a
  copy replaced whole by each report. The pending start in realms.ts lives one message (opened to first world).

## Tests and done command
- **checks/t3373-plan.mjs** (pure Node; fixture: its own `Holding` set-ups at :124 and :137):
  - `seed` with the 12-12 save's rows (`nyc [1,1,1,0,0,4236,32]`, `market [12,2,11,0,0,1063,105]`) and Warsaw's
    `[0,0,328,161,160]` plans exactly as seeding nothing for those units (`planAll` on 3 workers: nyc a guess, hedged).
  - `noteMeasured` with a row holding a 0 or a -1 keeps the earlier cost.
  - A unit with a 0.3 ms period round-trips through `savedCosts` and `seed` with all five periods (each at least 1).
- **One game run** (play.mjs, own Vite, `?demandWorkers=3`) on `artifacts/trainworld/scratch/bench6269c/resaved-nyc.save`:
  - `twDemand.client.holding.savedCosts()` read when the first non-rough solve with zones is done, before the final:
    no `nyc` row.
  - After trips are calculated: nyc's five periods are each in the thousands of ms.
  - If the near-empty solve does not appear in 2 loads, say so and keep the second read only.
- **Done:** `npm run check --prefix trainworld/app`; `node trainworld/checks/t3373-plan.mjs`;
  `node trainworld/checks/t5453-split-balance.mjs`; `node trainworld/checks/held-saves.mjs` (load path);
  `node trainworld/checks/gates.mjs --change fix`.
- **Budget row "Loading, memory":** the above plus one bench by the orchestrator's bench builder, under the hold:
  `perf_bench.mjs compare <master dist> <tree dist> --saves resaved=<resaved-nyc.save>,nyc --runs 2`, plus
  `bob,bob-nocosts` on the tree dist alone if she says yes to the first "Not asked for" item.

## Stop rule (same run, master's figures)
- Head on the re-saved save: trips seconds at most master's on the 0.4 save (`nyc`) plus the spread of master's two
  runs. MB down at most master's `nyc` MB plus that spread. No `packs/outlines.json` request in head's record.
- Head on `nyc`: trips seconds and MB within the two runs' spread of master's `nyc`.
- If head's re-saved trips stay above that, stop and report nyc's holders and solver from the run record. Do not tune.

## Production files
- trainworld/app/src/workers/demandPlan.ts#wholeRow#seed#noteMeasured#savedCosts#buildUnits#loads#SavedCosts
- trainworld/app/src/workers/demandClientPublish.ts#solveDone
- trainworld/app/src/workers/demandClientPacks.ts#netOnItsWay#inGameLoad
- trainworld/app/src/workers/demandWorkerSolve.ts#finishJob
- trainworld/app/src/workers/demandProtocol.ts#FromDemand
- trainworld/app/src/game/realms.ts#setGameStart#followStations
- trainworld/checks/t3373-plan.mjs
- trainworld/docs/demand-runtime.md

## Size and builder
About 60-80 lines changed, most of them in demandPlan.ts. Similar App logic fixes by Astra took 11.5-15.4 min of agent
time (T-7258, T-7260); with a game run and the realms part: **35-45 min, GPT-6.3 Astra** (loading line), plus about
15 min for the Sonnet bench builder. T-7265 (Auto never copies on a first load) is separate and untouched.

VERDICT: simplest

## Plan check gaps (orch 14, 12-20)
- solveDone: add `&& !this.h.packs.netOnItsWay() && s.svc === this.h.latest()` to the existing `if` at demandClientPublish.ts:459 with no new `else`; do not call `packs.endKeeping()` on the near-empty solve (it would clear `packs.kept` before the real solve). endKeeping still runs after the real solve, on fail, on the next stationsAhead or for an empty game.
- Readers: clockSaveOpen.ts:35 reads `cs.demandCosts` for the save header (pass-through, unchanged).
