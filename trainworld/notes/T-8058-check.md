VERDICT: simplest

1. **Simpler model?** Removing the artificial `goAllows` round barrier on multi-worker main-pool loads is the simplest model for this gain. Sharing out the work more evenly cannot replace it: on both `typical` and `nyc`, total work across workers is already balanced within 2–9% (`notes/T-8058.md:63-64, 90-91`), and `goWait` comes from **per-round** alternation as different populations settle/rest at different rounds (`notes/T-8058.md:45-52, 66, 80-87`), which static `Holding` (`demandPlan.ts:275-283`) cannot predict without copying packs mid-solve.
   - `rule: During a load, each worker starts its next calculation round as soon as the loads it needs from other workers have arrived, without waiting for every worker to finish the previous round; exceptions: none (though focus-pool cached loads and phone bare-copy closing need to be decided — see below).`

2. **Edit time?** `edit time ok` — edits run `runEditLocal`/`runEarly` (`job.barrier = false`, `demandWorkerPlan.ts:361, 519, 526`), which never used `goAllows`.

3. **Derived state?** `derived state: none` — removes `state.go` and `goAllows` (`demandWorkerState.ts:55, 149-150`).

4. **Visible?** `visible: as asked` — no new UI or player-facing text. (Note: intermediate-round clicks/hovers regress to waiting for final unless handled — see point 1 below.)

5. **Limits?** `limits: ok` — compares before/after on the same saves, does not judge seconds, and removes no track rule, penalty or test limit.

6. **Gaps?** `gaps:`
   - **Missed callers of `kind: "go"`:** `demandFocus.ts:85-87` (`FocusPool.go`) and `demandAside.ts:327` (`if (r < ROUNDS && !this.cached(s.cities[0])) this.fpool?.go(s.version, r + 1)`) are absent from the plan's Production files. Under T-2533, when a cached result is shown (or arrives mid-solve), `demandAside.ts:327` withholds `go` so the focus worker stops at round 0 instead of burning CPU on rounds 1–3 (`demandQueries.ts:349-352`, `docs/demand-runtime.md:746-748`). Deleting `kind: "go"` breaks compilation in `demandFocus.ts:86` and breaks T-2533 unless `focusPool` stops another way (e.g. `rounds: 0` when cached at start, or keeping `go` only for `only`/focus solves, which has 0 ms peer wait since `FOCUS_WORKERS = 1`, `demandFocus.ts:19`).
   - **Broken test not named:** `demandKept.test.ts:119, 122, 207, 212` records `kind === "go"` in `went` and asserts `went.length === 1 && went[0].version === h.version && went[0].round === ROUNDS` on a twice-refused barrier solve.
   - **Clicks/hovers check contradicts removing `goAllows`:** The plan's check requires *"a click and a hover during round 1 answered with one round's figures"* and *"not wait much longer than today"* (`T-8058-plan.md:11, 17`), which will fail when a fast worker is ahead (see Point 1 below).
   - **`loadLeft.ts:75` time-left bug:** `notePiece` resets `t.is = t.was = 0` whenever `pass !== t.pass` (`loadLeft.ts:75`). With workers running different rounds concurrently, `t.pass` ping-pongs and zeroes the `again` pace factor (`loadLeft.ts:106`).
   - **`tellRests` bug:** Leaving unready `(c, q)` in `due` across rounds drops `round - 1` rests and sends duplicate `round` rests (see Point 3 below).
   - **Checks & budget:** The plan asks for 2 saves × 2 worker counts (2 and 3) before and after (8 Chrome loads) plus a round-1 click/hover check, without naming the exact command or script. Note that a worker cannot run `artifacts/trainworld/scratch/t8058/count_waits.mjs` directly (`worker_allowlist.py:14`: `node` only runs a relative path or the worker's own scratch folder).

---

### Settling the plan's five points (from the code)

1. **Bubbles, clicks and hovers during a load:**
   - **Never mix two rounds:** Safe. Bubbles snapshot `subSums` into `sumsByRound` and post `sums` per round before starting `round + 1` (`demandWorkerSolve.ts:812-823`, `demandWorkerState.ts:124-133`), keyed by `${version}:${round}:${city}:${day}` (`demandClientSolve.ts:457`, `demandQueries.ts:830-831`). Live queries (`BY_ROUND`, `purposeModes`, non-weekday `subSums`) check `roundsHeld[q] === msg.round` (`demandWorkerQuery.ts:157, 200, 213`), reply `stale: true` if past the round (`:184`), and `covered()` / `mask !== ALL_PERIODS` rejects partial answers (`demandQueries.ts:139, 544, 943`).
   - **Wait much longer than today — YES (regression to T-327):** `target()` asks for `round: published + 1` with `wait: true` (`demandQueries.ts:369-373`). Without `goAllows`, a fast worker (e.g. `w0` on `typical`, finishing `r0` 2.37 s ahead of `w1`, `notes/T-8058.md:45-49, 66`) advances into `r1` or `r2` while `published` is still `0`. Any `BY_ROUND` click/hover on a shared zone (`ngo`), a fast worker's zone, or `transfers` gets `stale: true` from the fast worker, `covered()` discards the slow worker's reply, `roundAnswer` retries at most `tries = 2` times only after `published` advances (`demandQueries.ts:452-456`), and `purposeModes`/`tripLengths` have no retry loop (`demandQueries.ts:526-547, 719-748`) — so clicks/hovers fall through to `staleDone()` at the final (`ROUNDS = 3`, `demandQueries.ts:419-423`), the exact 11–12 s wait T-327 added `goAllows` to prevent (`notes/archive/t0001-0499/T-327.md:18-23`). Either accept waiting for final on multi-worker intermediate clicks or keep a snapshot/gate only when a query is waiting.

2. **What a worker still holds of `round - 1` when another asks for it:**
   - **Peer `loads`:** Safe. Each worker sends `ownLoads()` (`kind: "loads"`) at the end of `step()` (`demandWorkerSolve.ts:207-213`) before advancing; the page forwards it synchronously (`demandClientSolve.ts:435-439, 449-454`) into the peer's `inbox` (`demand.worker.ts:142-144`), which keeps all rounds `0..job.rounds` until the next `prepareJob` (`demandWorkerPlan.ts:101`). Final-round `capOr` reads `partners(..., 0)` and `partners(..., round)` from `inbox` (`demandWorkerSolve.ts:224, 229`), so no worker reads another's live state for `loads`.
   - **`sumsByRound`:** Safe — kept per round until `setupWork` (`demandWorkerState.ts:127`, `demandWorkerPlan.ts:643`).
   - **Live period state (`roundsHeld`):** Overwritten on entering `round + 1` (`demandWorkerSolve.ts:793`), causing the Point 1 query miss above.

3. **`tellRests` (`demandWorkerSolve.ts:144-154, 776, 805`):**
   - **Breaks without a fix:** At `:776`, `tellRests(r, due, round - 1)` now runs before `step()` waits for `loads(round - 1)`. If peer `loads(round - 1)` is not yet in `inbox`, `:148` skips `d` and leaves it in `due`. Then `step()` mutates `a`'s loads to `round` (`:194`), and `:805` adds a new `{ c, q }` to `due` and calls `tellRests(r, due, round)` — which re-reads the leftover `d` from `round - 1` under `round`'s key, dropping `round - 1`'s rests and sending duplicate `round` rests. At `round === job.rounds`, `:805` doesn't run, so `r = 2` rests are lost. Fix: flush pending `round - 1` rests inside `step()` right after `await loads(round - 1)` (`:183`, before `crowdOr` at `:194`) and clear `due` between rounds.

4. **`s.ahead`, `state.pending`, rough solve, focus pool, phone (`auxShared`):**
   - **`s.ahead`:** Each worker runs `round = 0..job.rounds` in order and `postMessage` is FIFO, so `e.byRound[r]` in `demandClientSolve.ts:667-700` still completes before `e.byRound[r + 1]`. A fast worker can finish group 0 (`solved(r, c)`, `:844`) and enter group 1 (`agreeKeep`, `:768`) while a slow worker is in group 0; `figures(..., state.jobClusters)` (`:828`) is safe because group 0 is already final on the fast worker and the page holds group 1's `result` in `got.byRound` until all workers finish. However, `isHeld(cl)` becomes true on the fast worker for group 0 (`demandWorkerQuery.ts:172, 201`), so intermediate-round clicks on the viewed cluster miss. Also `loadLeft.ts:75` breaks (above).
   - **`state.pending` (edit midway):** Safe. `solve` sets `state.pending` and calls `state.wake?.()` (`demand.worker.ts:98-105`); every `waitWake` (`agreeKeep` `:62`, `partner`/`partners` `:92, :101`, `zones`/`agreeSplit` `demandWorkerPlan.ts:113, 306`) and `step()` (`:202-203`) checks `state.pending`. On `refuse` (`demandClientSolve.ts:351`), workers are no longer blocked on `go` and finish naturally.
   - **Rough solve (`only`):** Safe under both `SPLIT = "plan"` (`demandWorkerPlan.ts:58`) and `?split=0` (`splitRound`, `demandWorkerSolve.ts:780-785`); `got.byRound` still publishes in order.
   - **Focus pool (`demandFocus.ts`, `demandAside.ts`):** Breaks T-2533 cached-load stop-at-round-0 unless handled (see Gap 1).
   - **Phone (`auxShared`, 1 worker):** `demandClientSolve.ts:719` (`closeCovered`) closes bare copies between round 0 and round 1 while the single worker waits at `goAllows`, freeing bare WASM memory before round 1 (`demandWorkerPacks.ts:282-290`, T-4433). Without `goAllows`, the single worker immediately starts round 1's first pass before `close(bare: true)` arrives, keeping bare copies in WASM memory through that pass for 0 ms of peer-wait gain.

5. **Memory held by a fast worker (and page):**
   - **Fast worker:** Unchanged. WASM holds one live round per period (`release_skims()` at `demandWorkerSolve.ts:807`), and JS `trail` (`demandWorkerState.ts:224-231`), `inbox` (`demandWorkerPlan.ts:101`), and `sumsByRound` (`demandWorkerPlan.ts:643`) already retain all rounds `0..job.rounds` for the solve.
   - **Page (main thread):** Increases slightly — `got.byRound[round + 1..2]` (`demandClientSolve.ts:692, 725`) and `pub.pushed` (`:457-463`) hold fast workers' ahead-round `Result` and `sums` typed arrays until the slow worker finishes the earlier round (previously at most 1 round in flight).

---

### Goals

- Task `T-8058` has no goal id in its head tag (only `{L:loading}`).
- `goals: none further away` (moves Performance 2 closer; Performance 3 unaffected).

CHECK: PASS WITH FIXES
