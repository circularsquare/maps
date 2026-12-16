# T-6713 diagnosis: why Click 2 waited 967 ms, Clicks 3–4 posted late, and `previewStation` still sat behind Click 3

Read-only diagnosis of bench report `r-c1581ae1` (`asianita-day568.save`, `clickrun --steps`, 4-core hold; raw outputs `bciqbej0a.output` for tree, `bomdhhkgs.output` for master). No source files changed.

## Premise the build assumed

Deferring `previewStation` via a `MessageChannel` yield (`clockState.ts` `editWaitsBehind`) in `clock.worker.ts` `enqueue` only lets an already-posted edit overtake the check without letting a follow-up piece's 0 ms timer (`clockFollowUp.ts` `pump` / `stepThenRun`) cut in, and changes nothing else about when follow-up work or deferred checks run.

## Observations from `r-c1581ae1` (tree vs master)

Tree (`bciqbej0a.output` line 102):
- Click 1: `post: 13, confirm: 183, answer: 196, queued: 25, behind: {}, apply: 22, patch: 118, pageLong: ["30+73"]`
- Click 2: `post: 14, confirm: 1005, answer: 1013, queued: 967, behind: {"settle: timing": 263, "rows": 703}, apply: 19, patch: 4, page: ["5 sent previewStation", "42 sent stationName", "1005 applied"]`
- Click 3: `post: 810, confirm: 1105, answer: 1114, queued: 195, behind: {"demand's snapshot": 190, "previewStation": 4}, apply: 96, patch: 4, page: ["796 applied", "804 edited", "826 sent stationName", "999 sent demandFeed", "1003 sent previewStation", "1105 applied"]`
- Click 4: `post: 822, confirm: 881, answer: 885, queued: 32, behind: {"settle: trains noted": 31}, apply: 23, patch: 5, page: ["499 applied", "506 edited", ..., "808 applied", "816 edited", "832 sent previewStation", "837 sent stationName", "881 applied"]`

Master (`bomdhhkgs.output` line 17):
- Click 1: `post: 10, confirm: 55, answer: 66, queued: 2, apply: 29, patch: 12`
- Click 2: `post: 12, confirm: 423, answer: 432, queued: 380, behind: {"rows": 351, "previewStation": 30}, apply: 23, patch: 7`
- Click 3: `post: 127, confirm: 181, answer: 186, queued: 24, behind: {"previewStation": 23}, page: ["81 sent previewStation", "112 applied", "121 edited", "147 sent stationName", "150 sent previewStation", "181 applied"]`
- Click 4: `post: 11, confirm: 176, answer: 224, queued: 46, behind: {"demand's snapshot": 3, "settle: services": 42}`

## Root causes

### 1. Why Click 2 queued 967 ms behind `settle: timing` (263) + `rows` (703)
Two consecutive follow-up pieces from `clockFollowUp.ts` `pump(f)` ran in front of Click 2 (`settle: timing` ends with `settle_owed_step()` returning `false` and `settleOwed(f)` yielding; the very next `pump(f)` step enters `stateSteps` with `cs.piece = "rows"` -> `buildState()`).

1. **Ordering bug (`clock.worker.ts` `enqueue` + `clockState.ts` `editWaitsBehind` + `clockFollowUp.ts` `pump`):**
   - Click 2's `previewStation` (posted at +5 ms) and `edit` (+14 ms) both arrived while Click 1's `settle: timing` ran.
   - When `settle: timing` finished, `pump(f)` (`clockFollowUp.ts:181`) armed `followTimer = setTimeout(() => pump(f), 0)`.
   - `onmessage(previewStation)` ran, and its microtask hit `await editWaitsBehind()` (`clock.worker.ts:212`). Because `onmessage(edit)` had not run yet, `cs.editsQueued` was `0`, so `editWaitsBehind()` posted `editYield.port2.postMessage(0)` and **suspended `cs.messages`**.
   - `onmessage(edit)` then ran, incremented `cs.editsQueued` to `1`, and chained `edit` behind the suspended `cs.messages` — **without** cancelling `followTimer` or calling `standAside(followUp)` (which only runs inside `dispatch()`, `clock.worker.ts:431`).
   - Because `setTimeout(() => pump(f), 0)` was already due before `editYield.port2.postMessage(0)` was posted, and `pump(f)` / `stepThenRun(f)` never check `cs.editsQueued`, `pump(f)` fired ahead of `editYield.port1.onmessage` and ran `rows` (703 ms) in front of the waiting edit.
   - Note: the bench report only counted `settle:*` pieces and missed that `rows` is a follow-up piece (`stateSteps`); Click 2 actually had 2 follow-up pieces in `behind` vs master's 1, directly tripping the plan's own piece-cut-in stop rule.
2. **Why `rows` itself was 703 ms vs master's 351 ms:**
   - Nothing in the 12-line diff touches `buildState()` or `settle_owed_step()`. The 2–3x scaling across every synchronous task in the tree hold (Click 1 `patch` 118 vs 12 ms, `settle: timing` 263 vs 91 ms in clean t6701, `rows` 703 vs 351 ms) is CPU contention from the 22 late arrivals (`cargo x2`, `trainworld_sim`, `chrome x4`, `python x4`, `heldBusyPctMax: 100`). In master, Click 1 finished in 55 ms so its follow-up was already inside `rows` when Click 2 arrived; in the tree, Click 1 took 183 ms so Click 2 landed in `settle: timing`, exposing the `MessageChannel`-vs-`setTimeout(0)` race.

### 2. Why Click 3 posted at 810 ms and Click 4 at 822 ms
Pure downstream cascade from Click 2 taking 1013 ms (`answer`) instead of master's 432 ms. `fireClicks` fires presses 300 ms apart; `toolWait.ts` `waitClick` (`mapBehind`: `tk.clicksOut > 0 || editsOut() > 0`) holds each press until the previous click's `edited` arrives.
- Tree Click 3: Click 2's `edited` arrived at `804` -> Click 3 posted at `810` (+6 ms).
- Tree Click 4: Click 3's `edited` arrived at `816` -> Click 4 posted at `822` (+6 ms).
- Master Click 3: Click 2's `edited` arrived at `121` -> Click 3 posted at `127` (+6 ms).

### 3. Why `previewStation` (4 ms) still sat behind Click 3
This was **Click 2's deferred `previewStation`**, not Click 3's, and it ran ahead of Click 3 because a blocking timer (`demand's snapshot`, 190 ms) ran *during* `editWaitsBehind()`'s `MessageChannel` yield:
1. Click 1's `settleOwed` (at the end of `settle: timing`) called `scheduleSnapshot()` (`SNAPSHOT_DEBOUNCE_MS = 500`). The 703 ms `rows` cut-in made `snapTimer` overdue by the time Click 2's edit finished at Click 3 `t = 804`.
2. At `t = 804`, Click 2's edit finished and Click 2's deferred `previewStation` reached the front of `cs.messages`. Click 3 had not posted yet (`post: 810`), so `cs.editsQueued === 0`, and `editWaitsBehind()` posted `editYield.port2.postMessage(0)` at `t = 804`.
3. Before `editYield.port1.onmessage` ran, the overdue `snapTimer` fired `demand's snapshot` (`t ≈ 804..994`, 190 ms). Click 3's edit was posted at `t = 810` *during* `demand's snapshot`.
4. When `demand's snapshot` finished (`999 sent demandFeed`), `editYield.port1.onmessage` (posted at `t = 804`) ran **before** `onmessage(edit #3)` (posted at `t = 810`). `cs.editsQueued` was still `0`, so `editWaitsBehind()` returned `false` and ran Click 2's stale deferred `previewStation` (`t ≈ 999..1003`, 4 ms). Its `stationCheck` reply cleared `clockClient.ts` `this.stations.busy` and immediately flushed Click 3's waiting hover (`1003 sent previewStation`), and Click 3's edit finally began `apply` at `t = 1005` (`queued: 195 = 190 + 4 + 1`).

## What changes next

1. **`clockFollowUp.ts` `stepThenRun` and `pump`** (eliminates the `rows` cut-in):
   At the start of `stepThenRun(f)` and `pump(f)`, if `cs.editsQueued > 0`, do not run the piece — re-arm `followTimer = setTimeout(() => stepThenRun(f), 0)` (or `pump(f)`) and return immediately. Then while `cs.messages` is yielding in `editWaitsBehind()`, no follow-up piece (`settle:*`, `board`, `rows`, `network:*`) can cut in ahead of an already-queued edit, and if that edit is dropped before `dispatch`, the re-armed timer still finishes the follow-up.
2. **`clock.worker.ts` `enqueue`** (eliminates Click 2's stale deferred `previewStation` running ahead of Click 3):
   Track a counter incremented only when an edit succeeds (`r === 0 && !noop`, not on refusal — unlike `cs.trackVersion`). When `previewStation` is deferred via `enqueue(msg, game)`, capture that counter; when it later reaches the front, if the counter changed (an edit succeeded and changed `clickWorld().version`, so the ghost's old key is already stale), answer immediately with `failAnswer(msg, [])` (0 ms, no `previewStation` lap, frees `clockClient.ts` `this.stations.busy`) instead of running WASM. Refused clicks leave the counter unchanged, so their stationary ghost still gets its verdict, and `checkPortNow` has no edit ahead of it.
3. **`clockState.ts` `editWaitsBehind`** (closes the stale-yield race after a blocking timer):
   Time the `MessageChannel` hop (`t0 = performance.now()`). If `!cs.editsQueued` after the hop but `performance.now() - t0 > 5` (a blocking timer such as `demand's snapshot` ran during the yield, so an edit posted during it can sit in `onmessage` behind `editYield`), yield one more hop (capped at 2) before returning `cs.editsQueued > 0`.
