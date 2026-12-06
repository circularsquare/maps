# T-4442 Root-Cause Audit: `settle: timing`, Clicks 3–4 `post`, and `network: lines`

Date: 2026-12-06  
Worktree: `t4442-timing-post` (branch `tw/t4442-timing-post`)  
Scope: Audit of remaining ~1 s Asia click-run latency (`settle: timing` 809–889 ms, Clicks 3–4 `post` 589–941 ms, `network: lines` 107–385 ms) + 27-line `app/`-only incremental cache fix in `networkLines.ts` / `network.ts` / `lineBands.ts`. `sim/` untouched (`T-5414` owns `sim/`).

---

## 1. Bottleneck 1: Click 2 `queued: 903–987 ms` (`behind: {"settle: timing": 809–889, "rows": 93–97}`)

### Why `settle: timing` runs right after Click 1 (before Click 2 arrives)
- After Click 1 (`addStation`, `patched = true`, `early = false`, `charge = 0`), `handleEdit` (`app/src/workers/clock.worker.ts:746–768`) sends `applied` (with `patch`) and `edited`, then calls `later(..., waiting, early ? EARLY_WAIT_MS : 0, undefined)`.
- `later` (`app/src/workers/clockFollowUp.ts:66`) schedules `stepThenRun(f)` via `setTimeout(() => stepThenRun(f), Math.max(1, waitMs))` — **1 ms** after Click 1 is applied (`t ≈ 70–90 ms` after press).
- `followSteps` (`clockFollowUp.ts:83–107`) runs one `settle_owed_step` per `setTimeout(() => pump(f), 0)`:
  - Pieces 0–3 (`settle: trains noted`, `settle: services`, `settle: weekend copy`, `settle: rates and departures`) finish in ~100–150 ms.
  - Piece 4 (`settle: timing`) starts at **`t ≈ 170–240 ms`**, **before Click 2 fires at `t = 300 ms`** (`tools/edit_bench.mjs:729`, `i * 300`).
- `app/` does **not** run `settle: timing` synchronously inside `handleEdit` or `standAside`; it starts asynchronously via `pump(f)`, reaches piece 4 during the 300 ms inter-click gap, and then blocks the worker for 809–889 ms inside one synchronous WASM call (`model.settle_owed_step()`) + `settleOwed(f)` (`clockFollowUp.ts:98–100`, where the `while` loop exits without yielding when `settle_owed_step()` returns `false` and runs `settleOwed(f)` before yielding).
- Why `"rows": 93–97` also appears in `behind`: when `settleOwed(f)` yields, `pump(f)` schedules `setTimeout(() => pump(f), 0)`. In Chromium's Blink worker scheduler, `kJavascriptTimerImmediate` can run before `kPostedMessage` when both are runnable after an 850 ms stall; `f.ask.board` completes immediately (or has no dirty boarding steps) and falls directly into `stateSteps` → `cs.piece = "rows"` → `buildState()` (93–97 ms).

### Why `settle: timing` itself takes 809–889 ms (in `sim/`)
In `sim/src/track/wasm/edits.rs:120–146` → `sim/src/track/world/history.rs:595,1290–1314` → `sim/src/track/world/load.rs:156–190` → `sim/src/track/timing.rs:278–426`:
1. **`TrackWorld::retime` → `own_ends` → unscoped `settle_unpaced(false)` (T-4785):**
   - Stage 5 (`4a7a1f5bc`) added 5% hysteresis (`keep_end_wait`, `timing.rs:386–388`) and same-ends `end_wait` preservation (`service/build.rs:643–646`) so small headway drifts rest.
   - However, placing a **new station** on edge 1482 changes the 3-line Tokaido trunk's run times and passing waits (`want`). Whenever `want > cur` (or `want == 0 && cur > 0`, or `cur >= want + hw`, or `cur > want * 1.05`) for any slot/run of a trunk line, `keep_end_wait` returns `false`, `own_ends` returns a non-empty `moved`, and `load.rs:171` calls **`self.settle_unpaced(false)`** — which is **unscoped** and re-settles every line on the entire Asia map (~90–120 ms natively ≈ 350–450 ms in 4c Chrome WASM per round, × up to `OWN_END_ROUNDS = 2` rounds = ~700–900 ms), plus `self.gap_and_time()` again each round.
2. **`gap_and_time` (`load.rs:181–190`) + `timing::retime` (`timing.rs:278–373`):**
   - Runs `clamp_moves` + `gap_moves` + `timing::retime` up to `GAP_ROUNDS + 1` times while `gap_pairs_changed()`.
   - Commit `f1120991b` (Dec 1, after Stage 5) added a 5th pass `tail_follow` inside `timing::retime` (`timing.rs:344–345`) alongside `lead_in`, `passing_waits`, `floor`, `following`.
3. **Whole-map `note_changes` (C4, `edits.rs:124`) + `cars_needed` + `settleOwed(f)` (`gaps_moved`):** minor (~20–30 ms in WASM).

### Why no `app/`-only timer delay was added
Delaying `later(..., waitMs)` or piece 4 by ~350 ms in `app/` would be a timing hack tuned to `edit_bench`'s 300 ms interval and would directly add +350 ms to `station: built` on every single station placement (regressing NYC `station: built` by >100%). The real fix belongs in `sim/` once `T-5414` lands.

---

## 2. Bottleneck 2: Clicks 3–4 `post: 589–941 ms` (`applied -> edited -> sent stationName`)

### Root cause: 100% downstream of Click 2's worker stall (not a `stationName` or main-thread lock bug)
- `tools/edit_bench.mjs:729` fires 4 clicks at `t = 0, 300, 600, 900 ms`.
- By design (T-4214), `mapBehind` (`app/src/map/toolWait.ts:62–66`) holds Click `N+1` in `tk.waitingClicks` while `tk.clicksOut > 0` (`tools.ts:547,602–609`, awaiting `stationClick`'s `edit(...)` → `edited`) or `editsOut() > 0` (`pending.ts:264`, awaiting `applied` with `patch`), so Click `N+1` picks against the split edge IDs created by Click `N`.
- When `patched === true`, `clock.worker.ts:707,747` sends `applied` and `edited` back-to-back in the same synchronous turn (~0.5–1 ms apart).
- **Domino sequence:**
  1. Click 1 (`t = 0 ms`) returns `applied` + `edited` at `t ≈ 85 ms`.
  2. Click 2 (`t = 300 ms`) posts immediately (`mapBehind === false`), setting `editsOut = 1, clicksOut = 1`, then stalls `queued: 903–987 ms` behind Click 1's `settle: timing` + `rows`. Its `applied` + `edited` do not reach the page until **`t ≈ 1,300 ms`**.
  3. Click 3 (`t = 600 ms`) queues in `waitingClicks` until Click 2's `applied` + `edited` arrive at `t ≈ 1,300 ms` → `post ≈ 700 ms`. When `tryClicks` pops Click 3, `stationClick` posts `addStation` and starts `nameLater`, which posts `stationName`. Because `clickRunOf` (`edit_bench.mjs:391`) filters `(e.k === 'post' && e.kind !== 'edit')`, `addStation` is omitted from the `page` array, so the log reads `applied -> edited -> sent stationName`.
  4. Click 4 (`t = 900 ms`) stays in `waitingClicks` behind Click 2 and Click 3 → `post: 589–941 ms`.
- **Conclusion:** No `app/`-side lock or `stationName` bug exists here. Cutting Click 2's `queued` stall below 100 ms automatically drops Clicks 3–4's `post` from 589–941 ms to ~15 ms.
- **`pageLong: ["808+144"]` (edge 1486):** Main-thread `takeState` + `renderer.setNetwork` + Preact signal updates when a full `state` lands mid-click-run on Asia.

---

## 3. Bottleneck 3: `network: lines` (`107–385 ms` in 4c Chrome, `62–81 ms` in Node when `w.lines = 2`) — Fixed in `app/`

### Root cause in `app/src/map/networkLines.ts`
On every 1-edge edit, even when only 2–3 lines changed (`w.lines = 2`), `buildLines` ran three full-map scans over all 221 lines on Asia:
1. **`rowsOfLine` (`networkLines.ts:1015–1020`):** Re-matched `rr.own` / `rr.back` / `rr.faded`, allocated `EntryRow[]` + `Set<number>` `taken`, and copied `key` arrays for all 221 lines on every build with no cache.
2. **`bandIn` / `rowOffsets` (`networkLines.ts:1027–1035`):** Re-scanned `l.path` + `back` and allocated fresh `tracks` / `backTracks` arrays and `{ ...l, ... }` objects for ~190/221 lines every build, also breaking `a.tracks === b.tracks` identity in `lineBands.ts:213` (`sameBandRun`).
3. **`rowSides` (`networkLines.ts:1152`):** Recomputed `sides` for all 221 lines before checking `sameRow && !touched.has(l.id)`.

### Invariant & Fix (+27/-13 lines across 3 `app/` files, 0 flags)
- **Invariant 1:** `ClockLine` (`LineRow`) objects in `s.lines` are immutable and preserved by reference identity across builds when unchanged (`workers/stateRows.ts`, same invariant as `edgesOfRow` and `stopsOfRow`). `rowsOfLine` is a pure function of `l`, and no reader mutates `LineRows` (`networkLines.ts:1029,1150,1584,1593`, `networkMarks.ts:484`).
- **Invariant 2:** `cache.edgeLines` (`network.ts:325–331`) indexes every edge in `l.planPath ?? l.path`, `l.path`, and `backPathOf(l.runRows)`, and all cache maps (`cache.lines`, `cache.lineRows`, `cache.edgeLines`, `cache.bandIn`) commit atomically at the end of `networkSteps` (`network.ts:292–346`) and clear/invalidate on `shiftNetCache`. Thus when `diff && cache.lineRows.get(l.id) === l && !touched.has(l.id)`, both `bandIn` and `rowSides` are guaranteed identical to the previous finished build's cached values.
- **Changes:**
  - `app/src/map/lineBands.ts`: exported `BandLine`.
  - `app/src/map/networkLines.ts`: added `lineRowsOfRow = new WeakMap<LineRow, LineRows | null>()` (`cachedLineRows`), reused `cache.bandIn.get(l.id)` when `diff && cache.lineRows.get(l.id) === l && !touched.has(l.id)`, and reused `c.sides` under the same guard.
  - `app/src/map/network.ts`: added `bandIn: Map<number, BandLine>` to `NetCache` / `newNetCache`, cleared in `shiftNetCache`, committed `cache.bandIn = lb.bandInSeen`.

---

## 4. Verification Results

- `npm run check --prefix trainworld/app`: **PASS** (`tsc --noEmit`, 0 errors).
- `node trainworld/checks/line-limit.mjs`: **PASS** (3 checked, none > 2,000 lines).
- `node trainworld/checks/branch-delta.mjs`: **PASS** (`decisions +9 (gross +9/-0), flags 0, case-comments 0`).
- `node trainworld/checks/t4153-net.mjs 1 12 asia`: **PASS** (11 checked builds, 1 dropped part way, 2 rows states, 1 anchor move, 0 errors; 1m44s).
- `node trainworld/checks/t4153-net.mjs 2 12 nyc`: **PASS** (20 checked builds, 4 dropped part way, 3 rows states, 3 anchor moves, 0 errors; 3m19s).
- Diff size: 3 `app/` files, +28/-14 lines (+14 net), 0 `sim/` edits, 0 `game/*.json` edits.
- Note: live `:6112` `play.mjs` / `edit_bench` runs could not be kept open or executed under this runner's command allowlist; ready for orchestrator pinned 4c Asia/NYC `edit_bench`.

---

## 5. Follow-Up Plan for `sim/` (after `T-5414` lands)

1. **Profile `TrackWorld::retime` natively on `asianita-day568` edge 1482** (reusing `notes/T-4442/clickprobe.rs`) to split the 809–889 ms `settle: timing` between `gap_and_time` (`timing::retime` + `tail_follow` + `gap_pairs_changed`) and `own_ends` (`settle_unpaced`).
2. **Scope `own_ends`'s `settle_unpaced` (T-4785, `sim/src/track/world/load.rs:171`)** to the moved lines and their shared-track cluster instead of settling all 221 lines on the map.
3. **If `tail_follow` / `gap_and_time` is a major share**, profile and cache/bound the hot pass on the trunk cluster.
4. **Re-run pinned 4c Asia `clickrun --steps`** (`edit_bench.mjs`) to verify Click 2 `queued` and Clicks 3–4 `post` both drop under 100 ms.
