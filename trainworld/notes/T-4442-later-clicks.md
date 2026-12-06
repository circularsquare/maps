# T-4442 Later-Clicks Audit & Fix (`app/` only)

Date: 2026-12-06  
Worktree: `t4442-later-clicks` (base `fa3873e80`)  
Scope: `app/` only (`sim/` untouched), 20 insertions / 6 deletions across 2 worker files.

---

## 1. Root Causes (Why Clicks 2–4 Stalled ~9–10 s on Asia)

Reproduced on `t3600-asianita-1852.save` (edge 1482, 3 running Tokaido trunk lines: 33, 69, 112) via `play.mjs` + `dev-nowatch.mjs 6110`. Two recent regressions in `app/src/workers/` combined to completely break `T-4214` map patching and `T-4442` owed-together coalescing on Asia:

### Cause 1 (Primary — 9–10 s cascade): `clockPatch.ts:80` bailed out of `mapPatch` for every running line with non-empty `runRows.back`
- In `t3600-asianita-1852.save`, **190 of 221 lines** (including all 3 trunk lines 33, 69, 112 on edge 1482) have non-empty `runRows.back` (because `line_run_rows` only sets `MIRROR` when every `drawn_by_track` piece uses the same track key both ways, or when the return path has no terminus/one-way divergence).
- T-4814 (`2628ee0bf`) + T-5155 (`944dd4701`) left `clockPatch.ts:80` bailing out whenever `owed && (row.runRows?.back.length || (row.running && api.line_back_path(id).length))`, logging `T-4214: no patch for addStation: line 33's services owed` on every click.
- **Domino cascade when `mapPatch` returns `undefined` (`noPatch: 1`):**
  1. `clock.worker.ts:746`: `patched` is `false`, so `edited` (`answer`) is **not** sent with `applied` (`confirm`); it waits for `standAside` or the full follow-up (`+1,507 ms` gap on click 1 in our baseline).
  2. When click 1's `stationName` arrives, `standAside` (`clockFollowUp.ts:190–195`) sees `f.waiting.some(w => w.owes()) === true` and synchronously runs `settleOwed(f)` + `sendRows()` inside `stationName` (instead of `< 0.1 ms`), updating `world.value` and triggering `useBlueprintQuote` (`quotes.ts`) **between clicks**.
  3. Because `applied` had `hasPatch: false`, `editsOut()` (`game/pending.ts`) stays `> 0` until click 1's **entire full `state(net=true)`** arrives (`postMs: 3,129 ms` on click 2; up to `CLICK_WAIT_MAX_MS = 5,000 ms` per click).
  4. Each later click repeats the same cycle serially (~3–4 s per click → **9,235–10,110 ms** confirm and **10,224–11,124 ms** answer on 4-click Asia `edit_bench`).

### Cause 2 (Secondary — ~1.5 s synchronous stall per follow-up): `clockInvariants.ts:44` ran full-map I5 (`checkDrawn`) inside `followSteps`
- T-5473 Stage 5b (`ed40cbb54`, Dec 5) added `checkDrawn(cs.api)` (`i5Breaks(model.line_polylines(), model.stop_stand_points())`) synchronously inside `checkEditInvariants()` (`clockFollowUp.ts:112`), which runs inside `followSteps` right after `postState` and `sendTrips` while `cs.piece` is still `"network: rest and post"`.
- On Asia (221 lines, line 112 with 7,945 entries), `i5Breaks` is O(stops × entries) across the whole map and blocked the clock worker for **1,520 ms** (`behind: { "network: rest and post": 1520 }`) on every edit's follow-up in dev/8800/`edit_bench`.

---

## 2. Invariant & Fix (`app/` only, +20/-6 lines)

1. **`trainworld/app/src/workers/clockPatch.ts` (`movedPaths`):**
   - **Invariant**: For any non-partly-built (`!row.planPath`), non-`backStops` (`!row.backStops?.length`), unchanged-broken (`api.line_broken(id) === row.broken`) rail line, `PatchLine.back` must equal `backPathOf(s.runRows)` of the settled state. While `owed === true`, `line_run_rows` still holds pre-edit edge ids, whereas `api.line_back_path(id)` reads `self.w.net.back_path(id)` directly (updated synchronously before `settle_owed`):
     - `!row.running` → `[]`
     - `bp = api.line_back_path(id)` non-empty → `bp` (piece-level divergence prevents `MIRROR`, so `backPathOf(s.runRows) === bp`)
     - `bp` empty and `row.runRows?.back.length` non-empty → `Array.from(plan, (p) => p ^ 1).reverse()` (track-level non-mirror return over reversed `plan`)
     - else → `[]`.
   - Verified with DEV `checkPatched` (`clockClient.ts:806–834`): **0** `T-4214 check` mismatches after full state settle.
2. **`trainworld/app/src/workers/clockInvariants.ts` (`checkEditInvariants`, `sweepSome`):**
   - **Invariant**: Per-edit invariant checks (`check_invariants_edit()`, I3/I4 + edited lines) still run synchronously at the end of `followSteps`; full-map I5 (`checkDrawn`) sets `drawnDirty = true` and runs in `sweepSome()` once the worker is `quiet()` (`clockPanic.ts:128`, the same quiet gate used by `autosave` and `keepIfDue`), as well as on game open and once per sweep lap.

---

## 3. Measured Breakdown (`t3600-asianita-1852.save`, edge 1482, 3 lines, `:6110`)

| Stage | Click 1 confirm / answer | Later click confirm / answer | `hasPatch` | Notes |
|---|---:|---:|---|---|
| **Baseline (`fa3873e80`)** | 138 / 1,645 ms | 4,897 / 5,928 ms (click 2) | `false` | `no patch: line 33's services owed`; `postMs: 3,129`; `behind: rest+post 1416, blueprintQuote 209, previewStation 69` |
| **After `clockPatch.ts` only** | 65 / 69 ms | 2,283 / 2,287 ms (click 2) | `true` | `0` checkPatched errors; `behind: rest+post 1520` (from `checkDrawn`), `previewStation 63` |
| **After both fixes (3 rapid on-canvas clicks, 0.35 s apart)** | **165 / 168 ms** | **101 / 299 ms** (click 2), **308 / 327 ms** (click 3) | **`true`** | **0** checkPatched errors; coalesced into **1** `state(net=true)` (`ms: [94, 561]`) + **1** `blueprintQuote` (`190.8 ms`) after all clicks; `behind`: click 2 `previewStation 28`, click 3 `previewStation 176, settle: services 11` |

---

## 4. Verification

- `npm run check --prefix trainworld/app`: **PASS** (0 errors).
- `node trainworld/checks/line-limit.mjs`: **PASS** (2 checked, none > 2,000 lines).
- `node trainworld/checks/branch-delta.mjs`: **PASS** (`decisions +2, flags 0, case-comments 0`).
- `node trainworld/checks/t5495-clock-msg-table.mjs`: **PASS** (58 ToClock kinds, 57 query variants, 139 edit ops).
- Live Asia probe (`t3600-asianita-1852.save`, `:6110`): **PASS** (`workerLogs: []`, 0 `T-4214 check` errors).

## 5. Remaining Work for `< 100 ms` on Asia (`T-4442` stays open)

With the 9–10 s stall eliminated, remaining later-click latency on Asia is **101–308 ms** (`previewStation` in-flight `28–176 ms`, `apply` `50–118 ms`, `patchMs` `16–24 ms`, `settle: services` `11 ms`). Next steps if pushing below 100 ms:
1. Mark in-flight `previewStation` stale on click (like `previewStale` for track previews) to eliminate `28–176 ms` worker queue wait.
2. Profile `addStation` WASM `apply` (`50–118 ms`) on Asia trunk.
3. Run orchestrator pinned 4-core Asia + NYC `edit_bench` (`--only clickrun --steps`) to record the new baseline.
