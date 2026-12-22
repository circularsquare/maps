# T-7394 plan: close as won't-do (or smaller lag-apply fold)

**Differs from task description (9c):** T-7394 asks to fold `holdAtConflicts` and `holdOnSingles` into one `reserve()` helper (finding 5 of [code-health-2026-12-13-drawing.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-13-drawing.md#L98-L113)). Reading master's [trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1251-L1566) confirms Neon's 12-13 check ([code-health-2026-12-13-drawing.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-13-drawing.md#L197)): **the two holds diverge at every step of the reservation loop**, so one shared `reserve()` would be longer and harder to read than two loops. **Recommendation: close T-7394 as won't-do** and fold the 4-line lag-apply only when next touching `trainGuard.ts`. If a landing is still wanted, the smaller fold below is the only clean share.

**Goals (9b):** None further away. Display-only refactor; no refusal, rollback or rule change.

## 1. Simplest model and invariant
- **Why one `reserve()` helper is worse than two loops:**
  1. **Registration:** `holdAtConflicts` stores `(c, route, sx)` and recomputes `span(c, sx)` per pass; `holdOnSingles` precomputes `(c, way, A, B, on)` once with `SINGLE_AFTER_S` clearing and short passing-loop lookahead.
  2. **Passes:** `holdAtConflicts` runs up to 3 passes with cross-conflict `mustWait` (holding a train short of an earlier conflict if blocked ahead) and an `over` priority set; `holdOnSingles` is single-pass.
  3. **Sort order:** `holdAtConflicts` sorts by `(tram, over, A, regIdx)`; `holdOnSingles` sorts by `(singleWaitFrom ?? A, candIdx)` for FIFO fairness.
  4. **Conflict push (`go`):** `holdAtConflicts` has asymmetric train-vs-tram priority, no-slip-in for train-vs-train (`gB > go` only), self-skip (`gc === c`), and 8 rounds; `holdOnSingles` enforces same-way non-passing (`sameEnd = max(go + occ, gB + 1)`), symmetric opposite-way interval overlap with `SINGLE_AFTER_S = 5 s` on both ends, no self-skip, and `max(8, grants/4 + 1)` rounds.
  5. **Release valve:** `holdAtConflicts` lets trains through at `CONFLICT_WAIT_MAX` (still pushing a grant, logging to `this.log`, capping only at `LAG_MAX` via `capLag`); `holdOnSingles` drops at `LAG_MAX` *before* pushing a grant (T-3264 fix #6) and increments `singleLetOn`.
  6. **Post-grant state:** `holdAtConflicts` tracks `waitRes`/`waitFrom`/`endWait`/`conflictHeld`/`conflictWaitMax`/`mustWait` (never setting `gapped`); `holdOnSingles` tracks `singleHeld`/`singleWait`/`singleWaitRes`/`singleWaitFrom` and sets `gapped[i] = 1`.
  - Finding 5 also called `update` a third copy, but `update` (`:979-994`) inverts a spatial cap `sNew[c]` via `timeAt` and sets `prevS[i]` (never updating `tauOf[c]`/`cs[c]`), and `clampHolds`/`steady` clamp visibility boundaries.
- **Simplest model:** Keep `holdAtConflicts` and `holdOnSingles` separate. Only the 4-line lag-apply (`lag[i]`, `tauOf[c]`, `cs[c]`) is genuinely repeated (3 sites: `holdAtConflicts` twice, `holdOnSingles` once), saving ~6 lines net — too small to meet T-7394's Goal on its own.
- **Invariant (if smaller fold is built):** For identical inputs, `TrainGuard.lag` and all wait/drop counters (`conflictHeld`, `conflictLetThrough`, `singleHeld`, `singleLetOn`, `droppedCount`) are bit-identical before and after.
- **Track rules:** 0 rows added, 0 rows removed (`trainGuard.ts` is display-only in `docs/ui-map.md`, not `docs/track-rules.md`).

## 2. Places that change (only if the smaller fold is built)
- [trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts):
  - New private method `applyHoldLag` on `TrainGuard`: applies an `extra` lag increment (optionally through `capLag`, optionally setting `gapped[i] = 1`), recomputes `tauOf[c]` and `cs[c]` via `profileS`, and returns the lag delta (`newLag - oldLag`) so callers update `changed` and `moved` identically.
  - `holdAtConflicts`: replace both inline lag-apply blocks (`mustWait` back-hold and main wait hold) with `applyHoldLag`.
  - `holdOnSingles`: replace the inline lag-apply block with `applyHoldLag`.
- New `trainworld/app/src/map/trainGuard.test.ts`: small TS unit test proving `holdAtConflicts` (train-vs-train crossing wait, tram yields to train, `mustWait` chaining) and `holdOnSingles` (opposite-way hold with `SINGLE_AFTER_S`, FIFO `singleWaitFrom`, `gapped` set, `LAG_MAX` drop skips grant) keep exact lags and counters.

## 3. Readers, from a search
`holdAtConflicts` and `holdOnSingles` are private; their sole owner and caller is `TrainGuard.update`.

- `holdAtConflicts` / `holdOnSingles`:
  - `trainworld/app/src/map/trainGuard.ts:871` (`holdOnSingles` call in `update`)
  - `trainworld/app/src/map/trainGuard.ts:873` (`holdAtConflicts` call in `update`)
  - `trainworld/app/src/map/trainGuard.ts:1251` (`holdAtConflicts` definition)
  - `trainworld/app/src/map/trainGuard.ts:1458` (`holdOnSingles` definition)
- `TrainGuard` / `.guard.` callers (unchanged public surface):
  - `trainworld/app/src/map/renderer.ts:33,108,722,723,724`
  - `trainworld/app/src/map/rendererDraw.ts:1003,1147,1148,1149,1150`
  - `trainworld/app/src/map/rendererTrains.ts:75,78,84`
  - `trainworld/app/src/main.ts:1057`
  - `trainworld/app/src/ui/inspector/Speedometer.tsx:14,58`
  - `trainworld/app/src/map/trainCull.ts:8` (`LAG_DROPPED`)
  - `trainworld/app/src/map/trainFollow.ts:11` (`LAG_DROPPED`)

## Deletes
None (closing T-7394 deletes nothing; the smaller fold replaces 3 inline 4-line blocks inside private methods with one private helper and leaves no fallback or old path).

## What the player will see
Nothing. Which trains wait, for whom, and how long does not change. No new player text and no changelog item.

## Not asked for
None.

## Edit time and derived state
- **Edit time ok:** `trainGuard.ts` runs per rendered frame, not per edit, and the smaller fold adds no loops, scans or allocations.
- **Derived state: none.**

## Production files
*(None if T-7394 is closed. For the smaller fold:)*
- `trainworld/app/src/map/trainGuard.ts#holdAtConflicts#holdOnSingles#applyHoldLag` (new helper `applyHoldLag`)
- `trainworld/app/src/map/trainGuard.test.ts#*` (new)

## Done command, tests, fixture and budget
- **Existing coverage gap:** There are **no unit tests** for `TrainGuard` on master (`checks/t3264-single-guard.mjs` is gone; no `trainGuard.test.ts` exists). [t3264-overlaps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3264-overlaps.mjs) (`master: -` in [INDEX.md](file:///C:/Users/anita/projects/maps/trainworld/checks/INDEX.md#L214), not in smoke) exercises `holdOnSingles` on its `single` layout, and NYC junction moves with 25% + 5 event slack, so it would miss subtle wait-time, tram-priority, `mustWait`, or `CONFLICT_WAIT_MAX` regressions; [t1965-follow.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t1965-follow.mjs) only exercises same-track following.
- **Fixture:** Minimal synthetic 2-line `NetworkBuffers` constructed in `trainGuard.test.ts` (one flat crossing + one 2-way single-track stretch, matching the unit-test style of [linePlace.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/linePlace.test.ts)); if a case doesn't reproduce in 2 runs, stop and report the shape needed.
- **Done commands (smaller fold; all allowed by `worker_allowlist.py:208`):**
  - `npm run check --prefix trainworld/app`
  - `npm run test:ts --prefix trainworld/app src/map/trainGuard.test.ts`
  - `node trainworld/checks/gates.mjs --change refactor`
- **Stop rule:** Any assertion failure in `trainGuard.test.ts` or any `tsc --noEmit` error stops the landing.
- **Budget:** App logic (typecheck + 1 fast unit test; no WASM build, no benchmarks).

## Estimate and builder
- **Close T-7394:** 0 min.
- **Smaller fold + unit test:** **25–35 min**, Gemini Neon (comparable to `ch-drawing` refactor `87a746f45`, +155/-303 lines in ~25 min, [launches.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/launches.jsonl#L1015) / [landings.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/landings.jsonl#L763)).

VERDICT: simplest
