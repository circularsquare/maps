# T-4451 Prep — A2–A5 Fast Answers (Delete line, Passageway, Construct, New line)

Read-only diagnosis and implementation plan after `T-4442` Stage 6 (scoped `settle`/`own_ends` + dead `total_and_built_cost` cut), `T-4442` Priority 1 (`touchedRows` via `edgeSetsOf`/`nodeSetsOf` + `begin` `isBus` reuse), and `T-5442` Stage 0 (Construct extra `blueprintQuote` cut).

## 1. Current Status of A2–A5 (What Already Landed vs Still Whole-State)

All four stages still wait for the full follow-up (`buildState` + `network` + `postState` + `sendTrips`) before sending `edited` to the page, because `clock.worker.ts:746` gates fast answers on:

```ts
const patched = !!patch && !!msg.click && !(charge > 0) && !early && !renamed && !stops;
```

| Stage | Op(s) | Already incremental / done | Still blocking < 0.1 s answer |
|---|---|---|---|
| **A2a** Delete line | `removeLine` | `clockWord.ts:44` already hides rail line strokes at `applied`; `remove_line` (`wasm/lines.rs:994`) commit's settle is scoped (Stage 6). | `LineInspector.tsx:672` & `BusInspector.tsx:403,414` do not send `"click"`; `clockPatch.ts:94` refuses any gone line (`"line ${id} gone"`), so even `remove.ts:221` (bus delete tool, which sends `"click"`) gets `patch = undefined`. |
| **A2b** Breaking delete (patches while `api.owes()`) | `removeEdge`, `removeStation`, `removePieces` | `run_answered` -> `commit_local` + 5-piece `settle_owed_step` (`T-4442`), `touchedRows` incremental (`Priority 1`). | `clockPatch.ts:80` refuses `mapPatch` whenever `api.owes()` is true and any noted line flips `broken`, has `row.planPath`, or has `row.backStops?.length` (`"line ${id}'s services owed"`). A breaking delete therefore waits for all 5 settle pieces + full state + trips. |
| **A3** Passageway | `separate` | `mapPatch(a)` already succeeds (touches only stations/complex names, zero lines, `charge === 0`); `links.ts:31` `linkGuess` already updates UI links optimistically. | `game/links.ts:237` sends `edit({ op: "separate", ... })` without `"click"`. |
| **A4** Construct | `constructAll`, `construct`, `constructLine`, `constructMoveGroup` | `T-5442` removed speculative pre-click `blueprintQuote` (`lineActions.ts:210-225`) and empty-blueprint ground wait (`clockGround.ts`). `run_charged` (`wasm/links.rs:194`) stays refused when short of cash for track + trains. | 1) No caller sends `"click"`. 2) `clock.worker.ts:746` blocks all paid edits (`!(charge > 0)`) because `clockClient.ts:1287-1288` computes `chargeShares` off `world.value` (and `earlyShares` is a single slot, clobbered by two paid edits in a row). 3) `clockPatch.ts:95-96` refuses `mapPatch` when Construct makes a blueprint line start running (`ok`/`running` flip) or finish its `planPath`. 4) `clockWordPieces.ts:30,47` runs two whole-map `api.edges_info()` calls on every Construct. |
| **A5** New line | `addLine`, `copyLine` (and `addBusLine`/`addFerryLine`) | Empty `addLine` (`stops: []`) is `nameOnly` (`clockDemand.ts:393`) and answers after `sendRows()` (`clock.worker.ts:740`); `copyLine` has `rowsFirst: true` (`editTraits.ts:114`). | 1) **Rust multi-commit**: `clockEdits.ts:351-380` (`addLine`) runs 3–4 separate `TrackApi` commits (`set_line_with_trains`, optional `set_line_fast`, `set_auto_headway`/`set_line_row_headways`, `set_line_weekend_share`) + whole-map `hsrShare` (`:45-57`); `copyLine` (`:392-430`) runs 4 commits (`copy_line`, `set_line_badge`, headways, weekend share). 2) **TS patch**: `addLine` with stops (`lineActions.ts:102`) sends no `"click"`, `clockPatch.ts:79` refuses `"line ${id} new"`, and `lineActions.ts:113` reads `world.peek()` for `fast`. |

---

## 2. Clean Work Split: Pure-TS Cuts vs Rust `sim/src/track/` Cut

### Group 1 — Pure-TS Cuts (Zero overlap with `sim/src/track/`, can run anytime)

#### Cut TS-1: A3 Passageway + A2a Delete line + A2b Patches while `api.owes()`
1. **A3 (`separate`):**
   - `trainworld/app/src/game/links.ts:237`: pass `"click"` to `edit({ op: "separate", a: sa.num, b: sb.num, apart }, false, false, "click")`.
2. **A2a (`removeLine`):**
   - `trainworld/app/src/workers/protocolState.ts:678`: add `goneLines?: number[]` to `MapPatch`.
   - `trainworld/app/src/workers/clockPatch.ts:68-103`: in `movedPaths`, collect noted lines missing from `info` into `goneLines` instead of returning `"line ${id} gone"`; include `goneLines` in `MapPatch` when non-empty.
   - `trainworld/app/src/workers/clockClient.ts:767, 775-834`: include `p.goneLines?.length` in `takePatch`'s no-op guard, filter `goneLines` out of `base.lines` in `layPatch`, and assert deleted lines are absent from `st.lines` in `checkPatched`.
   - `trainworld/app/src/ui/inspector/LineInspector.tsx:672` and `trainworld/app/src/ui/inspector/BusInspector.tsx:403, 414`: pass `"click"` to `edit({ op: "removeLine", line: l.num }, false, false, "click")`.
3. **A2b (Breaking delete + owed-service patches):**
   - `trainworld/app/src/workers/protocolState.ts:679`: add optional `broken?: true` to `PatchLine`.
   - `trainworld/app/src/workers/clockPatch.ts:76-101`: when `owed` is true:
     - If `!row.broken && api.line_broken(id)` (delete just broke the line): emit `{ id, path: [...api.line_path(id)], broken: true }` without settling.
     - If `row.broken && !api.line_broken(id)` (mended) or `row.planPath` or `row.backStops?.length`: signal caller (`clock.worker.ts:703`) to run `settleOwedNow()` first, then re-run `mapPatch(a)` with `api.owes() === false` (and mark `trips = true` if `settleOwedNow()` moved services so `later()` still sends trips).
   - `trainworld/app/src/workers/clockClient.ts:779-785, 809-831`: in `layPatch`, when `q.broken` is true, set `broken: true, ok: false, running: false, path: q.path, planPath: undefined, runRows: undefined`; mirror in `checkPatched`.

#### Cut TS-2: A4 Construct answered at patch (keeps `run_charged` refusal short of cash)
1. **Patching line state transitions (`ok`/`running`/`planPath`):**
   - `trainworld/app/src/workers/protocolState.ts:679`: extend `PatchLine` with optional `ok?: boolean; running?: boolean; clearPlan?: true`.
   - `trainworld/app/src/workers/clockPatch.ts:95-96`: when `ok`/`running` flips or `part !== !!row.planPath` (e.g. Construct completes a blueprint line), emit the updated `ok`, `running`, `path`, `planPath` / `clearPlan`, `back` on `PatchLine` instead of refusing `"starts or stops running"` / `"'s plan"` (keep refusing if stops changed or if a bus/BRT line's `built`/`brt` changed, which falls back cleanly to full state so bus `chargeShares` stays exact).
   - `trainworld/app/src/workers/clockClient.ts:779-785, 811, 828-831`: apply `ok`/`running`/`clearPlan` in `layPatch` and verify in `checkPatched`.
2. **Paid-edit `chargeShares` from patched world (handles two paid edits in a row):**
   - `trainworld/app/src/workers/clock.worker.ts:746`: allow paid `"click"` edits to answer at `patched` (`const patched = !!patch && !!msg.click && !early && !renamed && !stops;`) — except when Construct built a bus/BRT route (where `mapPatch` falls back or `busBuilt` triggers state wait).
   - `trainworld/app/src/workers/clockClient.ts:771, 921, 966-968, 1271-1290`: on `applied` when `laid`, capture `prevClick = clickWorld()` before `layPatch` and store `patchWorlds.set(msg.seq, { before: prevClick, after: clickWorld()! })` (pruned when `edited` arrives). On `edited` with `msg.ok && msg.charge > 0`: if `patchWorlds.has(msg.seq)`, compute `chargeShares(pw.before, pw.after, msg.line, msg.paid)` immediately and post `chargeShares`; also change `earlyShares` from a single slot to a queue (`Array`) so two early paid edits in a row never overwrite each other.
3. **Callers + `pieceWord` bonus cut:**
   - Send `"click"` from `lineActions.ts:215` (`constructAll`), `LineInspector.tsx:612` (`constructLine`), `BusInspector.tsx:359, 400` (`constructLine`), `StationInspector.tsx:274` (`construct`), `MovePlanActions.tsx:13` (`constructMoveGroup`).
   - `trainworld/app/src/workers/clockWordPieces.ts:26-68`: replace whole-map `api.edges_info()` before/after on Construct with `api.edges_info_of(touchedEdgeIds)` (using `api.peek_touched()` after apply, and reading pre-apply state from `posted.edges` instead of cloning whole `edges_info()` before apply).

#### Cut TS-3: A5-TS New line patch + `"click"` (can land before or after A5-Rust)
- `trainworld/app/src/workers/protocolState.ts:678`: add `newLines?: ClockLine[]` to `MapPatch`.
- `trainworld/app/src/workers/stateRows.ts`: expose a single-line builder (reusing `readHeavy` + `lineRow` logic) for `movedPaths` when `!row` (new line).
- `trainworld/app/src/workers/clockPatch.ts:79`: instead of returning `"line ${id} new"`, emit the new `ClockLine` in `patch.newLines`.
- `trainworld/app/src/workers/clockClient.ts:767, 775-834`: merge `p.newLines` into `base.lines` via `patchRows` in `layPatch`, verify in `checkPatched`.
- `trainworld/app/src/game/lineActions.ts:102-116`: send `addLine` with `"click"` and read `fast` from `clickWorld()?.lineStats[String(line)]?.fast` (fallback `world.peek()`).

---

### Group 2 — Rust `sim/src/track/` Cut (Must wait for Track-core single writer)

#### Cut RS-1: A5-Rust Single-commit `addLine` & `copyLine` (eliminates 3–4 commits -> 1 commit)
- `trainworld/sim/src/track/wasm/lines.rs`:
  - Add `add_line_configured` (or extend `set_line_with_trains` / helper): builds `LineData` with `auto_fast` (computed in Rust from `d.path` edge kinds — eliminates TS `hsrShare`'s whole-map `edges_info()` + `hsr_edges()`), `headways` (`auto` / `x.auto`), and `weekend.share` in **one** `run_line_or_offer` commit (one undo step, one `services_after`). If `headways` fails with `NotEnoughMoney`, retry once with default counts (`NEW_LINE.train.trains`) to preserve the exact T-3543/T-3588 cash fallback.
  - Extend `copy_line` (or add `copy_line_configured`): sets `symbol`, `headways`, and `weekend.share` on `LineData` before the single `self.run` commit (4 commits -> 1 commit).
- `trainworld/app/src/workers/clockEdits.ts:45-57, 351-430`: call the single-commit WASM entrypoints for `addLine` and `copyLine`; remove dead `hsrShare` helper if unused (check `withAutoFast` at `:76-94`, which still uses `hsrShare` for `setStops`/`insertStop`, so keep `hsrShare` or switch it to `edges_info_of`).
- *(Note: `addBusLine`/`addFerryLine` in `clockEdits.ts:319-344` can follow the same pattern if `sim/src/track/wasm/buses.rs` is open, or stay separate since they are not in T-4267 A5.)*

---

## 3. File Cap Check (2,000-Line Limit) & Estimated Delta

All target files are well under the 2,000-line cap (note: `sim/src/track/wasm/crossovers.rs` is 2,842 lines and is **not** touched by any cut):

| Cut | Files | Current lines | Headroom | Est. net lines | Est. branch delta |
|---|---|---:|---:|---:|---:|
| **TS-1** (A3 + A2a + A2b) | `protocolState.ts`, `clockPatch.ts`, `clock.worker.ts`, `clockClient.ts`, `links.ts`, `LineInspector.tsx`, `BusInspector.tsx` | 930 / 143 / 1,133 / 1,570 / 290 / 1,094 / 572 | 430–1,857 | +35 to +50 | +5 to +8 decisions, 0 flags |
| **TS-2** (A4 Construct) | `protocolState.ts`, `clockPatch.ts`, `clock.worker.ts`, `clockClient.ts`, `clockWordPieces.ts`, `lineActions.ts`, `LineInspector.tsx`, `BusInspector.tsx`, `StationInspector.tsx`, `MovePlanActions.tsx` | 930 / 143 / 1,133 / 1,570 / 68 / 225 / 1,094 / 572 / ~400 / ~30 | 430–1,932 | +50 to +75 | +6 to +10 decisions, 0 flags |
| **TS-3** (A5-TS New line patch) | `protocolState.ts`, `stateRows.ts`, `clockPatch.ts`, `clockClient.ts`, `lineActions.ts` | 930 / 1,057 / 143 / 1,570 / 225 | 430–1,857 | +45 to +65 | +3 to +5 decisions, 0 flags |
| **RS-1** (A5-Rust 1-commit) | `sim/src/track/wasm/lines.rs`, `app/src/workers/clockEdits.ts` | 1,611 / 843 | 389 / 1,157 | +30 to +50 Rust, -25 TS | +3 to +5 decisions, 0 flags |

---

## 4. Verification Plan

1. **Typecheck & static checks:** `npm run check --prefix trainworld/app`, `node trainworld/checks/line-limit.mjs`.
2. **Rust tests (RS-1 only):** `python trainworld/tools/agent_cargo.py test` + `wasm`; add Rust tests verifying 1-commit `add_line_configured` and `copy_line_configured` match multi-call output to the bit (including `NotEnoughMoney` headway fallback and 1-step undo).
3. **Browser `?patch=check` parity:** run Delete line, Breaking delete (while owed), Passageway `separate`, Construct (`constructAll`, `constructLine`, insufficient cash refusal, two paid constructs in a row), and New line (empty + on track + Copy line) — verify zero `checkPatched` and zero `T-4284 check` (`chargeShares`) console errors.
4. **Benchmarks:** `edit_bench` on NYC (full, including `construct blueprints` from `T-5442`) and Asia (`asianita-day568`), targeting `< 100 ms` answer for A2–A5.

---

## What Could Go Wrong & Undo Cost

1. **A2b `settleOwedNow()` ordering in `clock.worker.ts`:** `clock.worker.ts:654-655` drains `take_trains_bought()` and `take_service_moved()` *before* `mapPatch(a)` at `:703`. If `mapPatch` triggers `settleOwedNow()` for a mended / partly-built / return-run line, `settleOwed()` already books trains and forgets drawn lines, **but** `trips` (`:721`) was computed from the pre-`mapPatch` `moved` flag — if `settleOwedNow()` moved services, `trips` must be OR'd with that result or the follow-up would skip `sendTrips`.
2. **A4 `chargeShares` drift on Bus/BRT Construct or `lineShares`:** `regionMoney.ts:86-94` reads `after.lineStats[l.id]?.bus?.built` / `brt` and `:126` reads `lineShares.peek().get(line)?.run` (which lags until `moneyWorld` updates at `state`). For Construct involving a bus/BRT route, `mapPatch` must either patch bus `built`/`brt` or fall back to full state; for rail `constructLine`, `lineShares` is empty for a previously-blueprint line so `trains` falls back to `build` shares (which matches track region shares, but must be checked with `?patch=check` against post-state `chargeShares`).
3. **A4 two paid edits in a row & `patchWorlds` leak:** If a paid edit's `applied` lays a patch (`patchWorlds.set(seq, ...)`) and the worker later fails or drops the edit, `patchWorlds` must be cleared on `failAnswer` / reconnect / `edited` so `WorldView` references are never leaked.
4. **A3 rapid back-to-back `separate` clicks:** `removeJoin` (`links.ts:216`) reads `world.peek()?.save.apart`, which is not updated by `MapPatch`. Clicking two adjacent passages in the same complex within ~150 ms before `state` arrives could re-send an already-separated pair (harmless in Rust since `separate` deduplicates `net.is_apart`, returning noop/1, but the second toast could be skipped).
5. **A5-TS `newLines` completeness for `checkPatched`:** `ClockLine` has ~40 fields; if `newLines` builds a partial row, `checkPatched` or `toWorld` will flag mismatches. Reusing `stateRows.ts`'s real `readHeavy` + `lineRow` path avoids field drift.
6. **A5-Rust `NotEnoughMoney` fallback:** `addLine` on constructed track with a tight cash balance could succeed on `set_line_with_trains` (default counts) when `headways` is refused. The single-commit Rust helper must preserve that fallback rather than refusing the whole `addLine`.
7. **Undo cost:** **Low** for every cut. TS-1, TS-2, TS-3 are pure-TS protocol/worker/caller changes with zero save-format or Rust impact (each revertible independently in one commit). RS-1 adds optional single-commit WASM helpers while keeping existing methods intact until callers switch, so rollback is a trivial 2-file revert + WASM rebuild.
