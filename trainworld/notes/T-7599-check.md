1. VERDICT: simplest
   - [T-7599-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7599-plan.md#L35-L42) adopts the simpler rule from [T-7599-check-first.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7599-check-first.md#L1-L6): any track-model memory failure stops at once and asks for a reload, with no 2 GB threshold and no per-session counter. No old system is kept beside it.
   - rule: When the train simulation runs out of memory, it stops at once and asks you to reload the page from your last autosave; exceptions: none.

VERDICT: simplest

2. edit time ok
   - Recording a null return in [heap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/heap.rs#L131-L148) is one null check per allocation (same as [demand/wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/wasm.rs#L44-L69)), with no scans, loops, or extra per-edit work.

3. derived state: `FAILED_ALLOC` in [heap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/heap.rs#L131-L148) (set when `alloc`/`alloc_zeroed`/`realloc` returns null; cleared in the panic hook in [track/wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L299-L304) and in `newModel()` / `TrackApi::new()`, [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L188-L207)).
   - Necessary because `rust_oom` aborts with bare `unreachable` without running the panic hook or allocating, so a static atomic is the simplest way to distinguish OOM from other traps.

4. visible: as asked
   - Reuses the existing `ModelStopped` banner ([ModelStopped.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ModelStopped.tsx#L8-L16)) and existing `isMemoryFailure` match on `"out of memory"` ([loadText.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loadText.ts#L18)); no new player text.

5. limits: ok
   - No stop rule uses a fixed speed or memory number (the 2 GB cutoff is removed), and no penalty, rule, refusal, or track-rule row is added or loosened.

6. gaps:
   - **Master's `t1007-panic.mjs` result is still a placeholder:** [T-7599-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7599-plan.md#L58) says "Master's result of `node trainworld/checks/t1007-panic.mjs` first, written here." Fill in master's actual result before launching the worker.
   - **Minor proof-list omission:** [T-7599-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7599-plan.md#L61) omits `npm run test:ts --prefix trainworld/app src/workers/clockPanic.test.ts` (and `agent_cargo.py wasm` before typecheck/game check) from the done line, even though line 59 names `clockPanic.test.ts`.
   - **Verified clean:** All other points from [T-7599-check-first.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7599-check-first.md#L19-L25) are in (`panicWhy` non-destructive read, clear in panic hook + `newModel()`, OOM stop before `if (preview)` in [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L335), full production file list, `App logic` budget row, `gates.mjs --change fix` done command). `clockClient.ts` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1641)) derives its `debugPanic` union from [protocolEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L516), `cs.freezeMemory` ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L284)) already exposes WASM memory bytes for `M MB held`, `sim/src/heap.rs` stays safe alongside [demand/wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/wasm.rs#L31-L69) when `failed_alloc()` is exported only from `track/wasm.rs`, and all worker commands are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L208-L212) and lines 294–306.

## Goals

- No goal tag on `T-7599` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L225).
- goals: none further away

CHECK: PASS WITH FIXES
