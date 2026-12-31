1.
VERDICT: simplest
rule: opening a game that fails returns you to the start menu with its reason, and starting a new game opens a fresh game with your chosen mode, city and side; exceptions: none.
- No second model or old-save fallback is kept; dead `ToClock.newGame`, `saveSlot` `"open"`, `setNewGame`, `clearLedgers`, `intoNewSlot`'s `writeNow`, `init`'s unreachable real-network fallback, and the 5 duplicated `openFailed` blocks are deleted in this landing.
- **Refutations of [code-health-2026-12-31-workers.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-31-workers.md) verified against master:**
  - `import` is actively sent with single quotes by [lib.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L127) (`importSave`, used by 8 checks + `checks/lib/play.mjs`), [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L596), and [fps_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/fps_bench.mjs#L365); a newer account copy also reloads in place via `loadGame` at [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L458).
  - Recovery (`rebuildModel`, [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L291-L338)) calls `replaceModel` -> `openNetwork` -> `reopened` -> `restart`, never `openSave` or `newGame`, and must keep the game's `cs` fields.
  - The holiday table lives on `TrackApi.boarding.holidays` ([boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L525)). `open_save` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L248-L290)) replaces `self.w` without touching `self.boarding`, and `Boarding::clear` ([boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L648-L659)) leaves `self.holidays` intact. Only `replaceModel` creates a new `TrackApi`, and it clears `cs.holidaysSent` ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L238)).
- **Hardest check (dropped resets on a second open):** None of the ~30 dropped resets is needed on a second open. Both in-worker second opens (`openOnAccount` at [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L458) and `import` at [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L534)) call `loadGame` -> `openSave`, from which the plan drops nothing. Every dropped reset is in `newGame`/`setNewGame` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L454-L509)), which after deleting `ToClock.newGame` and `init`'s unreachable real-network fallback (`msg.game.real` only comes from [StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L236) or `pending.kind === "new"` at [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L323-L325), both setting `msg.newSlot`; `?new=1` at [StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L51) has no `real`) only ever runs once in `init` on fresh initial values ([clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L313-L396), [ledgerStore.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/ledgerStore.ts#L31-L36), [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L108), [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L225), [inactiveCities.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/inactiveCities.ts#L11-L13)).

2. edit time ok
- No edit, preview, or loop path is touched; only startup, `newGame`, `failOpen`, `manageSlot`, and `whole` change.

3. derived state: none
- Adds no cache, table, or copy; existing `cs.rowsSent` and `cs.holidaysSent` stay single-owner and accurate.

4. visible: as asked; controls: none new
- Start-menu failure notices, card text, and console lines stay unchanged; no strings, changelog, or controls added.

5. limits: ok
- No fixed speed/memory stop rule, no penalty/rule/test limit removed, and no track rule rows changed.

6. gaps: master's result for the existing game check `t3395-saves.mjs` is missing from the plan ([T-8542-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8542-plan.md#L141) says "Master's result today is not known to me").
- **Readers & callers:** Verified all readers of `ToClock.newGame`, `newGame()`, `setNewGame`, `clearLedgers`, `saveSlot` `"open"`, `intoNewSlot`'s `writeNow`, `failInPlace`, `openFailReason`, and `cs.trackVersion`; all match the plan.
- **Commands & budget:** Every Done command is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210) (`ts_test_form`), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L305) (`checks_scripts()`), and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L495), and `--change refactor` is valid in [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L18). Running one save check (`t3395-saves.mjs`) near save-opening changes fits [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119-L124).
- **Small implementation note:** In `init`'s outer catch ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L418-L426)), keep `letGoSlot()` on the non-`StorageReadError` (`failed`) branch when routing `StorageReadError` to `failOpen`.

## Goals
- No goal id in `T-8542`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L424)).
- goals: none further away (checked all sections of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58)).

CHECK: PASS WITH FIXES
