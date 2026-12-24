VERDICT: simplest

1. Reuses the existing `changes` triplet pipeline (`clockSaveOpen.ts` -> `clockMain.ts` -> `ToolNotes.tsx`) with one new kind (`6`) and no Rust or save-format changes, and keeps no old system beside a new one.
   - rule: Opening a v0.5 beta save from before v0.5.0.3 (save levels 42–93) that has stopped lines shows the save update card once with those lines and how to fix them; exceptions: saves with no stopped lines show no card (keep — avoids an empty modal); new games from a real network (`fresh`) and saves at level 94+ show no card (keep — level 94+ includes current saves where player-broken lines should not trigger a beta notice); closing without saving shows the card again (keep — saving bumps the level to current, avoiding extra save state).
   - Evidence: [cloud.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/cloud.ts#L38), [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L401), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L810-L844), [ToolNotes.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L269-L312).

2. edit time ok
   - Every change runs once on save open (`openSave` -> `restart` -> `ToolNotes` effect), scanning `lines_info()` only for save levels 42–93; no edit, trial, or preview path is touched.
   - Evidence: [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L401), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L840-L844).

3. derived state: none
   - `changes` is built once in `restart()` and cleared immediately on display in [ToolNotes.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L300). `STORED_JOINS_LEVEL = 94` mirrors the frozen historical constant in [save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L467) (like `LEGACY_04_LEVEL = 41`) and never changes after edits.

4. visible: The card drops the task's load-time mending and instead shows new lead text (`toolNotes.changesBetaLead`) telling the player to remove and re-add each line's last stop (paying for crossovers) or reopen the v0.4 save, and omits level-110 copies like Anita's.
   - Already gated on the plan's `Ask Anita:` in [T-7570-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7570-plan.md#L104) before building.

5. limits: ok
   - No fixed speed or memory stop rule, no removed penalty/limit/refusal, and no track rule rows added or rewritten.

6. gaps: Missing `node trainworld/checks/i18n.mjs --no-scan` in Verification, and shortened paths for the three test saves.
   - **Callers & readers verified:** `restart()` has 4 callers ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1111), [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L288), [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L401), [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L465)), all compatible with adding `"earlyBeta"`. `loadChanges` readers ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1007), [ToolNotes.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L293-L312), [lib.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L138-L148)) all handle kind 6 and its Close button without hanging. `LINE_COL.broken === 1` reflects `check_line` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L310), [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L555-L566)), so 0-train lines and blueprint-waiting lines are excluded.
   - **Master claims & commands verified:** `STORED_JOINS_LEVEL = 94` ([save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L467)), beta share exclusion ([release.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/release.ts#L44)), `unmended` retry ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L367-L372)), changelog area `track` ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)), and all planned commands (`npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`, `tools/changelog.py add`, and `node trainworld/checks/i18n.mjs --no-scan`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L65-L91). One game run fits the App logic budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L186)).
   - **Fixes to add before launch:**
     1. Add `node trainworld/checks/i18n.mjs --no-scan` to Verification (since [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs) does not run `i18n.mjs`, while adding a key to `en.json` and `context.json` requires it per [localization.md](file:///C:/Users/anita/projects/maps/trainworld/docs/localization.md#L202)).
     2. Give the full repo-relative paths for the three Verification saves: `artifacts/trainworld/scratch/t7570/cv05.track`, `artifacts/trainworld/scratch/orchestrator/orch15/asahi/her-1354.save`, and `artifacts/trainworld/held-saves/saves/trainsworld-game-day-324.save`.

## Goals

- No goal tag on `T-7570` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L701).
- goals: none further away (checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md); Track 1–9, Lines 1–4, Performance 2–3, Demand 1–6 are untouched, and Saves 1 is not made worse).

CHECK: PASS WITH FIXES
