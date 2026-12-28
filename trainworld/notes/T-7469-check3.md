**Model & simplicity:** Storing `SaveHeader.running` and calling `TrackApi::load_changes(ran)` for every save is the simplest model — simpler than the plan now that T-7493 moved the comparison into Rust and created [ranInV04.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/ranInV04.ts).

**Corrections against master (file & function):**
- `workers/loadStopped.ts`, `loadStopped.test.ts` (deleted by T-7493): remove from plan. [ranInV04.ts#ranInV04](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/ranInV04.ts#L6-L21) and [saves.rs#load_changes](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L440-L469) already exist; [ranInV04.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/ranInV04.test.ts) needs no edits.
- [clockMain.ts#restart](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L855-L892): on master, Community views (`saves.loadingInto === ""`) DO show `changes` (only `skipLegacy` checks `loadingInto === ""`). Pass `ran?: number[]` and compute `changes = ran ? [...cs.api!.load_changes(Uint32Array.from(ran))] : []`; `fresh`/new/`rebuilt`/`sideSwitched` pass `undefined`.
- [clockPanic.ts#loadedLineIds](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L53-L61)→`savedLines`, `Kept` (L45): record `ids.size` when `info[i + LINE_COL.built] === 1` (not `LINE_COL.running`), matching [saves.rs#load_changes](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L445) for inactive cities.
- [sharedSave.ts#FIELDS](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/sharedSave.ts#L55-L76) (per [T-7469-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7469-check.md#L19)): validate `running: opt(arr(num))`, not required, so older shared saves still open.
- [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2756) (per [T-7469-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7469-check.md#L18)): editing `toolNotes.changesLead` leaves the 15 other locales showing old v0.5 text until translated (not English fallback). `c995` is now in [v0.5.1.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/v0.5.1.json#L1851), not `next.json`.
- [protocolState.ts#FromClock](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolState.ts#L945): update `changes` comment ("of a v0.4 save" → any save).
- Line drift: [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L132) (`SaveHeader` L132, `HEADER_FIELDS` L396); [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L34) (`header` L34, `openSave` L427, `setNewGame` L494); [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1139); [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L278) (`adoptCopy` L278, `restart` L334); [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L477); [ToolNotes.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L297-L309); [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1040); [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L27).

**T-7554 & T-7570:** Neither is covered.
- **T-7554 (`qmdm82q3 L4`):** v0.4 save with unusable `lineDays` whose L4 loads partly built (`built === 0, broken === 0`); `ranInV04` only falls back to `built === 1 || broken === 1`, so L4 stays unnamed (no one-save special case).
- **T-7570:** early v0.5 beta saves (levels 42–93) lack `running`; per Anita 12-28 (`ran = []` on first open of pre-update v0.5 saves), their stopped lines are left out.

**Sharing one card with T-7985 & build order:**
- On v0.5+ saves (no legacy station redraw, `count === 0`), `loadChanges` has no yes/no action, so [ToolNotes.tsx#ToolNotes](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L295-L316) awaits T-7985's `faster_lines`/`line_types_cars` before setting `ask.value` and puts `changeRows(changes)` + T-7985's row(s) in one `update.rows` card. First line: `'Your save was updated for v0.6.'` when T-7985 rows are present, else `'Your save was updated. Trains need real track to turn back.'`; keep `locked: true` whenever `changes.length > 0`.
- Only v0.4 saves with unredrawn legacy stations (`count > 0`) still show two cards, because `Redraw all` and `Switch to Metro` are two distinct yes/no offers (and redrawing can alter routes before `faster_lines`).
- **Build T-7469 first:** small, app-only, unblocked, and lands `SaveHeader.running` + every-save `loadChanges` before T-7985 (blocked on `t8002`/`t3654`) wires the combined card in `ToolNotes.tsx`.

**Production files:**
- `trainworld/app/src/workers/saveFile.ts#SaveHeader#HEADER_FIELDS`
- `trainworld/app/src/game/sharedSave.ts#FIELDS`
- `trainworld/app/src/workers/clockPanic.ts#Kept#loadedLineIds#savedLines#modelNow`
- `trainworld/app/src/workers/clockSaveOpen.ts#header#openSave`
- `trainworld/app/src/workers/clockMain.ts#restart`
- `trainworld/app/src/workers/protocolState.ts#FromClock`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/architecture.md`
- `trainworld/changelog/next.json`

**Overlaps with trees:**
- `t8161`: `en.json`, `context.json`, `changelog/next.json` (disjoint keys).
- `t8002`: `en.json`, `context.json` (disjoint keys).
- `t7883b`: `clockMain.ts` (cable towers in snapshot, not `restart`), `protocolState.ts` (`ClockState`, not `loaded` comment).
- `t7805`: `changelog/next.json` only.

VERDICT: FIX drop deleted loadStopped.ts and use existing load_changes+ranInV04, keep Community views showing changes, use LINE_COL.built in savedLines and opt(arr(num)) in sharedSave.ts, and update stale line numbers/i18n note
