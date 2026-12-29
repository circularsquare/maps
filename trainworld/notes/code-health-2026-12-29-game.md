# Code health findings: `app/src/game`, `app/src/ui`, `app/src/workers`

Checked on `master` against [health-1213.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/health-1213.txt), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md), [ARCHIVE.md](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md), and [docs/code-health.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-health.md). Skipped lines owned by `T-8334` (`game/quotes.ts`, `workers/stopSign.ts`, price-retry in `workers/clockClient.ts`), `T-8343` (achievements), and `T-3418` (`workers/demand*`, `workers/clockDemand*`).

---

## Re-judgement of prior findings that got no task (or were declined)

- **`Blueprint.tsx` prices and its four quote tables** ([code-health-2026-12-27-ui.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-27-ui.md#L43-L47)) → **Keep as Finding 1 (P2).** Worse than reported on 12-27: the four parallel tables have already drifted into a real bug where kinds `12` (ports), `13` (boats), `14` (ferry routes), and `17` (`BRT_STATIONS`) are emitted by Rust and handled by `rowName`/`rowTip`, yet silently dropped by `KindRows`. `T-8334` does not touch `Blueprint.tsx`.
- **`LinesTab.tsx` drag/group planner** ([code-health-2026-12-27-ui.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-27-ui.md#L23-L27)) → **Already declined (`T-8030`, [ARCHIVE.md:377](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L377), [notes/T-8030-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8030-plan.md)).** Do not re-file (~10 fewer app lines, +70 test lines; fix count was one fix and its copy).
- **`CrowdingBody` (`CrowdingPanel.tsx:280`, 602 lines)** ([code-health-2026-12-27-ui.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-27-ui.md#L51-L55)) → **Decline.** Only 4 commits (+91/-30, 2 fixes) since 12-13 ([health-1213.txt:320](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/health-1213.txt#L320)). Splitting closures out of a quiet panel component turns ~15 closed-over values into props and adds lines without removing a second copy (same reason `T-8029` declined splitting `LineInspector.tsx`).
- **`TrainTable` (`TrainTable.tsx:480`, 420 lines)** ([code-health-2026-12-27-ui.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-27-ui.md#L51-L55)) → **Decline for now (on the edge).** Low churn (+49/-37 in 10 commits since 12-13, [health-1213.txt:321](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/health-1213.txt#L321)), pure moves-only split (`useTableViewport`), and open tree `t7791` (`T-7791`) plus queued `T-8314` and `T-8351` actively edit the timetable window.
- **`handleEdit` in `clock.worker.ts:680` (202 lines)** ([code-health-2026-12-22-workers.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-22-workers.md#L61-L66)) → **Keep as Finding 3 (P3).** `clock.worker.ts` still has 61 commits and 20 fix commits since 12-13; extracting the pure answer-timing rule from `handleEdit` (leaving `init` in `dispatch` alone) is worth one small landing.
- **Other prior findings:**
  - `12-27-ui #1` (`LineInspector.tsx`): already declined (`T-8029`, [ARCHIVE.md:371](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L371)).
  - `12-27-ui #2` (`main.ts`): outside `game/`, `ui/`, `workers/` (`T-3418` also edits `main.ts`).
  - `12-27-ui #7` (`ToolNotes.tsx` `Notice`): **Keep as Finding 5 (P3).**
  - `12-27-demand #6` (`TRIP_LAYOUT`/`MARKET_TRIP_LAYOUT` raw indices in `game/trip.ts` and `demandWorkerQuery.ts`): **Skip for now** (`T-3418` edits `demandProtocol.ts` and `demandWorkerQuery.ts`).
  - `12-22-workers #1, #2, #3, #4, #5, #10`: **Done** (`T-7464` landed #1, #2, #4; `clockMoney.ts:244,312-338` already fixed #3 and #5; `PERIOD_HOURS` in `game/periods.ts` and `sayShort` in `game/world.ts:401` landed #10, leaving only a 1-line alias `edgeUpkeep` at `game/regionMoney.ts:49`).
  - `12-22-workers #6` (saved settings wired manually): **Keep as Finding 2 (P2).**
  - `12-22-workers #8` (`clockQueries.ts` untyped `Float64Array`): **Decline / on the edge.** Zero lines removed across ~60 mostly single-reader queries; extracting a shared decoder only when a second caller appears (as `T-8031` did with `lineMarks.ts`) is simpler.
  - `12-22-workers #9` (`saveFile.ts` format + storage): **Keep as Finding 4 (P2).** Now 1,865 lines (135 lines from the 2,000-line gate `checks/line-limit.mjs`) and imported by 60 files.

---

## Findings (ordered by feature cost saved and code removed)

### 1. `Blueprint.tsx` splits quote kinds across four parallel tables and silently drops four emitted kinds
- **Where:** [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L38-L162) (`KINDS`, `NOUN`, `rowName`, `rowTip`) and [Blueprint.tsx:369-394](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L369-L394) (`KindRows`, `NOT_TRACK`), mirroring [costs.rs:48,172,174](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L171-L175) and [money.rs:497](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L497).
- **What it costs:** 29 commits (+253/-246, 6 fixes) since 12-13 ([health-1213.txt:335](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/health-1213.txt#L335)). Real example: adding cable car cabins in `T-8117` (`610ecef1d`, 2026-12-28, [ARCHIVE.md:110](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L110)) had to touch 5 separate places in `Blueprint.tsx` (`L57`, `L59`, `L75`, `L372`, `L394`). Because `KINDS` stops at index 11 and `KindRows` appends only `15, 19, 16, 18`, kinds `12` (ports), `13` (boats), `14` (ferry routes), and `17` (`BRT_STATIONS`) — all emitted by Rust and handled in `rowName`/`rowTip` — are silently omitted from `KindRows` in both the non-track list and "By kind".
- **Fix:** Replace `KINDS`, `NOUN`, `NOT_TRACK`, and `KindRows`'s inline list with one typed `QUOTE_KINDS` table keyed by a `QuoteKind` enum/const map (covering every kind 0–19) and move `rowName`/`rowTip` into `app/src/ui/blueprintQuote.ts`. Either keep `KindRows` displaying today's heading set (no behaviour change) or add headings for 12/13/14/17 in a separate approval step.
- **Production lines before / after:** ~185 lines in `Blueprint.tsx` → ~150 lines across `Blueprint.tsx` + `blueprintQuote.ts` (about -35 lines).
- **Behaviour change:** No (if keeping today's rendered heading set; Yes if also fixing the dropped 12/13/14/17 rows — flag for Anita before changing headings).
- **Minutes:** 35.
- **Files:** `app/src/ui/Blueprint.tsx`, `app/src/ui/blueprintQuote.ts` (new), `docs/code-map.md`.
- **Open trees / tasks touching the same files:** None (`T-8334` edits `game/quotes.ts`, `workers/stopSign.ts`, `workers/clockClient.ts`, and Rust — not `Blueprint.tsx`; `T-7581`/`T-4335` are future mode plans).

### 2. Each saved setting and worker preference is still wired manually across 8 worker files *(open since 11-28)*
- **Where:** [protocolEdits.ts:443-450,564-579](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L443-L450), [clockFollowUpOrder.ts:86-108](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUpOrder.ts#L86-L108), [clock.worker.ts:976-1007,1059-1085](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L976-L1085), [clockClient.ts:267-287,630-641,1193-1230,1261-1264](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L630-L641), [clockMain.ts:877-889](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L877-L889), [clockSaveOpen.ts:44,357,419,462](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L44), [clockState.ts:357](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L357).
- **What it costs:** `protocolEdits.ts` (69 commits, 26 fixes) and `clockClient.ts` (73 commits, 28 fixes) are among the top-3 churn files in `workers` ([health-1213.txt:260-265](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/health-1213.txt#L260-L265)). Real example: adding one boolean flag `typesAsked` in `T-7985` (2026-12-28, [ARCHIVE.md:123](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L123)) had to edit 8 files in 11 places (`protocolEdits.ts`, `clockFollowUpOrder.ts`, `clock.worker.ts`, `clockClient.ts`, `clockMain.ts`, `clockSaveOpen.ts` ×4, `clockState.ts`, `saveFile.ts` ×2), and every sim toggle (`bindNew`, `levelReach`, `autoCrossovers`, `quadByDirection`) is posted twice in `clockClient.ts` (constructor `effect` + `loaded` handler).
- **Fix:** Replace the four simple saved-flag/value messages (`home`, `legacyAsked`, `typesAsked`, `hideLines`, plus `newHeadway`) with one `{ kind: "setting", key, value }` message backed by a single key table holding default, reset, and dirty/autosave policy, and fold the four sim-toggle `effect`+`loaded` pairs in `clockClient.ts` into one `syncSimSettings()` helper. Leave settings with custom worker logic (`opened`, `demandFine`, `demandCosts`, `listOrder`, `lineShape`) alone.
- **Production lines before / after:** ~115 lines across the 6 files → ~75 lines (about -40 lines).
- **Behaviour change:** No.
- **Minutes:** 50.
- **Files:** `app/src/workers/protocolEdits.ts`, `app/src/workers/clockFollowUpOrder.ts`, `app/src/workers/clock.worker.ts`, `app/src/workers/clockClient.ts`, `app/src/workers/clockMain.ts`, `app/src/workers/clockSaveOpen.ts`.
- **Open trees / tasks touching the same files:** `t8334` (`T-8334`) touches `clockClient.ts`; `t8348` (`T-8348`) touches `clockMain.ts`. Land after `T-8334` lands.

### 3. `handleEdit` in `clock.worker.ts` steers edit-answer timing through 7 entangled local flags
- **Where:** [clock.worker.ts:680-881](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L680-L881) (`handleEdit`, 202 lines; specifically the answer/rows/patch decision block at [L788-L876](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L788-L876)).
- **What it costs:** `clock.worker.ts` is the #4 most-changed file in `workers` (61 commits, +333/-233, 20 fix commits since 12-13, [health-1213.txt:247](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/health-1213.txt#L247)). Real example: `T-8229` (`e724c29d4`, 2026-12-29, [ARCHIVE.md:27](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L27)) and `T-7783` (`86cd9dc41`, 2026-12-29, [ARCHIVE.md:56](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L56)) both had to thread changes through `handleEdit`'s 7 interacting booleans (`noNet`, `early`, `stops`, `panelRows`, `shareRows`, `renamed`, `patched`, `answered`, `shares`), which has no direct Node unit test.
- **Fix:** Extract a pure `planEditAnswer(...)` function (into `clockFollowUpOrder.ts` or a small `clockEditPlan.ts`) that takes the edit's flags (`early`, `rows`, `click`, `named`, `service`, `trips`, `hasPatch`, `patchNonEmpty`, `charge`, `rowsCanGo`, `traits`) and returns one discriminated answer plan (`"early" | "rowsSoon" | "sendRows" | "patched" | "afterState"` + `noNet`/`shareRows`), with Node unit tests covering every branch. Leave `init` in `dispatch` alone (moving it only shifts lines).
- **Production lines before / after:** ~85 lines in `handleEdit` → ~75 lines across `clock.worker.ts` + pure helper (about -10 production lines; +45 test lines).
- **Behaviour change:** No.
- **Minutes:** 40.
- **Files:** `app/src/workers/clock.worker.ts`, `app/src/workers/clockFollowUpOrder.ts`, `app/src/workers/clockFollowUpOrder.test.ts` (or existing `checks/t5495-clock-msg-table.mjs`).
- **Open trees / tasks touching the same files:** None currently editing `handleEdit` (`t8334` edits `clockClient.ts`/`stopSign.ts`, not `clock.worker.ts`).

### 4. `saveFile.ts` is 1,865 lines (135 lines from the 2,000-line gate) and mixes save format with IndexedDB storage
- **Where:** [saveFile.ts:1-1865](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L655-L690) — save format, header types, and codecs end at `L685`; IndexedDB storage, leases, backups, clips, and demand caches run `L687-1865`.
- **What it costs:** Largest file in `workers` (1,865 lines, grown +147 lines since 12-22; 30 commits, +442/-268, 7 fixes since 12-13, [health-1213.txt:245](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/health-1213.txt#L245)) and imported by 60 files, many of which only need a header type or constant (`START_CASH`, `WORLD_HOME`, `Achieved`). Real example: `T-5520` (`f361b5a70`) and `T-8270` (`11302edaa`, both 2026-12-29, [health-1213.txt:306-307](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/health-1213.txt#L306-L307)) pushed it to 1,865 lines; the next save-header feature (`T-8346` pale medals in saves list, `T-3572` currency in save) risks hitting the 2,000-line gate (`checks/line-limit.mjs`, `T-5411`).
- **Fix:** Split `saveFile.ts` at line 686 into `saveFormat.ts` (format constants, `SaveHeader`, encode/decode/cleaners) and `saveFile.ts` (IndexedDB storage, re-exporting `saveFormat.ts` or updating the pure-format importers). Keep it to two files so no unnecessary import churn is added.
- **Production lines before / after:** 1,865 lines in 1 file → ~690 + ~1,180 = ~1,870 lines across 2 files (+5 import lines; wait for a zero-growth pairing or trim dead comments so it meets the no-growth guard).
- **Behaviour change:** No.
- **Minutes:** 25.
- **Files:** `app/src/workers/saveFile.ts`, `app/src/workers/saveFormat.ts` (new), `docs/code-map.md`.
- **Open trees / tasks touching the same files:** `T-8343` (`t8343`) / `T-8346` (achievements in saves list) and `T-3572` (P4, currency in save). Land right after `t8343` lands.

### 5. `ToolNotes.tsx` `Notice` repeats `draftLine`/`editing` and routes tool banners through two nested ternary chains and 5 header copies
- **Where:** [ToolNotes.tsx:138-260](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L138-L260) (`Notice`: `draftLine` at `L152` duplicated as `editing` at `L189`, 12-branch `hint` ternary at `L157-168`, 7-branch `simple` ternary at `L182-186`, and 5 `<p class="stop-edit-head">` blocks at `L201-248`).
- **What it costs:** 21 commits (+260/-105, 5 fixes) since 12-13 ([health-1213.txt:339](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/health-1213.txt#L339)). Real example: `T-8229` (`e724c29d4`, 2026-12-29, [ARCHIVE.md:27](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L27)) and `T-7783` (`86cd9dc41`, 2026-12-29) both edited `Notice`, where branch precedence in the two ternaries is implicit and `editing` repeats `draftLine` verbatim.
- **Fix:** Drop the duplicate `editing` lookup and replace the two ternary chains + 5 `<p class="stop-edit-head">` blocks with a small pure `toolNoteHint(...)` / `simpleModeTitle(...)` helper and one shared `<ModeHead>` wrapper for the mode square and action buttons. Keep all tool signal reads inside `Notice` so reactivity is unchanged.
- **Production lines before / after:** ~122 lines in `Notice` → ~95 lines (about -27 lines).
- **Behaviour change:** No.
- **Minutes:** 25.
- **Files:** `app/src/ui/ToolNotes.tsx`.
- **Open trees / tasks touching the same files:** `T-8169` (queued, waits on `T-7911` landing 4) will touch `platformButtons` in `ToolNotes.tsx`.

### 6. Unused `schedule.many` i18n key left behind after `T-8031` *(new)*
- **Where:** [context.json:2213](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json#L2213), [en.json:2218](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2218), and all 15 other `app/src/i18n/messages/*.json` + 16 `app/src/i18n/sources/*.json` files (33 files total).
- **What it costs:** Finished-migration leftover from `T-8031` (`b81c6e19f`, 2026-12-27, [ARCHIVE.md:375](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L375)), which removed `manyOf` from `schedule.tsx` and noted `"The message schedule.many is unread now and can go with the next message clean-up."` Verified 0 callers in `app/src/` (only `schedule.manyCap` is used at `schedule.tsx:51`). Every new vehicle mode (e.g. `T-8117` cabins, `T-4335` monorail) keeps translating a dead key across 16 locales.
- **Fix:** Delete `schedule.many` from `context.json`, all 16 `messages/*.json`, and all 16 `sources/*.json` (and verify with `checks/l10n.mjs`). Fold into the next l10n cleanup or land as a 10-minute sweep.
- **Production lines before / after:** 33 lines → 0 lines (-33 lines).
- **Behaviour change:** No.
- **Minutes:** 10.
- **Files:** `app/src/i18n/context.json`, `app/src/i18n/messages/*.json`, `app/src/i18n/sources/*.json`.
- **Open trees / tasks touching the same files:** Any task adding i18n keys (`T-3418`, `T-8315`, `T-8343`) touches `en.json`/`context.json`; land in a quiet window or fold into the next text pass.

---

## Do first

1. **Finding 1 — `Blueprint.tsx` single `QUOTE_KINDS` table + `blueprintQuote.ts`** (~35 min, -35 lines, zero tree conflicts; prevents another 5-place edit on every new mode and exposes the dropped 12/13/14/17 quote kinds).
2. **Finding 2 — Unified worker `setting` message + `syncSimSettings()`** (~50 min, -40 lines, right after `T-8334` lands; eliminates the 8-file fan-out `T-7985` just hit).
3. **Finding 3 — Pure `planEditAnswer` extracted from `handleEdit` in `clock.worker.ts`** (~40 min, -10 prod lines + Node unit tests, zero tree conflicts; directly tests the hottest edit-answer state machine).
4. **Finding 4 — Split `saveFile.ts` (1,865 lines) into `saveFormat.ts` + storage** (~25 min, right after `t8343` lands; keeps the 60-importer file clear of the 2,000-line gate before `T-8346` and `T-3572`).
