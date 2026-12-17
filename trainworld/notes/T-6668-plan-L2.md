# T-6668 landing 2 plan: updates no longer retry old lines (D6's retry half)

**For Anita, before landing 3 (not landing 2):** her 12-17: "we should still try to convert almost all 0.4.7 saves ...
dont want to finish removing 0.4 turning completely until we have a good sense of how much this impact is." Landing 3
now waits on a measuring task (M, at the end). The last counts are from 12-15 and leave out her two biggest 0.4 saves.
Proposed bar for her to confirm once M reports: landing 3 goes ahead if at most 2% of the lines that run on the 0.4.x
held saves today would show broken; above that, the causes M finds are fixed first.

Written against master 306864059 (12-17), after landing 1 (704684508) and T-5951, T-6671, T-6705, T-6811, T-6822 and
T-6825. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing here was run except one
read of the held saves' headers (level and release, below). Her calls: 12-15 "yes, this sounds great" (track-rules
trim candidate 7); 12-16 "yes we should drop every old line keeps running ... we still convert 0.4.7 saves ... we dont
have to be able to convert every following one"; 12-16, changes that make the code simpler go ahead.

## Simplest model and invariant
- **Invariant:** a load depends only on the save's bytes and level. Which update wrote the save never changes what the
  load does. Conversion steps run by save level, once. A line still broken after that stays broken until the player
  edits it.
- Today the app works out `older` (the save's release stamp is older than this build, or missing, `isOlderRelease`) and
  passes it to the load, which then does three extra things:
  1. **Broken-line retry** (saves.rs `load`, `retry` list, levels above `OLD_CYCLES` only): every broken rail line gets
     a free mend (`mend_old_cycles`). Goes.
  2. **Post-load v0.4 turning retry** (`MendOut.retries`, `retry_legacy`, the app's `retryLegacy` edit per line once
     the game is ready): each line on v0.4 turning tries a real crossover again, as a free edit off the undo history.
     Goes.
  3. **Far-end relay** (T-6705, landed 12-16 after the outline was written): lines turning back more than 450 m past
     their last stop are laid the crossover an edit would lay (`far_end_lines` into `relay_load_lines`). **Kept, by
     level:** it runs for saves at `OLD_CYCLES` (73) or below, the free-mend window. Every 0.4.x save (levels 39-41,
     never stamped, so `older` was always true for them) loads exactly as today. Beta saves above 73 keep their far
     turns until the line is edited, which lays the crossover (R80, edit path, unchanged).
- Why not simpler: deleting the far-end relay outright puts her day-324 save's L56 and L76 back to turning 33 km and
  29 km past Shari and Atsutoko (T-6705 held-save diffs), a 0.4.7 conversion she cares about. Running it on every load
  repeats the failing searches each load (T-6706: 30 ends run past, about a third with no spot anywhere) and adds a
  whole-save scan to every load. A new save level or mark to record "relaid" adds what the 12-16 review counts against
  (8 marks). The level gate reuses an existing constant.

## Track rules (her 12-15 picks)
- **D6 changed**, its retry clause gone: "Loaded lines without crossover space on built track turn at the last stop
  without added delay under an alert." Code column drops `retry_legacy`; tests column drops
  `t6353_stopped_line_retried_once_per_update`.
- R80 unchanged (`wasm/mend.rs far_end_lines` stays in its code column).
- Rows added 0, removed 0; one clause gone ("and each new update retries stopped lines and legacy turns once"). D6
  itself goes in landing 3.

## Places that change
- **wasm/saves.rs**
  - `set_load_older_update`: deleted.
  - `load`: the `older` local, the `mend.retries` fill, the `retry` list and its term in the `mend_old_cycles`
    condition go. The far-end gate becomes `level <= save::OLD_CYCLES && turnbacks_enabled()`. The second
    `mend_old_cycles` call (settled old joins) loses its last argument.
- **wasm.rs** `TrackApi` field `load_older` and its start value in `new`: deleted.
- **wasm/mend.rs**
  - `mend_old_cycles`: the `retry` parameter goes; a line is picked when `lenient` and it fails the check, open laps and
    dropped links as now.
  - `MendOut.retries` and `retry_legacy` (the whole second `#[wasm_bindgen]` block): deleted.
  - Module comment: drop "or an update retry".
- **wasm/snapshot.rs** `load_retries`: deleted.
- **wasm/edits.rs** `run_free_off_history` (only caller was `retry_legacy`), `EditMode::free_off_history` and
  `EditPrice::FreeAll` with its arm in the commit's price match (only reached from there): deleted. If the compiler
  shows another user, keep them and say so.
- **App**
  - app/src/game/legacyRetry.ts: deleted. main.ts: its import and `startLegacyRetry()` go.
  - workers/clockClient.ts: the `legacyRetryGame` import and the line setting it on `loaded`.
  - workers/clockMain.ts (the `loaded` send): `retryLegacy` and its comment sentence about update retries go; `load`
    stays for `conversion`.
  - workers/protocolState.ts: `retryLegacy` field of the `loaded` message. workers/protocolEdits.ts: the `retryLegacy`
    op. workers/editTraits.ts: its entry. workers/clockEdits.ts: its case.
  - workers/clockGround.ts `openNetwork`: the `older` parameter and its `set_load_older_update` call.
  - workers/clockSaveOpen.ts: the third argument and the `isOlderRelease` import. game/release.ts `isOlderRelease`:
    deleted (no other caller; `compareRelease`, `releaseOf`, `runningRelease` stay for the saves menu).
- **Checks and tools:** checks/held-saves.mjs `extract` drops `set_load_older_update(true)`; `load_older` leaves the
  `loadName` pattern. tools/convert_legacy_saves.mjs drops its `set_load_older_update(true)`.
- **Docs:** track-rules.md D6 as above. docs/track-and-service.md "Old saves and turnbacks": the two sentences from "On
  the first load in a newer update" to "another crossover attempt at a legacy turnback" go; add: "Lines from a save
  before full cycles that turn back more than 450 m past their last stop get the crossover an edit would lay (R80)."
  SPEC.md: "On the first load in a newer update, stopped lines get one more repair attempt [T-6353]." goes.
  docs/ui-panels.md "Save update card": "even when an update retries broken lines or the game lays crossovers" becomes
  "even when the game lays crossovers".

## Readers, from a search
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `load_older` / `set_load_older_update` | wasm.rs:285, :490; wasm/saves.rs:142-143, :151; app workers/clockGround.ts:753, :762; clockSaveOpen.ts:341; checks/held-saves.mjs:17, :148; tools/convert_legacy_saves.mjs:131; wasm/loop_way_tests.rs:41; wasm/mend_tests.rs:170, :194, :658 | saves.rs |
| `older` in `load` | wasm/saves.rs:190-192, :222-223, :255 | saves.rs |
| `mend_old_cycles` `retry` | def wasm/mend.rs:118, :127; wasm/saves.rs:221-226, :263 | mend.rs |
| `MendOut.retries` | wasm/mend.rs:19, :341; wasm/saves.rs:191; wasm/snapshot.rs:331 | mend.rs |
| `load_retries` | def wasm/snapshot.rs:330; app workers/clockMain.ts:822; wasm/load_timing_tests.rs:48; wasm/mend_tests.rs:311 | snapshot.rs |
| `retry_legacy` | def wasm/mend.rs:340; app workers/clockEdits.ts:477; wasm/load_timing_tests.rs:50; wasm/mend_tests.rs:316 | mend.rs |
| `run_free_off_history`, `free_off_history`, `FreeAll` | wasm/edits.rs:27, :58-59, :121, :328-329; wasm/mend.rs:354 | edits.rs |
| `retryLegacy` (message and op) | workers/clockMain.ts:822-823; protocolState.ts:885; clockClient.ts:1211; protocolEdits.ts:257; editTraits.ts:141; clockEdits.ts:476; game/legacyRetry.ts:21 | app workers |
| `legacyRetryGame`, `startLegacyRetry` | game/legacyRetry.ts:6, :8; workers/clockClient.ts:9, :1211; main.ts:107, :631 | legacyRetry.ts |
| `isOlderRelease` | def game/release.ts:27; workers/clockSaveOpen.ts:28, :341 | release.ts |
| `far_end_lines` | def wasm/mend.rs:184; wasm/saves.rs:256; docs/track-rules.md:164 (R80) | mend.rs |
| retry text | docs/track-rules.md:173; docs/track-and-service.md:458-460; SPEC.md:408-409; docs/ui-panels.md:419 | docs |

## Deletes
- D6's retry clause.
- `set_load_older_update`, `load_older`, `older`, the `retry` list and parameter, `MendOut.retries`, `retry_legacy`,
  `load_retries`, `run_free_off_history`, `EditMode::free_off_history`, `EditPrice::FreeAll`.
- app game/legacyRetry.ts, `retryLegacy` op and message field, `openNetwork`'s `older`, `isOlderRelease`.
- Test `t6353_stopped_line_retried_once_per_update`.

## What the player will see
On a 0.4 save: the same load as today, minus the short burst of free crossover edits right after it opens. A line on
v0.4 turning that one of those edits would have given a real crossover keeps v0.4 turning until the line is edited (or
until landing 3). On a 0.5 beta save opened in this update: a line that was broken in the save stays broken (no second
free mend), and a line that turns back far past its last stop keeps doing so until its line is edited, when the edit
lays the near crossover. Saves load the same however many updates later they are opened. No player text changes.
Changelog: one item (area track): "Opening a save in a new update no longer tries again to add missing crossovers for
stopped lines." Note: "supersedes T-6353's v0.5.0.1 item".

## Not asked for
- Should beta saves' lines that turn far past their last stop be relaid on every load instead of waiting for an edit?
  Costs a scan of every line on each load and repeats the failed searches each time. Out of the build unless she says yes.

## Edit time and derived state
- Edit time ok: load does less (no retry list, no post-load edits); no per-edit work. No new scan.
- Derived state: one list less (`MendOut.retries`); nothing new to keep in sync.

## Production files
- trainworld/sim/src/track/wasm/saves.rs#set_load_older_update#load
- trainworld/sim/src/track/wasm.rs#TrackApi#new
- trainworld/sim/src/track/wasm/mend.rs#MendOut#mend_old_cycles#retry_legacy
- trainworld/sim/src/track/wasm/snapshot.rs#load_retries
- trainworld/sim/src/track/wasm/edits.rs#EditPrice#EditMode#run_free_off_history
- trainworld/sim/src/track/wasm/mend_tests.rs#t6336_old_line_reversing_onto_the_other_track_is_mended#t6299_mend_rollback_keeps_the_turnback#t6353_stopped_line_retried_once_per_update#load_real_bytes
- trainworld/sim/src/track/wasm/loop_way_tests.rs#t6668_old_ring_on_one_way_track_loads_broken
- trainworld/sim/src/track/wasm/load_timing_tests.rs#load_timed
- trainworld/app/src/game/legacyRetry.ts#* (deleted), trainworld/app/src/main.ts, trainworld/app/src/game/release.ts
- trainworld/app/src/workers/clockClient.ts, clockMain.ts, protocolState.ts, protocolEdits.ts, editTraits.ts,
  clockEdits.ts, clockGround.ts, clockSaveOpen.ts
- trainworld/checks/held-saves.mjs, trainworld/tools/convert_legacy_saves.mjs
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/docs/ui-panels.md, trainworld/SPEC.md

## Tests
- `t6353_stopped_line_retried_once_per_update`: deleted (it is the retry).
- `t6336_old_line_reversing_onto_the_other_track_is_mended`: the level loop keeps only `OLD_CYCLES`; the closing reload
  with the update flag ("a failed update retry is silent") goes. Remaining expectations unchanged.
- `t6299_mend_rollback_keeps_the_turnback`: the `load_retries` and `retry_legacy` asserts and the repeat after them go;
  the rest unchanged.
- `t6668_old_ring_on_one_way_track_loads_broken`: the load helper loses its update flag and the `LEVEL` retry case goes
  (same as the current case). The `LOOPS_LEVEL - 1` and `OLD_CYCLES` cases keep their expected values; if either comes
  out otherwise, stop and report.
- `load_timed` (ignored): the retry loop goes. `load_real_bytes`: drops the update flag. Ignored real-save tests are not
  run; held-saves covers real saves.
- No new test: the change is deletions, and held-saves pins the load on 40 real saves.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (load path), then `agent_cargo.py wasm`, then
  `npm run check --prefix trainworld/app`.
- `node trainworld/checks/held-saves.mjs`. **Stop rule:** any difference on a save at level 73 or below (Korea 1737,
  game-day-212, game-day-324, world-sandbox-73, Polska 15922, Helsinki days 5, 6, 50, 75, 77, the two NYC day 1) means
  the level gate is wrong: stop and report. Differences on the 28 saves at levels 80-93 are expected (lines that ran
  only through the retry now stopped; T-6705's far-end routes on boblovespi days 489-511 L5/L34 and São Paulo L3 back
  to their saved routes). The worker lists each by save and line; the orchestrator pins with
  `--why "T-6668 L2: her 12-16 yes, updates no longer retry old lines; beta saves load as saved"` (`--lines` for
  routes, `--stopped` for stopped lines).
- `node trainworld/checks/gates.mjs --change delete`.
- Budget row: Trip figures, sim. Benchmarks 0.

## Builder, estimate, overlap
- Gemini Neon. About **60 min**: Rust and app deletions about 20, full suite and WASM about 25, held saves about 13.
  Similar: landing 1 (+3/-44, launch to landing 109 min with the orchestrator running the suite), T-6353 (+70/-54,
  40 min), T-6811 (delete, +4/-83).
- Overlap: none running in saves.rs or mend.rs that I found; check `git status` and the taking marks at launch.

## Landing 3 outline: v0.4 turning goes (new task, about 100 min, after M and her yes)
- Goal: a train turns back only where track lets it (goal Track 3); an old save's line that needs v0.4 turning gets a
  free crossover where one fits and otherwise shows broken.
- Goes (unchanged from the 12-16 outline): `LineData.legacy_ends`, `Network.line_legacy_ends` and every reader (net.rs,
  net/store.rs, net/edit.rs, runs.rs, wasm/copy.rs, bus.rs, ferry.rs, lines.rs, realsave.rs, bench.rs); the router's
  legacy exits (`CycleInput.legacy`, `with_legacy`, `CycleRuns.legacy`, net/cycle.rs `next`, `Successors.legacy`);
  `legacy_turn` and the `ends` parameter of `line_gap` / `runs_gap`; wasm/turns.rs `legacy_trials`, `try_turns`' sets,
  `write_cycle_runs`' and `lay_line`'s `ends`; mend.rs `mend_one` trials and `relay_load_lines` sets; `MendOut.legacy`,
  kind 2 of `load_changes`; the LLT1 writer (the reader skips the block). App: `legacyEnds`, the line panel alert,
  ToolNotes case 2, strings `lineInspector.legacyTurn`, `lineInspector.legacyTurnTip`, `toolNotes.changesTurning`.
- **What it does to 0.4.7 saves, from the code.** A 0.4.7 save is level 41, inside the free-mend window. Each line
  failing today's check gets `mend_one` with trials `[[], [b], [a], [b, a]]`: real crossovers at both ends first, then
  v0.4 turning at one end, then both. A line ends on v0.4 turning only when the first trial failed. Without v0.4
  turning only that first trial is left, so **the lines that newly show broken are exactly the lines that load with v0.4
  turning today** (an end with no room for a turnback crossover), plus small knock-on changes from mend order (a line
  that now fails lays no crossover at its other end, which a later line may have used). Lines that run far past their
  last stop keep running: that is a real turn. They are listed under "lines stopped running" on the load card.
- **Also hit:** a 0.4.7 game already opened and saved in v0.5.0.1 or v0.5.0.2 stores its v0.4 turning ends (LLT1).
  That save is level 93 or above, outside the mend window, so those lines show broken with no new crossover attempt.
  Landing 3's planner should give them one free mend at load, keyed on the stored LLT1 block (save data, not the
  update): the same first trial, which today's search (T-5951, T-6671, T-6705) may now pass.
- **Does her bar hold?** Probably, not proven. Records: T-6299 step 6 (12-12): day-324 2 lines on v0.4 turning
  (59, 156), day-212 0, Korea 1 (line 24, later 0, T-6305). T-6706 (12-15, 11 saves; Korea and Polska unfinished): 4
  lines, sandbox-73 L21, day-324 L48, Helsinki-121 L35, São Paulo L29. On the three 0.4.x saves counted that is 2 of
  about 234 running lines (99%). The 12-16 review's "38 line ends ... would show broken" overstates it: 30 of the 38 run
  past the last stop and keep running, 4 were already stopped, 4 were v0.4 turning. Korea (157 running lines) and
  Polska (69) have never been counted, and five track landings since 12-15 changed the searches.
- Not touched: LLG1 and "legacy stations" (the 0.4 station redraw offer).
- About 25 tests read legacy ends (mend_tests, balloon_tests, load_timing_tests, cycle_tests, runs_tests, save/tests,
  turns_tests, built_day_tests); the planner lists which go.

## M: count v0.4 turning on held and community saves (new small task, before landing 3)
- Goal: per save, how many lines run on v0.4 turning after today's conversion and how many of them would show broken
  without it; a subtotal for the 0.4.x saves (levels 39-41). Read-only, no production code.
- Cheapest read: a Node probe in the worker's scratchpad copying held-saves.mjs `extract` (frame conversion, load
  level, update flag on, master's WASM in app/src/wasm/track), then per running rail line `line_legacy_ends(id)` (already
  exported). A = lines with v0.4 turning. B = of those, lines `retry_legacy(id)` still can't give a real crossover:
  those would show broken. B needs master **before landing 2 lands** (retry_legacy goes there); after it, report A
  only, as the upper bound. Not the load card (its kind 2 lists only lines mended in that load, and only in the app);
  not a held-saves field (adds a standing reader for a one-off count); not the Rust `load_timed` (one save per run).
- Saves: the 40 held saves (artifacts/trainworld/held-saves/saves) and the community saves held:
  artifacts/trainworld/perfbench/saves (originals only, not `-converted`) and artifacts/trainworld/scratch/*/fetched
  (57 files; skip duplicates by sha1). Output a table: save, level, release, running lines, A, B, the lines and end
  stations; and the 0.4.x subtotal as B over running lines.
- Done when the table covers every save that loads, Korea and Polska included. About 30-40 min (held saves alone take
  about 13 min on 3 cores). Builder: Sonnet (a pattern to copy, a count to check). Claims cores through `corePlan` as
  held-saves does.

VERDICT: simplest
edit time ok
derived state: none (one derived list removed)
visible: as asked (no update retries; 0.4 saves load as today; beta saves' far turns wait for an edit)
