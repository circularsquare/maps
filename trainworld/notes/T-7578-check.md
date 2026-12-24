1. Simplest model:
VERDICT: simplest
Never reusing line numbers until the game is reopened removes the root cause instead of patching each consumer (`DeletedLines`, `newLineFare`, `newLineShape`'s reset, `madeSymbols.delete`). It deletes `line_free` and `spare_line_ids` in this landing with no old-model fallback kept beside it (`save/encode.rs:69-86` already numbers live lines densely on save/reopen).
rule: A new line starts plain with no riders, money, width, or settings from any deleted line, while undoing a deletion restores that line's own records; exceptions: none.

2. edit time ok
Loops over `0..line_count()` skip dead slots (`!line_ok(l)`), which is cheap for normal session deletion counts and resets on reopen. Dropping the lines check from `save_keeps_ids` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L563-L577)) and translating `op.line` on panic replay preserves the crash-copy journal ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L110-L128)) instead of forcing a full `a.save()` copy after every edit following a line deletion.

3. derived state: none
The plan deletes repair/free-list state (`line_free`, `newLineFare`, `newLineShape`'s reset, `madeSymbols.delete`). `kept.lineIds` already exists on master ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L41-L58)).

4. visible: as asked
A new line no longer briefly inherits a deleted line's traffic width, riders, money days, pasted fare/shape/hidden state, or Lines-tab rank. No unasked UI control, panel, or behaviour is added.

5. limits: ok
No fixed speed or memory stop rules, no removed penalties or loosened refusals, and no `docs/track-rules.md` rule rows added or rewritten.

6. gaps: 3 fixes needed before launch.
   - **Crash-replay second-panic / mixed-journal bug in `clockPanic.ts`:** Verified all 13 `replayable: true` ops in [editTraits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/editTraits.ts#L60-L135) and [protocolEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L92-L237); indeed only `toggleStop`, `toggleStops`, and `dropStop` carry `line`, and none creates or deletes a line. However, in `rebuildModel` ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L244-L275)), when `k === kept`, `k.lineIds` is replaced with the identity map at line 270 while `journal` is left untouched (only `k !== kept` clears `journal` at line 271). The plan must: (a) keep the pre-identity `lineIds` map while translating `again` (failing replay cleanly if a line id is missing from `lineIds`), (b) when `k === kept`, update `journal` to the `made` translated ops so a second panic before the next whole copy (or a newly journalled stop edit on the new id) does not replay old/mixed line ids against an identity `k.lineIds`, and (c) check `kept.lineIds` in `keep()` (`copyKeepsIds = !!kept.lineIds && cs.api!.save_keeps_ids()` at [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L112-L124)) so a null `lineIds` actually disables the journal.
   - **New Rust test placement fails `gates.mjs` (`track-rules.mjs`):** [line_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/line_tests.rs) is **not** in `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)), so adding a new `#[test]` there without naming it in a `docs/track-rules.md` row fails `gates.mjs` ([gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L188-L191)). Move the new test to an `UNKEYED` file that already uses `TrackApi` (e.g. [scope_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scope_tests.rs) or [keeps_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/keeps_tests.rs)).
   - **Save checks unnamed and missing master results:** The plan says "Run the save checks, since `save_keeps_ids` changes" without naming the exact scripts (e.g. `node trainworld/checks/t1826-saves.mjs`, `node trainworld/checks/held-saves.mjs`) or recording their result on master. (All expected commands — `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`, and those save checks — match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L274-L382) by inspection; I could not run `worker_allowlist.py` directly under this read-only session's command rules.)
   - *(Note on readers/master)*: All readers of `line_free`, `spare_line_ids`, `save_keeps_ids`, `newLineFare`, `newLineShape`, and `madeSymbols.delete` match the plan's Production files. `DeletedLines` (Step 5) does not exist on master (only on the held `t7578` tree), so Step 5 is a no-op if starting fresh from master.

## Goals

T-7578 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L706-L709).
goals: none further away

CHECK: PASS WITH FIXES
