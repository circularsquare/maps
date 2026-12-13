VERDICT: simplest
`MendOut` ([mend.rs:12-20](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L12-L20)) is already the per-load repair record; adding `laid`, `one_way`, and `legacy` where `mend_one` and `mend_old_cycles` already have those facts, exposing one `load_changes()` getter, and replacing the two old load-notice signals/modals ([ui.ts:393-395](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L393-L395), [ToolNotes.tsx:225-244](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L225-L244)) with one card avoids any app-side derivation or extra save flag.

2. edit time ok
Nothing runs per edit, preview, or frame. At load, `mend_one` ([mend.rs:176-188](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L176-L188)) does an O(1) push when `!laid.edges.is_empty()`, `one_way_old_rings` already returns `Vec<u32>` ([mend.rs:93](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L93)), and `legacy` is one linear pass over `mended`.

3. derived state: none
`MendOut` is written once during `load` ([saves.rs:168](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L168)) and never mutated by edits; `loadChanges` is a one-shot UI queue cleared when the card opens.

4. visible: as asked
Shows once on real old-save loads (and skips new games including real-world network starts via `from === "new"` at [clockSaveOpen.ts:422](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L422) / [clockClient.ts:1208](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1208), Community views via `isView` at [clockMain.ts:792-794](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L792-L794), and `rebuilt` reloads). Legacy stations stays its own dialog after the card per the orchestrator call.

4b. limits: ok
No fixed speed or memory threshold in any stop rule, and no penalty, rule, or test limit is removed.

5. gaps: three small items to note before building
- **`context.json` deletion:** the Readers table lists only `context.json:2659` (`toolNotes.turnbackLoadNotice`); also delete [context.json:2660](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json#L2660) (`toolNotes.linkLoadNotice`) so `checks/i18n.mjs` passes.
- **`ToolNotes.tsx` effect deps:** [ToolNotes.tsx:258](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L258) currently omits `stoppedLinks` from `[pending, stopped, ready, w]`; make sure the replacement puts `changes` (`loadChanges.value`) in the dependency array `[pending, changes, ready, w]`.
- **Phone scroll on `.confirmation`:** [style.css:850](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style.css#L850) sets width only (relying on browser `<dialog>` defaults for `max-height`/`overflow`). Verify in the 390×844 screenshot that a multi-row card stays inside the viewport and scrolls cleanly, and add `max-height: calc(100dvh - 40px); overflow-y: auto;` if needed.
- Everything else matches master: all readers of `MendOut`, `load_stopped`, `load_stopped_links`, `stoppedTurnback`, `stoppedLinks`, `turnbackNoticePending`, `linkNoticePending`, `pendingTurnback`, `pendingLinks`, and `dismissLoadDialogs` ([lib.mjs:139-143](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L139-L143)) match `git grep`; `old_save()` ([mend_tests.rs:208-236](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L208-L236)), `t6299` line 24 ([mend_tests.rs:19-29](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L19-L29)), and the Asahikawa fixture (`artifacts/trainworld/scratch/t6179/fetched/trainsworld-game-day-212.save`, 50,612 bytes) all check out; no edit-pricing path is touched.

### Player strings check ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md))

| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `toolNotes.changesLead` | save update card lead | new | Your save was updated for v0.5. Trains need real track to turn back now. | keep (two plain sentences, "turn back" per CLAUDE.md, no two-part colon/dash shape) |
| `toolNotes.changesStopped` | save update card row | new | `{count, plural, one {# line stopped running} other {# lines stopped running}}` | keep (plain, no period on non-sentence row label) |
| `toolNotes.changesTurning` | save update card row | new | `{count, plural, one {# line uses v0.4 turning} other {# lines use v0.4 turning}}` | keep (uses Anita's term `v0.4 turning`, no period) |
| `toolNotes.changesOneWay` | save update card row | new | `{count, plural, one {# loop now runs one way} other {# loops now run one way}}` | keep (plain, says what happens to the player's loop) |
| `toolNotes.changesCrossovers` | save update card row | new | `{count, plural, one {# line got free crossovers} other {# lines got free crossovers}}` | keep (plain, concise) |
| `toolNotes.changesLonger` | save update card row (T-6366) | new | `{count, plural, one {# line is over 5% longer} other {# lines are over 5% longer}}` | cut filler "than before" (example 2, example 16; tighter on 350 px phone card) |
| `lineInspector.legacyTurnTip` | turning row hover | reused ([en.json:1376](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1376)) | No crossover fits, so trains use v0.4 turning. | keep (reused) |
| `issues.noLapBack` | one-way row hover | reused ([en.json:1251](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1251)) | This loop's track only goes around one way. | keep (reused) |
| `modal.close` | card button | reused ([en.json:1673](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1673)) | Close | keep (reused) |
| `toolNotes.moreLines` | overflow row | reused ([en.json:2685](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2685)) | `and {count, plural, one {# more line} other {# more lines}}` | keep (reused) |

Note on `toolNotes.changesLead`: if a 0.5 beta save opens in a newer 0.5 update and its stopped-line retry lays a crossover, "Your save was updated for v0.5." still reads fine, though `"real track"` is slightly informal (if Anita prefers, `"Trains need crossovers or loops to turn back now."` is an alternative, but `"real track"` is plainer).

CHECK: PASS WITH FIXES
