VERDICT: simplest
1. Reuses existing `Issue::named()` ([net.rs]), `TRAITS[op].constructionNotice` ([editTraits.ts]), `locateNodes` ([locate.ts]), and `.btn.icon.mini.fault-locate` / `lineTitle.show` ([LineInspector.tsx], [style-main.css]), while deleting `constructBlueprints`'s duplicate refusal path ([lineActions.ts]). No fallback or second model.
rule: When Construct refuses and knows which piece or station is at fault, clicking the target button beside the reason moves the map there, and the map stays still until clicked; exceptions: none

2. edit time ok
Runs only when a `constructionNotice` edit is refused (`r !== 0`), scanning `self.issues` with O(1) `node_ok` / `edge_ok` / `end_node` lookups ([store.rs], [store.rs]). Zero work on accepted edits, previews, or loads.

3. derived state: none
The destination node IDs are read once from the same `self.issues` vector as `issue_kinds()` ([edits.rs]) and carried on the transient 7-second `notice` signal ([world.ts], [ToolNotes.tsx]). No cache or copy to keep in sync.

4. visible: as asked
Matches `T-8229`'s goal ([TASKS.md]) and Anita's direction that the player chooses when to move the map; reuses `lineTitle.show` ("Show on the map", [en.json]) and changes no refusal wording.

5. limits: ok
No fixed speed/memory thresholds, no removed or loosened refusal, penalty, or track rule.

6. gaps: none
- Callers/readers verified: all 4 construct ops' callers ([Blueprint.tsx], [Blueprint.tsx], [main.ts], [StationInspector.tsx], [LineInspector.tsx], [BusInspector.tsx], [MovePlanActions.tsx]) and all `notice` / `noticeLog` readers ([ToolNotes.tsx], [reads.mjs], [t1826-saves.mjs]) are compatible; keep the `NothingToConstruct` suppression in [world.ts] scoped to `op.op === "constructAll"` and place `.fault-locate` before `{n.text}` in [ToolNotes.tsx] for `float: inline-end`.
- Master claims, changelog area (`track` + `--fix`, [changelog.py]), worker allowlist ([worker_allowlist.py]: `agent_cargo.py`, `checks/gates.mjs`, `checks/play.mjs`, `tools/changelog.py` all allowed), budget row (App logic + Rust tests for the sim edit), extended tests ([edit_table_tests.rs], [spread_tests.rs], no new track test), and the 2-run stop instruction all check out.

## Goals
No goal tag on `T-8229` ([TASKS.md]).
goals: none further away

## Extra questions
- **Can a refused Construct reach players through another path than `constructionNotice`?** No for blueprint/line/move Construct: all four ops (`construct`, `constructAll`, `constructLine`, `constructMoveGroup`) carry `CONSTRUCT` (`constructionNotice: true`, [editTraits.ts]), and removing `constructBlueprints`'s `quiet = true` bypass ([lineActions.ts]) routes all four through [world.ts]. Pre-sim ground failures ([clock.worker.ts]) have no piece/station location. The only other buttons labeled "Construct" are flyover (`flying`, [JunctionInspector.tsx]) and station building (`addBuilding`, [ToolNotes.tsx]), both single on-screen edits that don't need a distant fault link.
- **Is anything in the plan already built?** Only the existing building blocks the plan explicitly reuses (`Issue::named()`, `constructionNotice`, `locateNodes`, `.fault-locate` / `lineTitle.show`). None of the new work in `## Do` is built yet: `edits.rs` only exposes `issue_kinds()` ([edits.rs]), `edited` / `EditAnswer` / `notice` / `say` carry no destination nodes, `lineActions.ts:278-287` still reports `constructAll` privately, `ToolNotes.tsx:249` renders plain text, and `docs/ui-building.md:45-48` has no refusal-link note.

CHECK: PASS
