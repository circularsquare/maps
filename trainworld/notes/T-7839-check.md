VERDICT: simplest

1. Storing nothing new and dissolving a lone uncustomized group in `remove_line` via a small helper in `groups.rs` is the simplest model: no save-format change, no second model, and older saves with existing single-line groups load untouched (`sim/src/track/world/load.rs` and `LGR1`/`LGL1`/`LGN1` readers in [early.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/early.rs#L181-L240) and [mid.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/mid.rs#L16) are unchanged).
   rule: Deleting a line dissolves its group if only one line is left directly in it and the group has no name, custom bullet, or outer group; exceptions: none (dragging a line out still leaves a one-line group per [ui-inspectors.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L241-L243); an unnamed dragged group with no bullet/outer group also dissolves on delete, which the brief notes is settled).

2. edit time ok
   `remove_line` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L978-L985)) is a single player action, never a hover/preview or inner loop. `lone_group_op` exits immediately when `g == 0` or customized, and otherwise scans live lines once (`O(lines)`). Note: scanning `n.line_group` and `n.line_group_outer` directly avoids even the `group_chains` Vec/String clones ([groups.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/groups.rs#L148-L155)).

3. derived state: none
   Group membership stays on each line's `LineData` (`line_group`, `line_group_name`, `line_group_look`, `line_group_outer`); no cache or sync table is added.

4. visible: as asked
   No new UI or strings. Dissolving an unnamed, unbulleted, unnested dragged group when reduced to one line by deletion is already settled in the brief (drop the "(question for Anita in the report)" note on [T-7839-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7839-plan.md#L23)).

5. limits: ok
   No fixed speed/memory numbers, no removed penalties/rules/limits/refusals, and no `docs/track-rules.md` row changes.

6. gaps: minor plan fixes needed (all core edge cases hold up):
   - **Edge cases verified in code:**
     - *Undo/redo as one step:* `Op::Batch(vec![remove, op])` goes through `run_answered` / `run_remove_line_turnbacks` -> `run_and_clean` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L812-L847)), and `apply_raw` ([ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L1065-L1071)) plus all `Op::Batch` readers (`last_line`, `edge_set_in`, `sets_rates`, `collect_set_rates`, `history.rs`) recurse into nested batches. Constructed bus routes use `EditMode::free(true)` (final, no undo, as today; [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L982)).
     - *Deleting several lines at once / other ways a line is lost:* There is no bulk line delete and no line merge. Deleting stations/track drops stops and leaves lines inactive/broken ([track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2005), [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L641-L643)). `line_alive[i] = false` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L670)) is reached in production only via `Op::Line { id, data: None }` at [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L979).
     - *Groups inside groups:* Checking `line_group_outer[gone].is_empty()` keeps a nested group `g`; requiring the sole remaining line with `g` at any depth to have `g` as its own group keeps an outer `g` that wraps a subgroup.
     - *Hidden or coloured group:* Hidden lines are stored per-line in `hiddenLines` ([lineVisibility.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineVisibility.ts#L14-L51)), not on the group, so the remaining line keeps its hidden state; closed groups (`closedGroups` in [lineGroups.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineGroups.ts#L90)) are UI-only so an ungrouped line becomes visible at top level. For a coloured group, `GroupLook` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L888-L891)) holds both `symbol` and `colour`; **fix 1:** `lone_group_op` must check `n.line_group_look[i] != GroupLook::default()` (preserving colour-only bullets), and the test in [line_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/line_tests.rs#L5-L45) should cover a colour-only bullet and a nested group too.
     - *Lines tab & open GroupInspector:* `Op::Line` on the remaining line marks it dirty and changes its `line_stamp` ([touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L117)), so `take_changed_lines()` / `take_edited_lines()` re-reads its row with `group: 0` in the same state update; `LinesTab` drops the group row immediately and `GroupInspector` closes via `gone` ([GroupInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/GroupInspector.tsx#L74-L78)).
     - *Existing tests & `lines.rs` line cap:* [line_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/line_tests.rs#L135) (3 lines -> 2) and [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L441) (no group assertion) stay green. `lines.rs` is indeed 1,999 lines; `remove_line` can stay at its current line count.
   - **Plan fixes to apply before launch:**
     1. Explicitly specify `line_group_look[i] != GroupLook::default()` in `lone_group_op` (so a colour-only bullet keeps the group) and add colour-bullet + nested-group assertions to the extended `copy_defaults_are_one_answered_edit` test.
     2. Write the full allowlisted changelog command (`venv/Scripts/python.exe trainworld/tools/changelog.py add "..." --area bug --fix --task T-7839 --by <tree>`, using `--area bug` per [changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L12) and [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L56-L58)), and note `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` before the `play.mjs` game run (both allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L281)).
     3. Drop "(question for Anita in the report)" on [T-7839-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7839-plan.md#L23) since the dragged-group case is settled.

## Goals

T-7839 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L652-L654)) has no goal head tag.
goals: none further away

CHECK: PASS WITH FIXES
