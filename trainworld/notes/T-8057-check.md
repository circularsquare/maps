VERDICT: simplest

1. **Simplest model & rule**
   - Reusing `Drawing` + `laid_drawing` in [move_draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_draw.rs#L111-L224) for `change_blueprint` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L610-L615)) avoids a second splitter, adds no new files, keeps no old path or fallback beside the new one, and avoids introducing an unapproved refusal.
   - rule: Changing a blueprint track's elevation or type applies at the planned place you see and survives constructing or discarding a pending move beside it (or refuses with the usual reason if it doesn't fit); exceptions: none.

2. **edit time ok**
   - When `move_plan` is empty, `change_blueprint` adds only one `is_empty()` check.
   - When `move_plan` is non-empty, it runs per button click (never on hover or in a loop), passes `include_faces = false` to `try_with_planned_view` ([move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L20-L40), skipping the all-node scan), and uses `trial_check` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L482-L488), no pricing).

3. **derived state: none**
   - Both the laid network and `MovePlan` are already stored, and `laid_drawing` updates both atomically inside one undoable `Op::Batch` ([move_draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_draw.rs#L222-L223)).

4. **visible: as asked**
   - No new UI, strings, or refusals.

5. **limits: ok**
   - No fixed speed/memory thresholds in stop rules ([T-8057-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8057-plan.md#L97)); no penalties, rules, refusals, or test limits loosened; 0 track rule rows added/removed/rewritten.

6. **gaps: none**
   - **Readers & master claims:** All cited owners and readers match master (`change_blueprint` [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L610), `plan_edges` [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L804) & `:971`, `family_ops` [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L691-L715), `only_moving_blueprint` [net/move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/move_plan.rs#L411-L417) & [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1597), `Drawing`/`laid_drawing`/`laid_ops`/`bent_back` [move_draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_draw.rs#L111-L412), `heights::between` [heights.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/heights.rs#L243), doc anchors in [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L128) and [code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L131), and `--area track` in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)).
   - **Allowlist & budget:** Checked against [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L273-L338) and [agy_session.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agy_session.py#L35): `agent_cargo.py test`/`wasm`, `npm run check --prefix trainworld/app`, `play.mjs`, and `changelog.py add "..."` (single apostrophe inside double quotes is permitted by `ARG`) are all allowed. Fits the App logic / sim budget row (Rust tests, typecheck, 1 game run, no benchmarks). Minor note: `straight` in [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md#L39) is a Rust `scenes.rs` helper, so the `play.mjs` game run lays a straight track on `?new=1` matching that shape; the 2-run stop instruction is present ([T-8057-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8057-plan.md#L93)).
   - **Tests & pricing:** The new test is a helper called from `t7546_a_branch_follows_its_moved_track` ([move_plan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan_tests.rs#L173)), which R3 names ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L43)), adding 0 unnamed track tests. `change_blueprint` is always free; Construct pricing is verified by the test.

## Goals

- No goal id is in T-8057's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L239)). For Track 6 cited by the plan ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L21)): **goal Track 6 still untrue: paid rebuilds of built track with a planned move still lose elevation/type (named in "Found on the way"); held by nobody yet.**
- **goals: none further away** (no new refusals, no new track rules, no placed-track movement).

## Worth its size for a player

Yes. For ~60 production lines reusing an existing path, it fixes silent loss of blueprint elevation and type changes whenever a pending move sits beside them, and stops invalid high-speed curves on planned track from slipping through until Construct.

CHECK: PASS
