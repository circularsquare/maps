1.
VERDICT: simplest
Only two production files change ([held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L301-L310) `LANDING` and [landing.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/landing.md#L54)), plus one temporary `#[ignore]` probe test in [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L749-L758) deleted before finish. Pins stay in the single existing store (`held-saves/reference.json`), and adding the two B saves to `LANDING` avoids running all 40 saves (~14 min) on every landing.

2. edit time ok
No game or sim runtime code changes; only the held-saves check list, orchestrator doc, and a deleted test probe are touched.

3. derived state: none
No runtime or tool derived state is added; `LANDING` ([held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L301-L310)) is a static list and [landing.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/landing.md#L54) is a doc sentence updated alongside it.

4. visible: as asked
The game itself does not change; if either group-B save proves to be a fault, its fix is filed as a separate task with its own plan.

4b. limits: ok
No stop rule uses a fixed speed or memory number, no penalty/rule/test limit is removed, and 0 track rule rows are added or rewritten.

5. gaps: none
- Readers of `LANDING` verified by `git grep`: [held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L301), [held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L454), [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L52), [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L678), [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L690), and prose count in [landing.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/landing.md#L54) — all match the plan. (`stubs_use_single` also has test callers in [turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L918-L920), though T-7218 itself does not edit it.)
- [held-saves.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.test.mjs#L1-L202) does not hardcode `LANDING` or its length; `parseLines` ([held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L325-L331)) accepts `"trainsworld-new-york-day-1 (1).save:1"`.
- Done commands, sequencing guard (do not land step 4 until both B saves pass on master), and fixture (`load_real` in [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L749-L751); minor note: `t7209_her_legionowo_split_joins_on_load` at [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L1461-L1462) uses `load_fixture_save`, whereas `load_real` is the direct path loader for held saves) are sound. No new mode/setting or edit-pricing step is added.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L979-L982) has no goal tag on T-7218. The plan changes no game behaviour, adds no refusal or undo, and files a separate fix task if either group-B save is a fault.

CHECK: PASS
