VERDICT: simplest
- Both landings keep byte-identical output with call-local memos in [corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L997-L1111) (`placeOf`, settled partners, `at`, `nearest` per `(sample, partner piece)` with box test first and `d <= best` tie-breaking) and binary search on non-decreasing `geo.m` in [ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L492-L529) (`at`, `straight`). Storing derived corridors in the save or switching to a per-chain rule is rightly deferred/rejected.
- **T-6275 (leave it):** T-6275's code change ([T-6261-plan2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6261-plan2.md)) is already on master ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L801) has no `changed` parameter, [lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L801) passes only `besideSamples(...)`, documented in [T-6275.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6275.md)). Only its `edit_bench` measurement remains in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L163-L166), so L1 has nothing to fold in.

2. edit time ok
- All L1 memos are lazily populated inside one `steadyBeside` call over `R` and discarded on return; L2's binary search strictly cuts work on both loads and edits (`O(log P)` vs `O(P)` per `at`/`straight` call). No whole-world scan, skipped cache, or whole-save edit work is introduced.

3. derived state: none
- Nothing outlives a single `steadyBeside` or `easeChain` call; `Steady` ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L803)) and `SlotState` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L154-L166)) are unchanged.

4. visible: as asked
- Faster first map on load with identical drawn network, checked by typed-array digests on `resaved-nyc.save` and `resaved-tokyo.save` plus `t4153-net.mjs`.

4b. limits: ok
- Every stop rule compares against master (or v0.4.7.2 + pre-L1 master) in the same session/run ([T-6269-fix-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-fix-plan.md#L55-L56), [L70-L73](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-fix-plan.md#L70-L73), [L84](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-fix-plan.md#L84), [L91-L96](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-fix-plan.md#L91-L96)); no fixed speed/memory threshold, and no penalty, rule, or test limit is removed.

5. gaps: none
- Readers verified by `git grep`: all `steadyBeside` callers ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L801) and [corridors.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.test.ts)), `easeChain` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L461-L462)), and `bandLaps` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L931), no tool/check reads `b.corridors` by name). Minor non-blocking notes: `lap("lines.slots")` is at [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1118) (plan says `:1119`), `placeOf` starts at [corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L997) (`:998`), untouched `besideSamples` is also imported by [diagram-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/diagram-saves.mjs#L11), and because T-6403 is already running ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L759)), L2 follows the plan's fallback to wait for T-6403 and rebase.
- Done commands, tests, and fixtures (`t6269_laps.mjs` + `resaved-nyc.save`/`resaved-tokyo.save`, `agent_cargo.py wasm`, `npm run test:ts`, `t4153-net.mjs`, `npm run check`, `gates.mjs`) all match master.

CHECK: PASS
