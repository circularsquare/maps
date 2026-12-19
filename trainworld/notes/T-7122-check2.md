1.
VERDICT: simplest
Dropping `groundLanded` and its five install-site bumps in favour of `blueprintGroundLeft(need)` removes all module state and sync hooks: each ~1 s round reads the blueprint's own missing ground directly from the sets `blueprintGroundMissing` already reads ([clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L529-L533), [roadFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/roadFeed.ts#L92-L94)). Propagating `fetchBlueprintGround` rejections matches master's crash-recovery path because every network failure is already caught inside `ensureMasks` (`:145`), `terrainIndexIntoModel` (`:210`), `ensureBlocks` (`:242`), `worldWaterIntoModel` (`:490`), and `RoadFeed.load` ([roadFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/roadFeed.ts#L107-L115)).

2. edit time ok
`groundForBlueprint` is called only for `construct`, `constructAll`, `constructLine`, and `rebuild` ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L678-L680)). `blueprintGroundNeed()` still runs once per Construct; the ~1 s check runs only while ground is missing, filtering the blueprint's own road keys, zones, and `terrain_blocks_under(true)` with no whole-world scan or whole-save work.

3. derived state: none
`blueprintGroundLeft(need)` computes the remaining count on demand from `roadFeed.missing`, `masksIn`, `blocksIn`, `groundState.worldWaterIn`, and `groundState.terrainIndexIn`; only local loop variables exist inside `groundForBlueprint`.

4. visible: as asked
Large blueprints and long lines now finish constructing at the quoted price instead of failing with `RoadsMissing` at 20 s, while stalled downloads are still refused after 20 s with no progress. No new controls or strings; the three extra ideas stay in "Not asked for" ([T-7122-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7122-plan.md#L137-L141)).

4b. limits: ok
No fixed speed or memory number in the stop rule (checks figures-stopped notice and `charge === blueprintTotalNow`). `GROUND_WAIT_MS` (20 s) and the T-3196 / T-2613 stall checks remain intact. Zero track rule rows added or rewritten.

5. gaps: none (two minor notes for the builder)
- Readers table verified by `git grep` against master for `groundForBlueprint`, `GROUND_WAIT_MS`, `blueprintGroundMissing`, `fetchBlueprintGround`, `within`, `RoadsMissing`, and `TerrainMissing`: all match. No new off-by-default setting and no post-edit pricing step.
- Minor note 1: in `blueprintGroundLeft(need)`, if `terrainIndexIn` flips `false -> true` (-1) in the same round that `terrain_blocks_under(true)` reveals exactly 1 missing block (+1), the raw sum does not change and would not reset the 20 s idle clock; comparing a small key (e.g. `${+groundState.worldWaterIn},${+groundState.terrainIndexIn},${left}`) avoids that tie.
- Minor note 2: [T-7122-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7122-plan.md#L164) still shows the full URL in the Done command, whereas the mid-build call at [T-7122-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7122-plan.md#L3) switches [t3196-download-stall.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs#L12) to accept a bare port argument for the command allowlist.

6. goals: none further away
T-7122's head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L307) carries no goal id. Against all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md), the plan removes a false Construct refusal rather than adding any new refusal or rollback (propagating `fetchBlueprintGround` rejections only restores master's existing crash-recovery path).

CHECK: PASS
