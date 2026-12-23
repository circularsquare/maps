VERDICT: simplest
rule: none (T-7518 is a code-free study, [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L257-L260)); exceptions: none.
- No code, data model, or player rule is added or replaced.

2. edit time ok
- Study only; no code changes and none of the ranked ideas add whole-world scans in loops or whole-save work on edits.

3. derived state: none
- Study only; adds no caches, tables, or copies to keep in sync.

4. visible: as asked
- No player-visible changes; Idea 4 explicitly notes it would wait for Anita's yes on changed bus figures before building ([T-7518-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7518-plan.md#L110)).

5. limits: fixed speed numbers in stop rules
- [T-7518-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7518-plan.md#L117-L118) kills Idea 1 at `under 3 s` and Idea 2 at `under 5 s` instead of comparing against a share of master's load wait in the same run (and [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L238-L239) notes seconds vary up to 62% and are only judged before releases).
- No penalties, rules, test limits, refusals, or track rule rows are changed.

6. gaps: Idea 1 is already solved on master by T-4199
- [T-7518-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7518-plan.md#L77-L79), [L105](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7518-plan.md#L105), and [L112-L120](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7518-plan.md#L112-L120) rank "Build the corridor table while waiting for the network" #1 using T-4057's old 4.7–6.2 s figure. On master, T-4199 pre-builds the corridor book into `app/src/game/market-corridors.bin` (present, 585 KB), loaded via `fetchCorridorFile` -> `set_corridors` ([demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L412-L428), [demandWorkerPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerPacks.ts#L59)) into `m.cw.book` ([corridor_file.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/corridor_file.rs#L285)). `table_summary` ([exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L652-L669)) copies `&b.sums` and only patches `m.apart().cross`, taking ~0.02 s ([T-4199.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4199.md#L102)). Unless the corridor file is being refused on master (not checked), Idea 1 saves ~0 s.
- Other master claims verified: `SETTLED = 0.03` ([stalls.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/stalls.rs#L152)) vs `under 1%` ([demand-kernel.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-kernel.md#L483)); `crowd_in` ([solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/solve.rs#L132-L173)); `ms: most(...)` ([demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L387)); round barrier ([demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L807)); `corridorBook` called per market worker ([demandWorkerMarket.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerMarket.ts#L38-L77)); [T-7259.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7259.md#L12). No files moved/deleted, no worker commands in T-7518 itself, no new track tests, no new modes/settings, no edit pricing steps.

Fixes needed before closing/acting on the plan:
- Drop Idea 1 from the ranking and next-task count (or check `corridors_state` if you suspect `market-corridors.bin` is being refused on master).
- Replace the fixed-seconds kill rules (`under 3 s` / `under 5 s` at [T-7518-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7518-plan.md#L117-L118)) with a share of master's load wait in the same run.

## Goals

goal P2 still untrue: T-7518 is a code-free study, so opening, editing, and recalculating on big saves remain unproven within 20% of 0.4.7 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L37)); held by nobody (follow-up task not yet filed; T-7510 also open for slow openings).
goals: none further away

CHECK: PASS WITH FIXES
