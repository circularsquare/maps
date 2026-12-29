1.
VERDICT: simplest
This landing only extends [T-8075.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075.md) to reconcile the 41 recorded surveys before changing simulation code ([T-8075-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075-plan.md#L5-L19), [T-8075-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075-plan.md#L100-L104)). It adds no parallel system, fallback, or runtime code; the split is justified because Paris/Berlin and New York diverge in opposite directions ([comparison.csv](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/real41/comparison.csv#L6), [comparison.csv](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/real41/comparison.csv#L25), [comparison.csv](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/real41/comparison.csv#L37)).
rule: no player-facing rule changes in this landing (each trip still chooses among rail, driving, and walking-including-cycling as today in [demand-mode.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-mode.md#L12-L15)); exceptions: none

2. edit time ok
No Rust, TypeScript, cache, preview, or per-edit code is touched ([T-8075-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075-plan.md#L94-L104)).

3. derived state: none
Only recorded artifacts ([results.jsonl](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/real41/results.jsonl#L1-L10), [published.csv](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/real41/published.csv#L1-L42), [comparison.csv](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/real41/comparison.csv#L1-L42)) are analysed; no simulation or UI state is added.

4. visible: as asked
Nothing changes in-game in this landing, and the unasked suggestion to display transit's share of transit+car ([T-8075.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075.md#L37)) is explicitly left out ([T-8075-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075-plan.md#L84-L92)).

5. limits: ok
No fixed speed/memory stop rule, no penalty/refusal/test limit removed or loosened, and 0 track rule rows added or rewritten ([T-8075-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075-plan.md#L21), [T-8075-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075-plan.md#L122)).

6. gaps: two minor plan fixes needed before launch
- **Fixture line range typo:** [T-8075-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075-plan.md#L110) cites `published.csv:1-39`, which omits lines 40–42 (`wuh`, `xia`, `zhe` in [published.csv](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/real41/published.csv#L40-L42)); change to `1-42`.
- **External survey lookup vs worker sandbox:** [T-8075-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075-plan.md#L58) asks the worker to "Find published trip-length distributions and walking shares by distance", but workers have no web/curl access in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L61-L90); clarify that the worker should inspect local repo notes/research and record missing distance distributions as open measurements.
- **Done command verified:** `node trainworld/checks/gates.mjs --change docs` is valid ([gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L6), [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L17)) and allowed for workers via `checks_scripts()` / `agy_checks()` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L305)), clearing the "unverified" note at [T-8075-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075-plan.md#L118).
- *(For the follow-up implementation plan, not blocking here: the background readers table at [T-8075-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8075-plan.md#L71) omits runtime callers of `walk_trip_cost`/`walk_cost` in `everyday.rs:739,1007`, `cross.rs:293`, `intercity/setup.rs:200`, `kernel/gravity.rs:410`, `kernel/mode.rs:563`, and `trip.rs:185`.)*

## Goals
No `{goal:...}` tag on `T-8075` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L164-L167)).
goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58); notes-only research landing).

CHECK: PASS WITH FIXES
