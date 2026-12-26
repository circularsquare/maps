VERDICT: simplest

1. Moving the `line_runs_once` skip from `each_detour` ([detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L188)) up to `line_detours` ([detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L133)) adds no new files, save level, or parallel model, and reuses `relay_detours` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L237-L249)) unchanged. `line_hops` ([detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L58-L78)) already handles a one-way loop's empty run 1 (`stop_nodes_of` in [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L74-L80) returns `vec![]`, so `run_visits` produces no served stops and no hops).
   - rule: When opening an older save (0.4, or 0.5 below save level 116), any repaired or game-routed rail line that still takes a long detour — including a one-way loop — is routed once more after track joins settle, keeping the new route only if it is quicker and shorter; exceptions:
     - One-way circles still show no grey detour warning in the line view — keep (avoids false warnings on intentional one-way loops whose short way runs against the loop's direction).
     - On 0.5 saves (levels 42–115), lines with any player pick (`routed_by_game`, [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L252-L256)) are skipped — keep (protects player choices, Track 6).
     - Saves at level 116+ are not re-tried ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L374)) — keep (avoids re-routing current saves on every load).

2. edit time ok
   - `has_detour` ([detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L209-L214)) is called only by `relay_detours` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L238-L245)) during `TrackApi::load` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L374)), never on edits, trials, or previews. `line_detours` keeps its `line_runs_once` early return, so on-demand line-view queries are unchanged.

3. derived state: none
   - No cache, table, or synced copy is added; one existing predicate moves between two functions in [detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L133-L188).

4. visible: as asked
   - Players see only the shortened route on affected one-way loops when opening 0.4 (or pre-116 0.5) saves; `line_detours` in the line view and all UI strings stay unchanged.

5. limits: ok
   - Stop rules ([T-7886-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7886-plan.md#L46)) check line 24's route length (~54.7 km) and compare the 41 saves directly against master; no fixed speed/memory limit, no removed penalty/refusal/limit, and no track rule row added or edited.

6. gaps: three small launch/script details to fix in the brief/plan:
   - **Readers verified:** `each_detour` is private and called only by `line_detours` ([detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L142)) and `has_detour` ([detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L212)); `has_detour` is called only by `relay_detours` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L238-L245)). Existing `double_ring` assert in [gap_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap_tests.rs#L985-L988) stays intact.
   - **Track test budget:** Extends `check_saved_detours` ([turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L566)), called by `t7526_a_last_try_keeps_a_crossover_for_five_percent_or_a_minute` ([turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L505)), already named in `D1` of [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L142), with the 2-run fallback stated.
   - **Fix 1 (WASM build command):** Name `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` before the Polska and 41-save Node runs (allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L280), as are `agent_cargo.py test --full` and `node` on scripts inside the worker's own scratch folder per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L686-L700)).
   - **Fix 2 (`livevsnew` scratch copies):** [real.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/livevsnew/real.mjs#L4) hardcodes `live` (`artifacts/trainworld/scratch/diag-1224/live`) vs main-tree `trainworld/app/src/wasm/track`, and [longer.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/livevsnew/longer.mjs#L2) reads `readdirSync('.')`. Note in the brief that the worker's scratch copies should compare the tree's `trainworld/app/src/wasm/track` against master's, and name where the 41 saves live.
   - **Fix 3 (changelog entry):** T-7847's item `c1154` is already in [next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L189-L201) (`area: "track"`, `fix: true`); have the worker record its item via `tools/changelog.py add ... --area track --fix --note "fold into c1154 (T-7847)"` rather than editing `next.json` directly.

## Goals

- No goal id is in T-7886's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L723)).
- goals: none further away (checked all sections of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L55): Track 6 is protected by `routed_by_game`, Performance 2 excludes old-save conversion and level 116+ saves skip `relay_detours`, and Saves 1 is improved while `keeps_mend` rejects any relay that breaks another line).

CHECK: PASS WITH FIXES
