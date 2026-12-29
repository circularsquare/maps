VERDICT: simplest

1. Simplest model: one function ([realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L112-L167)) reuses the existing stored `Pi.radius` field ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L49-L64)) and `geom::fit_min` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L508-L525)) once at import time, with no second model, migration, or post-edit repair.
rule: A real network's imported track keeps its bends at the track kind's minimum radius whenever neighbouring bends have room to fit together; exceptions: none

2. edit time ok
`realsave.rs` is an offline city-pack importer outside the game's edit/preview loop, and the extra `geom::fit_min` call runs only on an already-refused fallback edge with `RadiusTooSmall` (0–3 edges per city in the 40-city logs).

3. derived state: none
Explicit radii are stored directly on `Corner` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L68-L110)) and read by `geom::fit_capped` / `geom::fit_min` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L400-L449)) and `Network::check_edge` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L285-L289)). `realsave.rs` preserves `p.radius` through both callers ([realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L306-L411), [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L526-L538)) and `inside_tight` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L136-L138)) allows `min_r` on 2-track edges.

4. visible: as asked
No UI or player-facing text changes; after cities are rebuilt, tight real loops that fit at `min_radius` keep their corners and can turn trains around, matching [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L424-L426).

5. limits: ok
No fixed speed or memory stop numbers, no loosened refusals or penalties, and zero track rule rows added, removed, or rewritten (enforces R108, [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L53)).

6. gaps: 1 fix needed in the Done & stop rules.
- **Worker cannot run `realsave` on the fixtures in [T-8141-plan-2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8141-plan-2.md#L72):** Line 72 asks to run/check `artifacts/trainworld/scratch/t8141/realnet/mil_first_real_corridors.json` (edge 1189) and San Francisco's L to show retained corners, legal radii, fitted length, and turnback, but gives no command. A worker can run the two `agent_cargo.py` commands on lines 69–70 ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279), [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L404-L426)), but cannot run `cargo run` ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L404)) or `realsave.exe` directly ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L328-L381)), and [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L100) forbids wrapping a refused command in a helper script. **Fix:** explicitly assign running `realsave` on `mil_first_real_corridors.json` and San Francisco's L to the orchestrator (alongside line 73's 51-city comparison), with the worker stopping after `agent_cargo.py check` and `agent_cargo.py cargo build --bin realsave --features demand,track-api` and reporting the built binary path.
- Readers, master log citations (`auto_mil.log:133,210,315`, `auto_bud.log:155`, `auto_dal.log:94`, `auto_kyi.log:118`, `auto_rio.log:102`, `auto_sto.log:106`), `realauto.py:1619` stderr parsing, and fixture paths all check out.

## Goals
No `GOALS.md` goal id in T-8141's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L424)).
goals: none further away

CHECK: PASS WITH FIXES
