VERDICT: simplest
1. Reuses `cut_off` from T-7777 landing 2 and merges `via_slot`'s two passes into one loop, deleting `best3` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L379-L399)) with no old path kept beside it.
   rule: A waypoint goes in the hop that gives the quickest round trip (existing track first, then new crossovers if needed, preferring a trip that keeps the return run), and if no route can reach it, it goes in with the line broken; exceptions: none.

2. edit time ok
   No whole-world scan in a loop, no skipped cache (`HopBounds::scoped` at [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L301) is kept and extended to pass 2), and no whole-save work per edit. The unknown split of 459 G on line 227 piece 5248 between pass 1 and pass 2 is step 1 before coding ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L44)), stopping to report if pass 1 dominates and `cut_off` says "may be".

3. derived state: none
   `cut_off` is computed on demand; `HopBounds::scoped` is an existing stack-scoped cache dropped on exit ([aims.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L151-L165)).

4. visible: as asked
   No strings, rule rows, or route answers change ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L31)); only hover/click speed improves per [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L174-L176).

5. limits: fixed speed number in Done/Stop rule
   [T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L51) uses a fixed instruction count (`16 G`) for both Done and Stop ("both spots under 16 G (about 2 s)" / "if 5248 is still over 16 G with both items in"). Fix: express the limit against master's figure in the same run (e.g., 227:5248 under 1/28 of master's 227:5248 count, and 35:4075 — which cannot be run on master — under 2x master's line 35 own-way hover in the same run). No penalty, rule, refusal, or test limit is removed; 0 track rule rows added or rewritten.

6. gaps: none
   - Readers: `via_slot` is only called at [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L75-L77); `best3` is local to `via_slot` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L379-L399)); `cut_off` is introduced by T-7777 landing 2 ([T-7777-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7777-plan.md#L76)).
   - Master claims & allowlist: `cycle_floor` holding over new crossovers matches [aims.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L373-L374); `price_slots` calling `propose_cycle_under` matches [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1011); `performance` is in `AREAS` ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)); `hover2.mjs` and `joinvia.mjs` exist. All worker commands (`agent_cargo.py test --full`/`wasm`, `track-rules.mjs`, `edit-work.mjs`, `changelog.py`, and a copy of `hover2.mjs` in the worker's own scratch folder without `..` in args) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L274-L291) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L686-L700) (verified by reading; tool cannot run python). Fits the Edit speed budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119)).
   - Tests & checks: extends existing `t7618_a_waypoint_click_builds_what_its_hover_showed` ([vias_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs#L979), listed under `R53` in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L113)), 0 new track tests. Master figures for `hover2.mjs` are stated (459 G / no answer in an hour; `edit-work.mjs` compares against master directly). No off-by-default setting or post-edit pricing step.

## Goals
No goal tag on [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L174).
goals: none further away

CHECK: PASS WITH FIXES
