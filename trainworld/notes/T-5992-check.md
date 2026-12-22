VERDICT: simplest
- Replaces the two cross-line mode-choice copies (`CPair`/`EPairOn` in [pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L574-L586) and [pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L653-L659)) with one `LineTrip::rail_share` calling `Params::tier_choice` / `bound_share` ([kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L804-L810), [kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L828-L837)) and deletes `walk_e`, `tiered`, and `walk_odds` with no old-model fallback.
- Inverting `EPair::walk` once in `set_served` ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/setup.rs#L249-L250)) matches `Gravity::set_walk_fine` ([gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/gravity.rs#L485-L492)) and avoids a market-pack format change, while keeping `CPair` (24 B) and `EPairOn` (16 B) at the same struct size ([intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L1235-L1280)).

edit time ok
- No new scans or preview work; `set_served` still does one pass over `m.commutes` and `m.everyday` ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/setup.rs#L210-L251)).
- In `pass_window`, `car_choice` uses `fast_exp` twice per call (4 `fast_exp` per pair with a walk, 0 for no-walk pairs via `ratio_share`; [kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L765-L775)), replacing 2 full `f64::exp` calls on commutes with a walk and on every outing including no-walk ones ([pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L585), [pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L658)).

derived state: none
- `LineTrip.walk` sits in the same `CPair`/`EPairOn` slot where `walk_e` (and `tiered`) sat and is built at the same point in `set_served` ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/setup.rs#L228-L250)).

visible: as asked
- Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L760-L762): only short cross-line outings lose their slight rail overstatement; no new player text, no changelog item, and the ferry-fans question is explicitly left out of the build.

limits: ok
- Stop rules compare with master's line count and existing test expectations, with no fixed speed or memory thresholds ([T-5992-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5992-plan.md#L101), [T-5992-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5992-plan.md#L143)). No penalty, rule, refusal, or track rule row is added or loosened.

gaps: one missing doc-heading pointer for the new test
- Fix needed: [checks/track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L190-L198) (`pointerFile` / `unpointedNewTests`, run by `gates.mjs --change fix`) requires every new `#[test]` under `sim/src/` outside `track/` and `bin/` to have a comment citing an exact `docs/<file>.md "<heading>"`. Name the heading that `outings_across_a_line_choose_as_commutes_do` in [intercity/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/tests.rs) will cite (e.g. `docs/zones.md "4a. Everyday outings across a zone line (T-1163)"` from [zones.md](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L506)).
- All other checks pass: every reader of `walk_e`, `tiered`, `walk_odds`, `.car`, `.band`, `.ride`, `.apart`, and `local_drive` matches the plan's table; `cross.rs:297-302` confirms `ep.walk` uses `car_mul` ([cross.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/cross.rs#L291-L302)); the existing tests listed at [T-5992-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5992-plan.md#L142) assert qualitative invariants rather than hardcoded rail shares ([intercity/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/tests.rs#L1081-L1209)); all three Done commands (`agent_cargo.py test --demand`, `agent_cargo.py check`, `node trainworld/checks/gates.mjs --change fix`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L277-L292) and fit the "Trip figures, sim" budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188); the fixture and 2-run stop instruction are present ([T-5992-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5992-plan.md#L144)).

## Goals
- T-5992 has no `{goal:...}` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L760).
goals: none further away
- Checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L46): track, map drawing, performance, and demand/world-data goals (including D4 islands via preserved `apart`/`bound_share` and D5 airports) are unaffected or unchanged.

CHECK: PASS WITH FIXES
