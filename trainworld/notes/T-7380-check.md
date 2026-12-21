1. 
VERDICT: simplest
Reading running rail lines once at the top of `flip_right_hand`, widening its existing last loop to catch lines that ran before and lost `line_constructed`, and switching `settle_lines` from `of_quickest` to `of_built` is smaller than threading a list through four load functions ([T-7352-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7352-plan.md#L145)), also covers `rekeyed` picking a blueprint partner track, and deletes the old `of_quickest` calls with no fallback kept.

2. edit time ok
`flip_right_hand` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L936-L1001)) is a whole-network Settings action, and `settle_lines` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L322-L422)) runs only on load/reload (`settle_net`). Neither runs during edits, trials or previews.

3. derived state: none
The running-lines list is local to one `flip_right_hand` call, beside `was_broken`.

4. visible: as asked
Running lines stay on built track across a side switch and use the existing `sideSwitch.moved` text ([SideSwitch.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SideSwitch.tsx#L68-L74)). The one unasked idea ("waiting for Construct" in the site list) is kept out of the build.

5. limits: ok
No fixed speed or memory numbers, no penalty/rule/test limit or refusal removed or loosened, and no track rule row added or reworded (only R33's Code column adds `world/load.rs` `flip_right_hand`; rule text remains 28 words, <= 30, [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L158)).

6. gaps: one small edge case in `flip_right_hand`'s "running" check
- **Filter `!was_broken[li]` when recording running lines:** The plan says to read running rail lines via `line_constructed` ([T-7380-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7380-plan.md#L21)). However, `line_constructed` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L172)) only checks builtness of path/back/stations/platforms, not `!line_broken` (so an already-broken rail line with built or empty path can return `true`). Exclude `was_broken[li]` when capturing the running list so already-broken lines are not treated as running before the switch.
- **Everything else verified:**
  - All readers and line numbers in section 4 match master (`flip_right_hand`, `settle_lines`, `settle_net`, all 11 `View::of_quickest` sites, `resplit_routed`, `SideSwitch.tsx`, `reload()` callers).
  - All cited tests and fixtures exist (`t7334_built_route_first_through_construct_and_delete` at [tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L1395), `scenes::one_way_legs` at [scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L427)); adding plain helper functions inside the existing `#[test]` adds 0 new test names under [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L155-L160) (keeping R33 at 4/5).
  - All four done commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L300) and match the "Trip figures, sim" budget row plus the load-path `held-saves.mjs` check. No browser game check is run; the plan notes `held-saves.mjs` was not run on master and tells the worker to check master first on failure. The 2-run stop rule is present for scenes 1 and 2. Changelog area `track` with `--fix` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)).

## Goals

- No `{goal:...}` tag on T-7380 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L669).
- goals: none further away (no new refusal, rollback, or undone edit; no regression against any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L45)).

CHECK: PASS WITH FIXES
