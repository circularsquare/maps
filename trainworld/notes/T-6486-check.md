VERDICT: simplest
Deleting the `if d.exact { [vec![], vec![]] }` branch in [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L68-L69) so `set_stops_data` passes `d.runs` to `autofill` (as simple lines already do) is a pure deletion; `autofill_in` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L549-L778)), `share_ends` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1105-L1132)), and `settle_auto` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L810-L869)) already preserve pinned platforms, one-way stops, and R22 shared-end rules across add-passed, close-loop, and rotated open-ring edits.

2. edit time ok
No new scan or whole-save work; exact lines in `set_stops_data` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L60-L74)) and `close_offer` ([route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L56-L80)) do the same per-line `autofill` work simple lines already do.

3. derived state: none
Stored `d.runs` remains the single source of truth; nothing new is added or synced.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L796-L799) and survey row 2 ([picks-as-hints-2026-12-14.md](file:///C:/Users/anita/projects/maps/trainworld/notes/picks-as-hints-2026-12-14.md#L6)); no new UI or player text.

4b. limits: ok
No fixed speed/memory thresholds, and no penalty, rule, or test limit is removed.

5. gaps: test fixture setup needs two-way tracks (or an extra platform) for `side_places` to offer a second place; one minor omitted test reader
- **Fixture:** `scenes::double_ring()` ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L442-L458)) lays default one-way 2-track pieces (`TEMPLATE_SIDE, 2`), so each station has only 1 platform per side and `side_places` will not offer a second place unless the test flips the ring's tracks to two-way (as `t6030_open_loop_keeps_return_pins` does at [turn_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turn_tests.rs#L429-L433)) or adds a platform/upgrade.
- **Readers:** All production, app, check, and bin callers of `set_stops_data` and `set_stops`/`setStops` match grep (`lines.rs:117`, `route_search.rs:67`, `stand_in_tests.rs:118`; `clockEdits.ts:441`, `lineTool.ts:341,348`, `lineActions.ts:205`, `LineInspector.tsx:635` unreachable on exact via `:893-896`; `edit_bench.rs:209,219,227`, `edit_fuzz.rs:393`). One exact-line test caller was omitted: [exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L1948) (`assert_ne!` on unroutable `[a, b]`, unaffected).
- **Done command / budget / modes / pricing:** `agent_cargo.py test t6486` (failing on master, then passing), `agent_cargo.py test`, and `gates.mjs --change fix` fit the budget; no new off-by-default mode/setting and no post-edit step needing pricing.

6. goal T6 still untrue: station picks at joints/loose ends, track-reverse joins, waypoints on paired tracks/hops, and manual bus stops still override picks; held by T-6485, T-6487, T-6488 (and remaining survey rows in [picks-as-hints-2026-12-14.md](file:///C:/Users/anita/projects/maps/trainworld/notes/picks-as-hints-2026-12-14.md#L5-L15)).
goals: none further away (R48 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L134) generalizes in place with no added rule or exception, so T8 is unchanged).

CHECK: PASS WITH FIXES
