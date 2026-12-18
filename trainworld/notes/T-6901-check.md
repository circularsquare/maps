VERDICT: simplest
Reuses `line_platforms`' existing 7-column layout and `pin === 2` convention ([ExactStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/ExactStops.tsx#L133)), computing `pin 2` on read in `station_platforms` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1366-L1424)) from the two existing owners: `e.copies()` settled by `settle_auto` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L836-L853)) and `TrackApi::terminal_alt_ends` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1555-L1605)). The app only reads `p.pin === 2` and looks up the existing `ANY_PLACE` number in `nums` ([exactRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/exactRows.ts#L70-L85)), avoiding a second TS copy of `terminal_alt_ends` or a new WASM query.

2. edit time ok
`line_platforms` calls `terminal_alt_ends(line)` once outside the `0..net.node_count()` loop ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L310-L312)); `line_platforms_against`, `line_platform_visits`, and hover's `reach_buttons` pass `&[]` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L326-L348), [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L938)). Per-station work only runs when `e.lit`, scanning at most 4 end copies and 2 alternates.

3. derived state: none
`pin 2` is computed on each `line_platforms` read from `d.runs` and `terminal_alt_ends` (`drawn_geom`, [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L938-L940)), with nothing new stored or synced after edits.

4. visible: as asked
Matches Anita's 12-17 words ([her-playtest-2026-12-17-evening.md](file:///C:/Users/anita/projects/maps/trainworld/notes/her-playtest-2026-12-17-evening.md#L5)): platforms used by a lit A look picked, faded, with the stop number on exact lines; clicking a faded platform still pins the end there; no new text or control, and unasked extras (hover line, dashed ring, marks outside stop editing) are left out.

4b. limits: ok
No fixed speed or memory stop rule, and no penalty, rule, or test limit removed.

5. gaps: one minor guard in `station_platforms`
- **Guard `pin < 0.0` before emitting `pin 2`:** in `station_platforms` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1413-L1415)), only assign `pin = 2.0` (with `on = false`) when `plat_pin` returned `< 0.0`, so a line that both visits `(s, side, p)` mid-route and ends on A at `s` does not have its genuinely lit `on 1` row clobbered.
- **Readers verified by `git grep`:** all callers of `station_platforms` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L311), `:326`, `:346`, `:938`), `line_platforms` `pin` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L169), `:878`, `:1128`; [exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L712)), `terminal_alt_ends` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1555), [platpic.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L538), [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L611), `crossover_tests.rs`), and `linePlatforms` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L447), [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L24), [t5419-tallinn-invariants.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t5419-tallinn-invariants.mjs#L89-L91)) match the plan's table. Existing `pin` readers check `isOn` / `c[3] == 1.0`, so `on 0, pin 2` breaks no test or caller.
- **Done command, fixture, settings, pricing:** `scenes::double_line()` ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L134-L146)), her Leeds save, and the done command match the budget; no new default-off option/setting and no edit pricing step.

6. goals: none further away
T-6901 carries no `{goal:...}` tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L352-L355)). The change is read-only display with no new refusal, rollback, undone edit, routing change, or track rule ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L44)).

CHECK: PASS WITH FIXES
