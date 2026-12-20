VERDICT: simplest
1. Putting the cleanup inside `TrackWorld::reload_with` under `load` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L35-L70)) gives one owner for every load path (`TrackApi::load`, `TrackWorld::new`/`loaded`), runs before `lines_before_repairs`/`undo_worse` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L285-L307)), `keep_backs`, `settle_lines`, and `relay_load_lines`, and needs no save-level bump.

2. edit time ok
- Runs only when `load` is true in `reload_with` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L51-L70)), doing one `is_brt_station` check (`is_station && station_road().is_some()`, [store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L701-L703)) per stop inside the existing per-line loop and calling `CycleInput::on_track` only for lines that actually had a BRT stop with an empty path (zero on post-T-7206 saves). Nothing runs per edit, trial, or preview.

3. derived state: none
- Reads stored `station_road` and updates stored `d.stops`/`d.runs`/`d.path`/`d.back` once via `set_line` on load.

4. visible: as asked
- Drops BRT stops on train/tram lines at load and re-routes empty-path lines on existing track where valid; no new player text or UI; ports stay unchanged until Anita answers the "Not asked for" note.

4b. limits: ok
- No fixed speed or memory numbers in stop rules; no penalty, rule, or test limit removed (only the pre-12-20 BRT-kept assertion in [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L1774-L1801) is rewritten per her 12-20 answer); 0 rows added or rewritten in `docs/track-rules.md`.

5. gaps: two small implementation gaps in `drop_brt_stops` (`world/load.rs`)
- Readers table, done commands, fixture, and doc clause ([track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L495)) all match master (`git grep` on `reload_with`, `is_brt_station`, `BrtStop`, and the test name).
- **Fix 1 — use `runs::drop_station` instead of raw `retain`:** removing BRT stops with `runs::drop_station(&mut d.runs, d.exact, |s| !self.net.is_brt_station(s.serves) && !self.net.is_brt_station(s.node))` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L483-L536)) handles adjacent duplicate collapse (`[A, brt, A]`), loop re-closing if the BRT stop was at the seam, and `share_ends` on open lines, which a plain `retain` would miss.
- **Fix 2 — clone before `on_track` and guard empty `runs[0]`:** `CycleInput::of` returns `None` if `d.runs[0].len() < 2` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L93)), so if a saved line has 2+ remaining `d.stops` with empty `d.runs[0]`, autofill `d.runs` before calling `on_track`; also run `on_track` on `let mut routed = d.clone()` (as [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L115-L123) does) so a failed `check_route_with` does not leave mutated `path`/`runs`/`back` on `d`.

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L936) has no `{goal:...}` tag on T-7245. T3 gets truer; no refusal or rollback is added (T4, T9 unaffected); a load is not an edit and a BRT stop is not a T6 pick (T6 unaffected); 0 track-rule rows added (T8 unaffected).

CHECK: PASS WITH FIXES
