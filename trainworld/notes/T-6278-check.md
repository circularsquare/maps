VERDICT: simplest
One owner (`Service::daily_fleet` / `daily_fleet_most`) replaces three copies of the `trip_len(..., MEDIUM)` + `fleet_needed` + `wk.max(we)` pattern ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L616-L620), [schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L552-L557), [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L679-L680)), and folds four copies of the daily lead ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L505), [lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L558), [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L672), [settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L778)) and two copies of the slot lookup ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L412-L413), [daily.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L120)).

edit time ok
Runs only for exact daily lines (`net.daily_of(l)`) at the same three call sites as now; inside [daily.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L139-L199), each departure adds one O(1) `period_of` + `trip_len_var` lookup. No whole-world scan or skipped cache.

derived state: none
No new derived state is added; `ls.trains` of daily lines already exists and continues to be written by `sync_daily_rates` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L663-L690)) after profile updates in `settle_train_counts` ([settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L237-L252)).

visible: as asked
Matches Anita's 12-12 "parallel cases ... we should do those too" ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L691-L694)) for cousin A: exact daily lines' timetable fleet figure and cars bought reflect each slot's trip length, with no new controls or UI text.

limits: ok
No fixed speed or memory threshold (NYC figure diff compares against master in the same run), and no penalty, rule, or test limit is removed.

gaps: minor nits only (non-blocking)
- Readers table: [wasm/kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L274) (`line_money`) also reads `s.trains` to detect changes (works automatically, no code change needed); [wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L691-L694) is `line_summary` rather than `line_rows`.
- Integration test fixture (`exact_daily_draws_no_more_than_it_bought`): because T-6278 runs before or beside T-6279, if `retime` gives E a passing-wait variant (`var > 0`) on the shared single-track edge in High whose duration + `TURN_MIN_S` exceeds `trip_len_var(..., 0)` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L396-L411), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L923)), `line_trips(E)` could draw one extra train beyond `daily_fleet_most` until T-6279 lands (note for builder if the test fails after the fix).
- All edit-pricing callers (`cars_needed`, `trains_to_buy`) go through `cars_needed_with` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L605-L629)) and done commands match [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L170).

CHECK: PASS
